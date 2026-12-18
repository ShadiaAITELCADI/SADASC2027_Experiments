"""Shared-tensor intervention points for the six SADASC baselines."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .aggregation import weighted_state
from .edge import describe_maps, evaluate, gradcam, integrated_gradients, snapshot


ALGORITHMS = ("fedavg", "fedprox", "fedper", "fedmaml", "fedga", "fedga-meta")
GENETIC = ("fedga", "fedga-meta")


def shared_block(state, algorithm):
    if algorithm in ("fedavg", "fedprox"):
        return state
    return {key: value for key, value in state.items() if key.startswith("classification.")}


def spatial_maps(maps, targets):
    maps = maps.detach().abs().double()
    if not torch.isfinite(maps).all():
        raise ValueError("nonfinite attribution map")
    height, width = maps.shape[-2:]
    if min(height, width) < 3:
        raise ValueError("attribution maps must cover a 3x3 grid")
    masses = torch.stack([
        maps[:, i * height // 3:(i + 1) * height // 3, j * width // 3:(j + 1) * width // 3].sum((1, 2))
        for i in range(3) for j in range(3)
    ], dim=1)
    total = masses.sum(1, keepdim=True)
    masses = masses / torch.where(total > 0, total, 1)
    return torch.cat([masses[targets == digit].mean(0) for digit in range(10)])


def descriptors(model, probes, device, predictions=False):
    images, targets = next(iter(probes))
    images, targets = images.to(device), targets.to(device).reshape(-1).long()
    if targets.tolist() != np.repeat(np.arange(10), 2).tolist():
        raise ValueError("Invalid fixed probe order")
    model.eval()
    with torch.no_grad():
        prediction = model(images).softmax(1).reshape(10, 2, 10).mean(1).flatten().cpu().numpy() if predictions else None
    try:
        maps = gradcam(model, images, targets), integrated_gradients(model, images, targets)
        spatial = torch.cat([spatial_maps(item, targets) for item in maps]).cpu().numpy()
        legacy = torch.cat([describe_maps(item, targets) for item in maps]).cpu().numpy()
    except ValueError as exc:
        return {"attribution": None, "legacy": None, "prediction": prediction}, str(exc)
    return {"attribution": spatial, "legacy": legacy, "prediction": prediction}, (
        None if np.any(spatial) else "zero_attribution_mass"
    )


@dataclass
class Contribution:
    shared: dict
    private: dict
    descriptors: dict
    validation_loss: float
    count: int
    signature_error: str | None
    audit: np.ndarray | None


def fit(model, batches, epochs, lr, device, prox=None, classifier_only=False):
    parameters = model.classification.parameters() if classifier_only else model.parameters()
    optimizer = torch.optim.SGD(parameters, lr=lr)
    model.train()
    reference = {key: value.to(device) for key, value in prox[0].items()} if prox else {}
    for _ in range(epochs):
        for images, labels in batches:
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images.to(device)), labels.to(device).reshape(-1).long())
            if prox:
                loss += prox[1] / 2 * sum((parameter - reference[key]).square().sum()
                                         for key, parameter in model.named_parameters())
            loss.backward()
            optimizer.step()


def query_gradient(model, batches, device):
    model.eval()
    params = dict(model.classification.named_parameters())
    totals = {f"classification.{key}": torch.zeros_like(value, device="cpu") for key, value in params.items()}
    for x, y in batches:
        loss = F.cross_entropy(model(x.to(device)), y.to(device).reshape(-1).long(), reduction="sum")
        for key, value in zip(totals, torch.autograd.grad(loss, tuple(params.values()))):
            totals[key] += value.detach().cpu()
    return {key: value / len(batches.dataset) for key, value in totals.items()}


def collect(model, start, private, batches, args):
    model.load_state_dict({**start, **private})
    prox = (start, args.mu) if args.algorithm == "fedprox" else None
    fit(model, batches["train"], args.local_epochs, args.lr, args.device, prox)
    if args.algorithm == "fedmaml":
        fit(model, batches["train"], args.inner_epochs, args.lr, args.device, classifier_only=True)
    state = snapshot(model)
    block = shared_block(state, args.algorithm)
    if args.algorithm == "fedmaml":
        contribution = query_gradient(model, batches["validation"], args.device)
    elif args.algorithm in GENETIC:
        contribution = block
    else:
        contribution = {key: value - start[key] for key, value in block.items()}
    if any(not torch.isfinite(value).all() for value in contribution.values()):
        raise ValueError("Nonfinite shared client contribution")
    signatures, error = descriptors(model, batches["probe"], args.device, args.prediction)
    audit = descriptors(model, batches["probe_audit"], args.device)[0]["attribution"] if args.probe_audit else None
    features = {key: value for key, value in state.items() if key not in block}
    return Contribution(contribution, features, signatures,
                        evaluate(model, batches["validation"], args.device)["loss"],
                        len(batches["train"].dataset), error, audit)


def genetic_search(model, base, blocks, support, args, rng):
    """Tournament selection, scattered crossover and fitness-adaptive mutation."""
    template = blocks[0]
    sizes = [value.numel() for value in template.values()]
    population = np.stack([torch.cat([value.flatten() for value in block.values()]).numpy()
                           for block in blocks])

    def decode(vector):
        return {key: torch.from_numpy(chunk.copy()).reshape_as(template[key])
                for key, chunk in zip(template, np.split(vector, np.cumsum(sizes)[:-1]))}

    def fitness(vector):
        model.load_state_dict({**base, **decode(vector)})
        return 1 / (evaluate(model, support, args.device)["loss"] + 1e-8)

    scores = np.array([fitness(row) for row in population])
    for _ in range(args.ga_generations):
        children = [population[scores.argmax()]]
        for _ in range(len(population) - 1):
            tournament = rng.integers(len(population), size=(2, 3))
            parents = tournament[np.arange(2), scores[tournament].argmax(1)]
            child = np.where(rng.random(population.shape[1]) < 0.5, *population[parents])
            rate = 0.003 if fitness(child) < scores.mean() else 0.001
            indices = rng.choice(len(child), max(1, int(rate * len(child))), replace=False)
            child[indices] += rng.uniform(-1, 1, size=len(indices)).astype(child.dtype)
            children.append(child)
        population = np.stack(children)
        scores = np.array([fitness(row) for row in population])
    return decode(population[scores.argmax()])


def aggregate(blocks, weights):
    return weighted_state(blocks[0], blocks, weights)


def blend(native, graph, strength):
    return {key: torch.lerp(value, graph[key], strength) for key, value in native.items()}


def fog_result(model, start, contribution, support, query, args):
    algorithm = args.algorithm
    if algorithm in ("fedavg", "fedprox", "fedper"):
        return {key: start[key] + value for key, value in contribution.items()}, None
    if algorithm == "fedmaml":
        return {key: start[key] - args.outer_lr * value for key, value in contribution.items()}, None
    if algorithm == "fedga":
        return contribution, None
    model.load_state_dict({**start, **contribution})
    fit(model, support, args.inner_epochs, args.lr, args.device, classifier_only=True)
    query_metrics = evaluate(model, query, args.device)
    return shared_block(snapshot(model), algorithm), query_metrics


def cloud_result(start, fog_blocks, counts, args):
    weights = np.asarray(counts) / sum(counts)
    combined = aggregate(fog_blocks, weights)
    if args.algorithm != "fedga-meta":
        return {**start, **combined}
    for key, value in combined.items():
        if key.endswith(".weight"):
            matrices = torch.stack([block[key].flatten(1) for block in fog_blocks])
            centered = matrices - matrices.mean(dim=1, keepdim=True)
            # Apply the archived covariance difference without materializing feature covariance matrices.
            corrections = torch.zeros_like(matrices)
            for j, other in enumerate(centered):
                projections = (matrices @ other.T) @ other / (other.shape[0] - 1)
                corrections[j] += projections[j]
                corrections -= weights[j] * projections
            aligned = value - args.coral * sum(w * correction for w, correction in zip(weights, corrections))
            combined[key] = start[key] + args.outer_lr * (aligned - start[key])
        else:
            combined[key] = start[key]
    return {**start, **combined}
