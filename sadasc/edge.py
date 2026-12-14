"""Local training, validation, and attribution for the SADASC protocol."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


SIGNATURE_LENGTH = 60
IG_STEPS = 50
IG_NODES, IG_WEIGHTS = np.polynomial.legendre.leggauss(IG_STEPS)


@dataclass
class EdgeReport:
    client: int
    update: dict[str, torch.Tensor]
    count: int
    validation_loss: float
    signature: np.ndarray | None
    signature_error: str | None


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def validate_state(reference, candidate):
    if candidate.keys() != reference.keys():
        raise ValueError("Incompatible model state keys")
    for key, value in candidate.items():
        expected = reference[key]
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Incompatible model parameter {key}")
        if not torch.is_floating_point(value):
            raise ValueError(f"Aggregation requires floating-point state: {key}")


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    loss = correct = count = 0
    for images, targets in batches:
        targets = targets.to(device).reshape(-1).long()
        logits = model(images.to(device))
        loss += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += (logits.argmax(dim=1) == targets).sum().item()
        count += targets.numel()
    if count == 0 or not np.isfinite(loss):
        raise ValueError("Evaluation requires nonempty data and finite loss")
    return {"loss": loss / count, "accuracy": correct / count, "count": count}


def gradcam(model, images, targets):
    activation = []
    hook = model.conv2.register_forward_hook(lambda module, inputs, output: activation.append(output))
    try:
        logits = model(images)
        gradient, = torch.autograd.grad(logits.gather(1, targets[:, None]).sum(), activation[0])
    finally:
        hook.remove()
    return (gradient.mean(dim=(2, 3), keepdim=True) * activation[0].detach()).sum(dim=1).relu()


def integrated_gradients(model, images, targets):
    # Gauss-Legendre quadrature on [0, 1] for the path from the zero image.
    nodes = images.new_tensor((IG_NODES + 1) / 2)
    weights = images.new_tensor(IG_WEIGHTS / 2)
    integral = torch.zeros_like(images)
    for alphas, coefficients in zip(nodes.split(5), weights.split(5)):
        samples = (alphas[:, None, None, None, None] * images).flatten(0, 1)
        samples.requires_grad_(True)
        logits = model(samples)
        gradient, = torch.autograd.grad(logits.gather(1, targets.repeat(len(alphas))[:, None]).sum(), samples)
        integral += (gradient.reshape(len(alphas), *images.shape) * coefficients[:, None, None, None, None]).sum(0)
    return (images * integral).abs().mean(dim=1)


def describe_maps(maps, targets):
    maps = maps.detach().abs().flatten(1).double()
    if not torch.isfinite(maps).all():
        raise ValueError("nonfinite attribution map")
    norms = maps.norm(dim=1, keepdim=True)
    # A zero map contributes zero descriptors without division by zero.
    maps = maps / torch.where(norms > 0, norms, 1)
    statistics = torch.stack([maps.mean(1), maps.std(1, correction=0), maps.amax(1)], dim=1)
    return torch.cat([statistics[targets == digit].mean(0) for digit in range(10)])


@torch.enable_grad()
def signature(model, images, targets):
    model.eval()
    if targets.tolist() != [digit for digit in range(10) for _ in range(2)]:
        raise ValueError("probe targets must contain exactly two examples per digit in order")
    vector = torch.cat([
        describe_maps(gradcam(model, images, targets), targets),
        describe_maps(integrated_gradients(model, images, targets), targets),
    ]).cpu().numpy()
    if vector.shape != (SIGNATURE_LENGTH,) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("signature is incomplete, nonfinite, or has zero norm")
    return vector


def train_client(model, start, client, train, validation, probes, epochs, lr, device):
    model.load_state_dict(start)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        for images, targets in train:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images.to(device)), targets.to(device).reshape(-1).long())
            loss.backward()
            optimizer.step()
    state = snapshot(model)
    validate_state(start, state)
    update = {key: state[key] - start[key] for key in state}
    if not all(torch.isfinite(value).all() for value in update.values()):
        raise ValueError(f"Client {client} produced a nonfinite update")
    validation_loss = evaluate(model, validation, device)["loss"]
    try:
        images, targets = next(iter(probes))
        vector = signature(model, images.to(device), targets.to(device).reshape(-1).long())
        error = None
    except ValueError as exc:
        vector, error = None, str(exc)
    return EdgeReport(client, update, len(train.dataset), validation_loss, vector, error)
