"""Run the paired or end-to-end five-Fog SADASC experiment."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from models.modelcom import CNN

from .aggregation import (
    candidate_weights, cloud_checkpoint, explain_scores, fog_checkpoint, group_statistics,
    pooled, reason_groups,
)
from .data import DOMAINS, load_domain, labels_of, loader, make_manifest
from .edge import evaluate, snapshot, train_client


@dataclass
class Domain:
    name: str
    train: object
    test: object
    manifest: list


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("sadasc_data"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--download", action="store_true", help="Download torchvision digit datasets")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("paired", "end-to-end"), default="paired")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--tau", type=float, default=1)
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--group-cut", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if min(args.clients, args.rounds, args.local_epochs, args.batch_size, args.permutations) < 1:
        parser.error("clients, rounds, local epochs, batch size, and permutations must be positive")
    if any(not np.isfinite(value) or value <= 0 for value in (args.alpha, args.lr, args.tau)):
        parser.error("alpha, learning rate, and tau must be positive and finite")
    if not 0 < args.validation_fraction < 1 or not 0 <= args.group_cut <= 2:
        parser.error("validation fraction must be in (0, 1) and group cut in [0, 2]")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2^32)")
    return args


def seed_for(seed, *coordinates):
    return int(np.random.SeedSequence([seed, *coordinates]).generate_state(1)[0])


def checkpoint_id(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(key.encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate_clients(model, state, test_loaders, device):
    model.load_state_dict(state)
    return {client: evaluate(model, batches, device) for client, batches in test_loaders.items()}


def run_round(start, domains, model, history, args, round_num, selected=None):
    """Collect each Fog against the same immutable Cloud checkpoint."""
    start_id = checkpoint_id(start)
    fog_states = defaultdict(list)
    fog_logs = {}
    fog_counts = []
    test_loaders = {}
    for fog_index, domain in enumerate(domains):
        reports = []
        test_loaders[domain.name] = tests = {}
        for entry in domain.manifest:
            client = entry["client"]
            train = loader(domain.train, entry["train"]["ids"], args.batch_size,
                           seed_for(args.seed, 1, round_num, fog_index, client))
            validation = loader(domain.train, entry["validation"]["ids"], args.batch_size)
            probes = loader(domain.train, entry["probe"]["ids"], len(entry["probe"]["ids"]))
            tests[client] = loader(domain.test, entry["test"]["ids"], args.batch_size)
            reports.append(train_client(
                model, start, client, train, validation, probes, args.local_epochs, args.lr, args.device
            ))
        scores, valid, details = explain_scores(reports, history.setdefault(domain.name, {}))
        rng = np.random.default_rng(seed_for(args.seed, 2, round_num, fog_index))
        candidates, cv = candidate_weights(reports, scores, args.tau, rng, args.permutations)
        ids = [report.client for report in reports]
        groups = reason_groups(valid, ids, args.group_cut)
        sample_weights = candidates["fedavg"][0]
        counts = [report.count for report in reports]
        fog_counts.append(sum(counts))
        fog_logs[domain.name] = fog_log = {
            "start_checkpoint": start_id, "participating_samples": sum(counts),
            "validation_loss_cv": cv, "comparable_loss": cv <= 0.10,
            "clients": {
                report.client: {"training_samples": report.count, "validation_loss": report.validation_loss,
                                "attribution": details[report.client]}
                for report in reports
            },
            "candidates": {},
        }
        names = candidates.keys() if selected is None else (selected,)
        for name in names:
            weights, fallback, permutation = candidates[name]
            state = fog_checkpoint(start, reports, weights)
            fog_states[name].append(state)
            metrics = evaluate_clients(model, state, tests, args.device)
            fog_log["candidates"][name] = {
                "weights": dict(zip(ids, weights.tolist())), "sample_weight_fallback": fallback,
                "shuffled_score_sources": [ids[i] for i in permutation] if permutation is not None else None,
                "heldout": pooled(list(metrics.values())), "clients": metrics,
                "groups": group_statistics(groups, ids, weights, sample_weights, metrics),
            }

    cloud_logs = {}
    cloud_states = {}
    for name, states in fog_states.items():
        state, weights = cloud_checkpoint(start, states, fog_counts)
        cloud_states[name] = state
        by_fog = {
            domain.name: pooled(list(evaluate_clients(model, state, test_loaders[domain.name], args.device).values()))
            for domain in domains
        }
        qualifying = [metrics for fog, metrics in by_fog.items() if fog_logs[fog]["comparable_loss"]]
        cloud_logs[name] = {
            "checkpoint": checkpoint_id(state),
            "fog_weights": dict(zip((domain.name for domain in domains), weights.tolist())),
            "heldout_by_fog": by_fog, "heldout": pooled(list(by_fog.values())),
            "heldout_on_comparable_fogs": pooled(qualifying) if qualifying else None,
        }
    advance = "fedavg" if selected is None else selected
    return cloud_states[advance], {
        "round": round_num, "start_checkpoint": start_id, "broadcast_candidate": advance,
        "broadcast_checkpoint": cloud_logs[advance]["checkpoint"], "fogs": fog_logs, "cloud": cloud_logs,
    }


class Summary:
    """Accumulate scalar metrics by scope and qualification without retaining full round logs."""

    def __init__(self):
        self.metrics = defaultdict(lambda: [0, 0.0, 0.0])
        self.qualifying = defaultdict(list)

    def add(self, scope, subset, name, metrics):
        row = self.metrics[scope, subset, name]
        row[0] += 1
        row[1] += metrics["loss"]
        row[2] += metrics["accuracy"]

    def record(self, record, trajectory):
        for fog, details in record["fogs"].items():
            if details["comparable_loss"]:
                self.qualifying[trajectory].append({
                    "round": record["round"], "fog": fog, "validation_loss_cv": details["validation_loss_cv"],
                })
            for name, values in details["candidates"].items():
                self.add(fog, "all", name, values["heldout"])
                if details["comparable_loss"]:
                    self.add(fog, "comparable", name, values["heldout"])
        for name, values in record["cloud"].items():
            self.add("cloud", "all", name, values["heldout"])
            if values["heldout_on_comparable_fogs"] is not None:
                self.add("cloud", "comparable", name, values["heldout_on_comparable_fogs"])

    def as_dict(self):
        results = {}
        for (scope, subset, name), (count, loss, accuracy) in self.metrics.items():
            results.setdefault(scope, {}).setdefault(subset, {})[name] = {
                "rounds": count, "mean_loss": loss / count, "mean_accuracy": accuracy / count,
            }
        for subsets in results.values():
            subsets.setdefault("comparable", {})
            for candidates in subsets.values():
                shuffled = [metrics for name, metrics in candidates.items() if name.startswith("shuffled_")]
                if shuffled:
                    candidates["shuffled_mean"] = {
                        key: sum(row[key] for row in shuffled) / len(shuffled)
                        for key in ("mean_loss", "mean_accuracy")
                    }
                    candidates["shuffled_mean"]["permutations"] = len(shuffled)
        return {"qualifying_fog_rounds": dict(self.qualifying), "metrics": results}


def write_json(path, payload):
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but PyTorch cannot access a CUDA device.")
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}. Choose a new run directory.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    domains = []
    for fog_index, name in enumerate(DOMAINS):
        train, test = load_domain(name, args.data_root, args.download)
        manifest = make_manifest(labels_of(train), labels_of(test), args.clients, args.alpha,
                                 args.validation_fraction, np.random.default_rng(seed_for(args.seed, 0, fog_index)))
        domains.append(Domain(name, train, test, manifest))
    model = CNN(3).to(args.device)
    initial = snapshot(model)
    names = ["fedavg", "loss", "fuseexplain", *(f"shuffled_{i:02d}" for i in range(args.permutations))]
    trajectories = ["paired"] if args.mode == "paired" else names
    states = dict.fromkeys(trajectories, initial)
    histories = {name: {} for name in trajectories}
    summary = Summary()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {
        **vars(args), "data_root": str(args.data_root.resolve()), "output": str(args.output.resolve()),
        "domains": DOMAINS, "initial_checkpoint": checkpoint_id(initial),
        "torch_version": torch.__version__, "numpy_version": np.__version__,
    })
    write_json(args.output / "splits.json", {domain.name: domain.manifest for domain in domains})
    with (args.output / "rounds.jsonl").open("w", encoding="utf-8") as log:
        for round_num in range(1, args.rounds + 1):
            for trajectory in trajectories:
                selected = None if trajectory == "paired" else trajectory
                states[trajectory], record = run_round(
                    states[trajectory], domains, model, histories[trajectory], args, round_num, selected
                )
                log.write(json.dumps({"trajectory": trajectory, **record}, allow_nan=False) + "\n")
                log.flush()
                summary.record(record, trajectory)
                print(f"Round {round_num}/{args.rounds} complete for {trajectory}", flush=True)
    write_json(args.output / "summary.json", summary.as_dict())
    torch.save(states, args.output / "final_checkpoints.pt")


if __name__ == "__main__":
    main()
