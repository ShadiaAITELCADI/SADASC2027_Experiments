"""Run the six-algorithm ReasonGraph benchmark, one algorithm and seed per directory."""

import argparse
import csv
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from models.modelcom import CNN

from .data import DOMAINS, labels_of, load_domain, loader
from .edge import evaluate, snapshot
from .reason_adapters import (
    ALGORITHMS, GENETIC, aggregate, blend, cloud_result, collect, fog_result, genetic_search,
)
from .reason_data import Condition, fixed_manifest
from .reason_graph import build_graph, coefficients, usable
from .run import checkpoint_id, seed_for, write_json


PRIMARY = ("native", "update", "attribution")
METRIC_FIELDS = ("algorithm", "seed", "scenario", "mode", "arm", "round", "level",
                 "group", "condition", "comparable", "count", "correct", "accuracy", "loss")
WEIGHT_FIELDS = ("algorithm", "seed", "scenario", "mode", "arm", "round", "fog", "client",
                 "sample_share", "degree", "raw_score", "graph_coefficient", "capped",
                 "effective_contribution_weight", "eligible", "fallback", "validation_loss")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("sadasc_data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("paired", "end-to-end"), default="paired")
    parser.add_argument("--scenario", choices=("benchmark", "style", "shortcut"), default="benchmark")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--inner-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--outer-lr", type=float, default=0.01)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--coral", type=float, default=0.01)
    parser.add_argument("--ga-generations", type=int, default=10)
    parser.add_argument("--beta", type=float, choices=(0, 0.5), default=0.5)
    parser.add_argument("--blend", type=float, default=0.5)
    parser.add_argument("--cap", type=float, default=2)
    parser.add_argument("--permutations", type=int, default=0)
    parser.add_argument("--prediction", action="store_true")
    parser.add_argument("--legacy-signature", action="store_true")
    parser.add_argument("--probe-audit", action="store_true")
    parser.add_argument("--save-matrices", action="store_true")
    args = parser.parse_args(argv)
    positive = (args.clients, args.rounds, args.local_epochs, args.inner_epochs,
                args.batch_size, args.train_count, args.test_count, args.ga_generations)
    continuous = (args.lr, args.outer_lr, args.alpha, args.cap, args.mu, args.coral)
    if min(positive) < 1 or not np.isfinite(continuous).all() or min(continuous[:3]) <= 0:
        parser.error("Invalid budgets, schedule, or numeric options")
    if not (0 <= args.blend <= 1 and 0 < args.validation_fraction < 1 and args.cap >= 1):
        parser.error("Invalid blend, validation fraction, or cap")
    if min(args.mu, args.coral, args.permutations) < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid seed, regularizer, or permutation count")
    if args.scenario != "benchmark" and args.clients != 10:
        parser.error("Controlled scenarios require ten clients")
    return args


class Synthetic(TensorDataset):
    def __init__(self, count, seed):
        self.targets = torch.arange(10).repeat(count)
        generator = torch.Generator().manual_seed(seed)
        images = torch.rand(len(self.targets), 3, 8, 8, generator=generator)
        super().__init__(images, self.targets)


@dataclass
class Domain:
    name: str
    entries: list
    manifest: list


def prepare_domains(args, budgets):
    domains = []
    names = DOMAINS if args.scenario == "benchmark" else ("mnist",)
    for index, name in enumerate(names):
        if args.synthetic:
            train = Synthetic(args.clients * (budgets["train"] + budgets["validation"] + 4),
                              seed_for(args.seed, 20, index, 0))
            test = Synthetic(args.clients * budgets["test"], seed_for(args.seed, 20, index, 1))
        else:
            train, test = load_domain(name, args.data_root, args.download)
        manifest = fixed_manifest(labels_of(train), labels_of(test), args.clients, budgets, args.alpha,
                                  np.random.default_rng(seed_for(args.seed, 21, index)), args.scenario,
                                  args.probe_audit)
        if args.algorithm in GENETIC:
            for entry in manifest:
                ids = entry["validation"]["ids"]
                cut = (len(ids) + 1) // 2 if args.algorithm == "fedga-meta" else len(ids)
                entry["validation"]["fog_support_ids"] = ids[:cut]
                entry["validation"]["fog_query_ids"] = ids[cut:]
        domains.append(Domain(name, (train, test), manifest))
    return domains


def batches_for(domain, fog, round_num, args):
    train, test = domain.entries
    for entry in domain.manifest:
        datasets = {"train": Condition(train, args.scenario, entry["cohort"]),
                    "test": Condition(test, args.scenario, entry["cohort"])}
        fixed = {}
        for role, split in entry.items():
            if not isinstance(split, dict):
                continue
            seed = seed_for(args.seed, 22, round_num, fog, entry["client"]) if role == "train" else None
            size = len(split["ids"]) if role.startswith("probe") else args.batch_size
            fixed[role] = loader(datasets[split["source"]], split["ids"], size, seed)
        if args.scenario == "shortcut":
            broken = Condition(test, args.scenario, entry["cohort"], broken=True)
            fixed["broken"] = loader(broken, entry["test"]["ids"], args.batch_size)
        yield fixed


def combine_metrics(rows):
    count = sum(item["count"] for item in rows)
    correct = sum(item["correct"] for item in rows)
    return {"count": count, "correct": correct, "accuracy": correct / count,
            "loss": sum(item["loss"] * item["count"] for item in rows) / count}


def stats(matrix):
    off = matrix[np.triu_indices(len(matrix), 1)]
    return dict(zip(("min", "median", "max"), map(float, (off.min(), np.median(off), off.max())))) if len(off) else None


def audit_distances(reports):
    pairs = [(i, item.descriptors["attribution"], item.audit) for i, item in enumerate(reports)
             if usable(item.descriptors["attribution"]) and usable(item.audit)]
    def distance(a, b):
        return float(np.clip(1 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 2))
    return {"within": [{"client": i, "distance": distance(a, b)} for i, a, b in pairs],
            "between": [{"clients": [i, j], "distance": distance(a, b)}
                        for i, a, _ in pairs for j, _, b in pairs if i != j]}


def collect_fog(model, start, private, domain, index, rnd, args):
    batches = list(batches_for(domain, index, rnd, args))
    reports = [collect(model, start, private.get(i, {}), batch, args) for i, batch in enumerate(batches)]
    blocks = [item.shared for item in reports]
    sample = np.asarray([item.count for item in reports], dtype=float)
    count = int(sample.sum())
    sample /= count
    losses = np.asarray([item.validation_loss for item in reports])
    cv = float(losses.std() / losses.mean()) if losses.mean() else 0.0
    support = query = None
    if args.algorithm in GENETIC:
        supports, queries = [], []
        for batch in batches:
            data = batch["validation"].dataset
            cut = (len(data) + 1) // 2 if args.algorithm == "fedga-meta" else len(data)
            supports.append(torch.utils.data.Subset(data, range(cut)))
            queries.append(torch.utils.data.Subset(data, range(cut, len(data))))
        support = DataLoader(ConcatDataset(supports), batch_size=args.batch_size)
        query = DataLoader(ConcatDataset(queries), batch_size=args.batch_size)
        native = genetic_search(model, start, blocks, support, args,
                                np.random.default_rng(seed_for(args.seed, 23, rnd, index)))
    else:
        native = aggregate(blocks, sample)
    vectors = {source: [item.descriptors[source] for item in reports]
               for source in ("attribution", "legacy", "prediction")}
    vectors["update"] = [torch.cat([
        (value - start[key] if args.algorithm in GENETIC else value).flatten()
        for key, value in block.items()
    ]).double().numpy() for block in blocks]
    order = [i for i in range(len(reports)) if all(usable(vectors[src][i]) for src in ("update", "attribution"))]
    return dict(batches=batches, reports=reports, blocks=blocks, sample=sample, count=count, losses=losses,
                cv=cv, native=native, support=support, query=query, order=order, vectors=vectors, graphs={})


def candidate(model, start, fog, arm, args, rng):
    sample, native, order = fog["sample"], fog["native"], fog["order"]
    if arm == "native":
        state, query = fog_result(model, start, native, fog["support"], fog["query"], args)
        return state, query, None, sample, None, None, None
    source = "attribution" if arm.startswith("permuted") else arm
    if source not in fog["graphs"]:
        vectors = fog["vectors"][source]
        eligible = [i for i in order if usable(vectors[i])]
        fog["graphs"][source] = build_graph(vectors, eligible)
    graph = fog["graphs"][source]
    permutation = rng.permutation(len(graph.order)) if arm.startswith("permuted") else None
    weights, degrees, scores, mixed = coefficients(graph, sample, args.beta, args.cap, permutation)
    branch = aggregate(fog["blocks"], weights) if not graph.fallback else None
    blended = blend(native, branch, args.blend) if branch is not None else native
    state, query = fog_result(model, start, blended, fog["support"], fog["query"], args)
    direct = graph.affinity if permutation is None else graph.affinity[np.ix_(permutation, permutation)]
    diag = {"source": source, "order": graph.order, "bandwidth": graph.bandwidth,
            "bandwidth_calibration": graph.calibration, "fallback": graph.fallback,
            "distance": stats(graph.distances), "affinity": stats(direct),
            "selected_affinity": stats(mixed) if mixed is not None else None,
            "permutation": [graph.order[i] for i in permutation] if permutation is not None else None,
            "graph_branch_checkpoint": checkpoint_id(branch) if branch is not None else None,
            "native_branch_checkpoint": checkpoint_id(native)}
    if args.save_matrices:
        distances = graph.distances if permutation is None else graph.distances[np.ix_(permutation, permutation)]
        diag["_matrices"] = (distances, direct, mixed)
    return state, query, diag, weights, degrees, scores, branch


def evaluate_domain(model, state, domain, fog, args):
    rows = []
    for i, batch in enumerate(fog["batches"]):
        model.load_state_dict({**state, **fog["reports"][i].private})
        for key, condition in (("test", "cue_preserved" if args.scenario == "shortcut" else "standard"),
                               ("broken", "cue_broken")):
            if key in batch:
                metrics = evaluate(model, batch[key], args.device)
                metrics["correct"] = round(metrics["accuracy"] * metrics["count"])
                rows.append((domain.manifest[i]["cohort"], condition, metrics))
    return rows


def metric_rows(results, flags, base):
    conditions = sorted({condition for rows in results.values() for _, condition, _ in rows})
    for condition in conditions:
        overall, qualifying = [], []
        cohorts = {}
        for domain, rows in results.items():
            selected = [(cohort, row) for cohort, name, row in rows if name == condition]
            metrics = [row for _, row in selected]
            overall.extend(metrics)
            if flags[domain]:
                qualifying.extend(metrics)
            for cohort, row in selected:
                cohorts.setdefault(cohort, []).append(row)
            yield {**base, "level": "fog", "group": domain, "condition": condition,
                   "comparable": flags[domain], **combine_metrics(metrics)}
        yield {**base, "level": "overall", "group": "all", "condition": condition,
               "comparable": all(flags.values()), **combine_metrics(overall)}
        if qualifying:
            yield {**base, "level": "overall", "group": "comparable_fogs", "condition": condition,
                   "comparable": True, **combine_metrics(qualifying)}
        if base["scenario"] != "benchmark":
            for cohort, metrics in cohorts.items():
                yield {**base, "level": "cohort", "group": cohort, "condition": condition,
                       "comparable": all(flags.values()), **combine_metrics(metrics)}


def summarize(rows, flags, args):
    primary_condition = "cue_preserved" if args.scenario == "shortcut" else "standard"
    arms = sorted({row["arm"] for row in rows})
    summary = {"seed": args.seed, "accuracy_unit": "fraction", "paired_difference_unit": "percentage_points",
               "comparable_fog_rounds": flags, "comparable_fog_round_counts": {
                   arm: sum(entry["arm"] == arm for entry in flags) for arm in arms
               }, "arms": {}}
    for arm in arms:
        selected = [row for row in rows if row["arm"] == arm and row["condition"] == primary_condition
                    and row["level"] == "overall"]
        all_rounds = [row for row in selected if row["group"] == "all"]
        comparable = [row for row in selected if row["group"] == "comparable_fogs"]
        info = {"final": all_rounds[-1], "all_rounds": combine_metrics(all_rounds),
                "comparable": combine_metrics(comparable) if comparable else None,
                "comparable_round_count": len(comparable), "paired_differences_pp": {}}
        if args.mode == "paired":
            for reference in ("native", "update"):
                for group in ("all", "comparable_fogs"):
                    ref = {row["round"]: row["accuracy"] for row in rows
                           if row["arm"] == reference and row["level"] == "overall"
                           and row["group"] == group and row["condition"] == primary_condition}
                    diffs = [100 * (row["accuracy"] - ref[row["round"]]) for row in selected
                             if row["group"] == group and row["round"] in ref]
                    info["paired_differences_pp"][f"{reference}:{group}"] = (
                        {"mean": float(np.mean(diffs)), "final_matched": diffs[-1], "round_count": len(diffs)}
                        if diffs else None
                    )
        if args.scenario == "shortcut":
            comparison = {}
            for row in rows:
                if row["arm"] == arm:
                    comparison.setdefault((row["level"], row["group"], row["round"]), {})[row["condition"]] = row
            drops = [{"level": level, "group": group, "round": rnd,
                      "drop_pp": 100 * (pair["cue_preserved"]["accuracy"] - pair["cue_broken"]["accuracy"])}
                     for (level, group, rnd), pair in comparison.items()]
            info["shortcut_accuracy_drops"] = drops
        summary["arms"][arm] = info
    shuffled = [summary["arms"][arm] for arm in arms if arm.startswith("permuted")]
    if shuffled:
        summary["within_seed_shuffled"] = {
            "permutations": len(shuffled),
            "mean_all_round_accuracy": float(np.mean([row["all_rounds"]["accuracy"] for row in shuffled])),
        }
    return summary


def emit_jsonl(file, row):
    file.write(json.dumps(row, allow_nan=False) + "\n")
    file.flush()


def execute(args, log):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cpu":
        torch.set_num_threads(1)
    budgets = {"train": args.train_count, "test": args.test_count,
               "validation": max(1, round(args.train_count * args.validation_fraction / (1 - args.validation_fraction)))}
    if args.algorithm == "fedga-meta" and budgets["validation"] < 2:
        raise ValueError("FedGA-Meta requires at least two validation examples per client for support and query")
    domains = prepare_domains(args, budgets)
    arms = list(PRIMARY)
    if args.legacy_signature:
        arms.append("legacy")
    if args.prediction:
        arms.append("prediction")
    arms.extend(f"permuted_{i:02d}" for i in range(args.permutations))
    trajectories = ("native",) if args.mode == "paired" else arms
    model = CNN(3).to(args.device)
    initial = snapshot(model)
    states = dict.fromkeys(trajectories, initial)
    personal = {arm: {} for arm in trajectories}
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    base = {key: getattr(args, key) for key in ("algorithm", "seed", "scenario", "mode")}
    write_json(args.output / "config.json", {
        **vars(args), "output": str(args.output), "data_root": str(args.data_root), "arms": arms, "budgets": budgets,
        "initial_checkpoint": checkpoint_id(initial), "git_commit": git,
        "graph_recipe_version": 2,
        "distance": "Euclidean between L2-normalized descriptors",
        "kernel": "exp(-log(2) * (distance / bandwidth)^2)",
        "bandwidth": "median off-diagonal Euclidean distance, then median positive",
        "neighborhood": "Sample-weighted one-step walks with self-links and Bhattacharyya overlap",
        "prediction_dimension": 100 if args.prediction else None,
        "versions": {name: version(name) for name in ("torch", "torchvision", "numpy", "scipy", "pillow")},
    })
    write_json(args.output / "splits.json", {domain.name: domain.manifest for domain in domains})
    rows, comparable_flags = [], []
    with ((args.output / "rounds.jsonl").open("w", encoding="utf-8") as rounds,
          (args.output / "graph_diagnostics.jsonl").open("w", encoding="utf-8") as diagnostics,
          (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as metrics_file,
          (args.output / "client_weights.csv").open("w", newline="", encoding="utf-8") as weights_file):
        metrics_csv = csv.DictWriter(metrics_file, METRIC_FIELDS)
        weights_csv = csv.DictWriter(weights_file, WEIGHT_FIELDS)
        metrics_csv.writeheader()
        weights_csv.writeheader()
        for rnd in range(1, args.rounds + 1):
            reference_start = checkpoint_id(states["native"])
            for trajectory in trajectories:
                start = states[trajectory]
                start_id = checkpoint_id(start)
                fogs = [collect_fog(model, start, personal[trajectory].get(domain.name, {}), domain, i, rnd, args)
                        for i, domain in enumerate(domains)]
                private = {domain.name: {i: report.private for i, report in enumerate(fog["reports"])}
                           for domain, fog in zip(domains, fogs)}
                personal[trajectory] = private
                flags = {domain.name: fog["cv"] <= 0.10 for domain, fog in zip(domains, fogs)}
                records = []
                for arm in (arms if args.mode == "paired" else (trajectory,)):
                    identity = {**base, "arm": arm, "round": rnd}
                    fog_blocks, fog_details, fog_rows = [], {}, []
                    for index, (domain, fog) in enumerate(zip(domains, fogs)):
                        arm_seed = sum(ord(char) * (i + 1) for i, char in enumerate(arm))
                        rng = np.random.default_rng(seed_for(args.seed, 24, rnd, index, arm_seed))
                        block, query, diag, weights, degrees, scores, branch = candidate(model, start, fog, arm, args, rng)
                        fog_blocks.append(block)
                        local_states = {"fog_model": block}
                        if branch is not None and args.algorithm in GENETIC:
                            local_states["genetic_graph_branch"], _ = fog_result(
                                model, start, branch, fog["support"], fog["query"], args
                            )
                        for level, local_block in local_states.items():
                            by_condition = {}
                            for _, condition, metric in evaluate_domain(model, {**start, **local_block}, domain, fog, args):
                                by_condition.setdefault(condition, []).append(metric)
                            for condition, metrics in by_condition.items():
                                fog_rows.append({**identity, "level": level, "group": domain.name,
                                                 "condition": condition, "comparable": flags[domain.name],
                                                 **combine_metrics(metrics)})
                        if diag is not None:
                            if args.save_matrices:
                                distance, direct, mixed = diag.pop("_matrices")
                                path = f"graph-{rnd:03d}-{domain.name}-{arm}.npz"
                                matrices = {"distances": distance, "direct": direct}
                                if mixed is not None:
                                    matrices["selected"] = mixed
                                np.savez_compressed(args.output / path, **matrices)
                                diag["matrices"] = path
                            emit_jsonl(diagnostics, {**identity, "fog": domain.name, **diag})
                        order = diag["order"] if diag else fog["order"]
                        positions = {client: k for k, client in enumerate(order)}
                        for i, report in enumerate(fog["reports"]):
                            pos = positions.get(i)
                            eligible = pos is not None
                            sample = fog["sample"][i]
                            weights_csv.writerow({
                                **identity, "fog": domain.name, "client": i, "sample_share": sample,
                                "degree": degrees[pos] if eligible and degrees is not None else None,
                                "raw_score": scores[pos] if eligible and scores is not None else None,
                                "graph_coefficient": weights[i] if diag else None,
                                "capped": bool(degrees is not None and eligible and np.isclose(weights[i], args.cap * sample)),
                                "effective_contribution_weight": (
                                    (1 - args.blend) * sample + args.blend * weights[i] if diag else sample
                                ) if args.algorithm not in GENETIC else None,
                                "eligible": eligible, "fallback": diag["fallback"] if diag else None,
                                "validation_loss": report.validation_loss,
                            })
                        fog_details[domain.name] = {
                            "comparable_loss": flags[domain.name], "validation_cv": fog["cv"],
                            "query": query, "graph": diag, "sample_count": fog["count"],
                            "signature_errors": [report.signature_error for report in fog["reports"]],
                            "probe_noise": audit_distances(fog["reports"]) if args.probe_audit and arm == "native" else None,
                        }
                        if flags[domain.name]:
                            comparable_flags.append({**identity, "fog": domain.name})
                    state = cloud_result(start, fog_blocks, [fog["count"] for fog in fogs], args)
                    if args.mode == "end-to-end" or arm == "native":
                        states[trajectory] = state
                    results = {domain.name: evaluate_domain(model, state, domain, fog, args)
                               for domain, fog in zip(domains, fogs)}
                    current = fog_rows + list(metric_rows(results, flags, identity))
                    metrics_csv.writerows(current)
                    rows.extend(current)
                    records.append({
                        **identity, "start_checkpoint": start_id, "native_reference_start": reference_start,
                        "candidate_checkpoint": checkpoint_id(state), "fogs": fog_details, "metrics": current,
                    })
                for record in records:
                    emit_jsonl(rounds, {**record, "broadcast_checkpoint": checkpoint_id(states[trajectory]),
                                       "advances_trajectory": args.mode == "end-to-end" or record["arm"] == "native"})
                metrics_file.flush()
                weights_file.flush()
                log(f"round {rnd}/{args.rounds} trajectory {trajectory} complete")
    write_json(args.output / "summary.json", summarize(rows, comparable_flags, args))
    filename = "native_reference.pt" if args.mode == "paired" else "final_checkpoints.pt"
    torch.save({"cloud": states, "private": personal}, args.output / filename)


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with (args.output / "run.log").open("w", encoding="utf-8") as file:
        def log(message):
            line = f"{time.monotonic() - start:.2f}s {message}"
            print(line, flush=True)
            file.write(line + "\n")
            file.flush()
        log(shlex.join(sys.argv if argv is None else ["reasongraph.reason_run", *argv]))
        try:
            execute(args, log)
        except Exception as exc:
            log(f"failed: {exc}")
            raise
        log("complete")


if __name__ == "__main__":
    main()
