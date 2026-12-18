"""Fog weighting, diagnostic groups, and compatible Cloud aggregation."""

import numpy as np
import torch

from .edge import SIGNATURE_LENGTH, validate_state


def unit_weights(values, fallback=None):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Aggregation weights must be finite and nonnegative")
    total = values.sum()
    if total > 0:
        return values / total, False
    if fallback is None:
        raise ValueError("Aggregation requires positive participating sample count")
    return np.asarray(fallback).copy(), True


def valid_signature(vector):
    return (vector is not None and vector.shape == (SIGNATURE_LENGTH,)
            and np.isfinite(vector).all() and np.linalg.norm(vector) > 0)


def cosine(left, right):
    return float(np.clip(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)), -1, 1))


def explain_scores(reports, history):
    valid = {report.client: report.signature for report in reports if valid_signature(report.signature)}
    centroid = np.mean(list(valid.values()), axis=0) if valid else None
    scores = []
    details = {}
    for report in reports:
        if report.client not in valid:
            scores.append(0.0)
            details[report.client] = {"valid": False, "error": report.signature_error or "invalid descriptor"}
            continue
        vector = valid[report.client]
        mass = np.abs(vector)
        p = mass[mass > 0] / mass.sum()
        entropy = float(np.clip(-np.sum(p * np.log(p)) / np.log(SIGNATURE_LENGTH), 0, 1))
        previous = history.get(report.client)
        change = 1 - cosine(vector, previous) if previous is not None else 0.0
        alignment = cosine(vector, centroid) if valid_signature(centroid) else 0.0
        score = alignment * (1 - entropy) * (1 - change)
        scores.append(score)
        details[report.client] = {
            "valid": True, "signature": vector.tolist(), "alignment": alignment,
            "normalized_entropy": entropy, "cosine_change": change,
            "has_previous": previous is not None, "score": score,
        }
    history.update({client: vector.copy() for client, vector in valid.items()})
    return np.asarray(scores), valid, details


def candidate_weights(reports, scores, tau, rng, permutations):
    counts = np.asarray([report.count for report in reports], dtype=np.float64)
    losses = np.asarray([report.validation_loss for report in reports])
    if (counts <= 0).any() or not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Expected positive sample counts and finite, nonnegative validation losses")
    fedavg, _ = unit_weights(counts)
    loss, _ = unit_weights(counts * np.exp(-(losses - losses.min()) / tau))
    fuse, fallback = unit_weights(counts * scores.clip(min=0), fedavg)
    candidates = {
        "fedavg": (fedavg, False, None), "loss": (loss, False, None),
        "fuseexplain": (fuse, fallback, None),
    }
    for index in range(permutations):
        permutation = rng.permutation(len(reports))
        weights, fallback = unit_weights(counts * scores[permutation].clip(min=0), fedavg)
        candidates[f"shuffled_{index:02d}"] = (weights, fallback, permutation.tolist())
    mean_loss = float(losses.mean())
    cv = float(losses.std() / mean_loss) if mean_loss else 0.0
    return candidates, cv


def reason_groups(valid, client_ids, cut):
    from scipy.cluster.hierarchy import fcluster, linkage

    ids = sorted(valid)
    groups = {}
    if len(ids) > 1:
        distances = [1 - cosine(valid[left], valid[right])
                     for i, left in enumerate(ids) for right in ids[i + 1:]]
        cluster_ids = fcluster(linkage(distances, method="complete"), cut, criterion="distance")
        for client, cluster in zip(ids, cluster_ids):
            groups.setdefault(int(cluster), []).append(client)
    elif ids:
        groups[1] = ids
    result = [{"members": members, "valid_signature": True} for members in sorted(groups.values())]
    missing = sorted(set(client_ids) - valid.keys())
    if missing:
        result.append({"members": missing, "valid_signature": False})
    return result


def pooled(metrics):
    count = sum(item["count"] for item in metrics)
    return {
        "count": count,
        "loss": sum(item["loss"] * item["count"] for item in metrics) / count,
        "accuracy": sum(item["accuracy"] * item["count"] for item in metrics) / count,
        "macro_accuracy": sum(item["accuracy"] for item in metrics) / len(metrics),
    }


def group_statistics(groups, ids, weights, sample_weights, metrics):
    position = {client: index for index, client in enumerate(ids)}
    result = []
    for group in groups:
        members = group["members"]
        indices = [position[client] for client in members]
        weight_share = float(weights[indices].sum())
        sample_share = float(sample_weights[indices].sum())
        group_metrics = pooled([metrics[client] for client in members])
        result.append({
            **group, "weight_share": weight_share, "sample_share": sample_share,
            "share_difference": weight_share - sample_share, "heldout": group_metrics,
        })
    return result


def weighted_state(reference, states, weights):
    if len(states) != len(weights) or not np.isclose(sum(weights), 1):
        raise ValueError("Expected one normalized weight per state")
    for state in states:
        validate_state(reference, state)
    combined = {key: torch.zeros_like(value) for key, value in reference.items()}
    for state, weight in zip(states, weights):
        for key in combined:
            combined[key].add_(state[key], alpha=float(weight))
    return combined


def fog_checkpoint(start, reports, weights):
    delta = weighted_state(start, [report.update for report in reports], weights)
    return {key: start[key] + delta[key] for key in start}


def cloud_checkpoint(start, fog_states, counts):
    weights, _ = unit_weights(counts)
    return weighted_state(start, fog_states, weights), weights
