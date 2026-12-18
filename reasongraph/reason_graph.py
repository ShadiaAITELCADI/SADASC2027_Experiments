"""Matched ReasonGraph kernels and capped density reweighting."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Graph:
    order: list
    distances: np.ndarray
    affinity: np.ndarray
    bandwidth: float | None
    fallback: str | None
    calibration: str


def usable(vector):
    return vector is not None and np.isfinite(vector).all() and np.linalg.norm(vector) > 0


def build_graph(vectors, order):
    size = len(order)
    if size < 2:
        return Graph(order, np.zeros((size, size)), np.eye(size), None, "fewer_than_two_eligible", "none")
    normalized = np.stack([vectors[i] / np.linalg.norm(vectors[i]) for i in order])
    distances = np.clip(1 - normalized @ normalized.T, 0, 2)
    distances[distances < 1e-12] = 0
    distances = np.sqrt(2 * distances)
    np.fill_diagonal(distances, 0)
    off = distances[np.triu_indices(size, 1)]
    positive = off[off > 0]
    if not len(positive):
        return Graph(order, distances, np.ones_like(distances), None, "identical_descriptors", "none")
    bandwidth = float(np.median(off))
    calibration = "median_off_diagonal"
    if bandwidth == 0:
        bandwidth = float(np.median(positive))
        calibration = "median_positive_off_diagonal"
    return Graph(order, distances, np.exp(-np.log(2) * (distances / bandwidth) ** 2), bandwidth, None, calibration)


def capped_weights(scores, upper, mass):
    """Solve sum(min(upper, multiplier * scores)) = mass."""
    if np.isclose(upper.sum(), mass, atol=1e-14, rtol=0):
        return upper.copy()
    low, high = 0.0, float(np.max(upper / scores))
    for _ in range(64):
        mid = (low + high) / 2
        if np.minimum(upper, mid * scores).sum() < mass:
            low = mid
        else:
            high = mid
    return np.minimum(upper, high * scores)


def coefficients(graph, sample, beta, cap, permutation=None):
    weights = sample.copy()
    if graph.fallback:
        return weights, None, None, None
    order = graph.order
    direct = graph.affinity if permutation is None else graph.affinity[np.ix_(permutation, permutation)]
    # Sample-weighted one-step walks, including the diagonal affinity.
    shares = sample[order]
    neighbors = direct * shares
    transition = neighbors / neighbors.sum(axis=1, keepdims=True)
    roots = np.sqrt(transition)
    overlap = np.clip(roots @ roots.T, 0, 1)
    np.fill_diagonal(overlap, 1)
    affinity = (1 - beta) * direct + beta * overlap
    degrees = affinity @ shares
    scores = shares / degrees
    weights[order] = capped_weights(scores, cap * shares, shares.sum())
    return weights, degrees, scores, affinity
