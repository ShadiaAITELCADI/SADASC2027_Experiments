"""Focused checks for the fixed-budget ReasonGraph experiment."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .edge import describe_maps
from .reason_adapters import ALGORITHMS, blend, cloud_result, fog_result, shared_block, spatial_maps
from .reason_data import fixed_manifest
from .reason_graph import Graph, build_graph, coefficients
from .reason_export import main as export_runs
from .reason_run import parse_args


class ReasonChecks(unittest.TestCase):
    def test_default_fixed_budgets_and_probe_order(self):
        labels = np.tile(np.arange(10), 400)
        args = (labels, labels, 10, {"train": 200, "validation": 50, "test": 100}, 0.5)
        manifest = fixed_manifest(*args, np.random.default_rng(42), "shortcut", True)
        self.assertEqual(manifest, fixed_manifest(*args, np.random.default_rng(42), "shortcut", True))
        self.assertEqual([item["client"] for item in manifest if item["cohort"] == "minority"], list(range(4)))
        for role, size in (("train", 200), ("validation", 50), ("test", 100), ("probe", 20), ("probe_audit", 20)):
            self.assertTrue(all(len(item[role]["ids"]) == size for item in manifest))
        train = [i for item in manifest for role in ("train", "validation", "probe", "probe_audit")
                 for i in item[role]["ids"]]
        self.assertEqual(len(train), len(set(train)))
        self.assertEqual(manifest[0]["probe"]["targets"], np.repeat(np.arange(10), 2).tolist())
        with self.assertRaisesRegex(ValueError, "requested"):
            fixed_manifest(labels[:100], *args[1:], np.random.default_rng(42))

    def test_spatial_shift_zero_and_nonfinite(self):
        targets = torch.arange(10).repeat_interleave(2)
        left = torch.zeros(20, 8, 8)
        left[:, 1, 1] = 1
        right = left.roll(4, -1)
        self.assertEqual(torch.cat([spatial_maps(left, targets), spatial_maps(right, targets)]).numel(), 180)
        self.assertFalse(torch.equal(spatial_maps(left, targets), spatial_maps(right, targets)))
        torch.testing.assert_close(describe_maps(left, targets), describe_maps(right, targets))
        self.assertEqual(spatial_maps(torch.zeros_like(left), targets).sum(), 0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            spatial_maps(left * float("nan"), targets)

    def test_identical_and_zero_median(self):
        graph = build_graph([np.ones(3)] * 4, list(range(4)))
        self.assertEqual(graph.fallback, "identical_descriptors")
        weights, *_ = coefficients(graph, np.full(4, 0.25), 0.5, 2)
        np.testing.assert_allclose(weights, np.full(4, 0.25))
        graph = build_graph([np.ones(3)] * 4 + [np.eye(3)[0]], list(range(5)))
        self.assertEqual(graph.calibration, "median_positive_off_diagonal")
        self.assertGreater(graph.bandwidth, 0)

    def test_kernel_half_affinity_at_median(self):
        graph = build_graph(np.eye(2), [0, 1])
        np.testing.assert_allclose(graph.distances, [[0, np.sqrt(2)], [np.sqrt(2), 0]])
        self.assertAlmostEqual(graph.bandwidth, np.sqrt(2))
        np.testing.assert_allclose(graph.affinity, [[1, 0.5], [0.5, 1]])

    def test_disjoint_and_moderate_weights(self):
        sample = np.full(10, 0.1)
        affinities = np.ones((10, 10))
        graph = Graph(list(range(10)), 1 - affinities, affinities, 1.0, None, "test")
        for cross, beta, expected_q, expected_w in (
            (0, 0, 0.40, 0.30),
            (0.5, 0, 0.2727272727, 0.2363636364),
            (0.5, 0.5, 0.2315872237, 0.2157936118),
        ):
            with self.subTest(cross=cross, beta=beta):
                affinities[:8, 8:] = affinities[8:, :8] = cross
                q, _, _, mixed = coefficients(graph, sample, beta, 2)
                w = 0.5 * sample + 0.5 * q
                self.assertAlmostEqual(q[-2:].sum(), expected_q, places=9)
                self.assertAlmostEqual(w[-2:].sum(), expected_w, places=9)
                self.assertAlmostEqual(q.sum(), 1)
                self.assertTrue(np.all(q <= 2 * sample + 1e-12))
                if beta == 0.5:
                    overlap = 5 / np.sqrt(27)
                    np.testing.assert_allclose(mixed[:8, 8:], (cross + overlap) / 2)
                    np.testing.assert_allclose((mixed[:8, 8:] - 0.5 * cross) / beta, overlap)

    def test_isolated_and_ineligible(self):
        sample = np.full(10, 0.1)
        affinity = np.ones((10, 10))
        affinity[-1, :-1] = affinity[:-1, -1] = 0
        graph = Graph(list(range(10)), 1 - affinity, affinity, 1.0, None, "test")
        q, *_ = coefficients(graph, sample, 0.5, 2)
        self.assertAlmostEqual(q[-1], 0.20)
        self.assertAlmostEqual((0.5 * sample + 0.5 * q)[-1], 0.15)
        self.assertAlmostEqual(q.sum(), 1)
        isolated = np.ones((9, 9))
        isolated[-1, :-1] = isolated[:-1, -1] = 0
        graph = Graph(list(range(9)), 1 - isolated, isolated, 1.0, None, "test")
        weights, *_ = coefficients(graph, sample, 0.5, 2)
        self.assertAlmostEqual(weights[8], 0.2)
        self.assertEqual(weights[9], sample[9])
        self.assertAlmostEqual(sum(weights), 1)
        self.assertTrue(np.all(weights <= 2 * sample))

    def test_unequal_sample_shares_weight_destination_columns(self):
        affinity = np.array([[1, 0.5], [0.5, 1]])
        sample = np.array([0.8, 0.2])
        graph = Graph([0, 1], 1 - affinity, affinity, 1.0, None, "test")
        q, degrees, _, mixed = coefficients(graph, sample, 0.5, 2)
        overlap = np.sqrt((8 / 9) * (2 / 3)) + np.sqrt((1 / 9) * (1 / 3))
        self.assertAlmostEqual(mixed[0, 1], (0.5 + overlap) / 2)
        np.testing.assert_allclose(degrees, mixed @ sample)
        self.assertAlmostEqual(q.sum(), 1)
        self.assertTrue(np.all(q <= 2 * sample))

    def test_export_protocol_validation_before_csv(self):
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ("first", "second"))
            config = vars(parse_args(["--algorithm", "fedavg", "--output", str(first)]))
            config.update(data_root=str(config["data_root"]), output=str(first),
                          budgets={"train": 200, "validation": 50, "test": 100},
                          arms=["native", "update", "attribution"], graph_recipe_version=2,
                          distance="Euclidean between L2-normalized descriptors",
                          kernel="exp(-log(2) * (distance / bandwidth)^2)", bandwidth="median",
                          initial_checkpoint="first-checkpoint")
            matched = {**config, "seed": 43, "output": str(second), "data_root": "other-path",
                       "download": True, "initial_checkpoint": "second-checkpoint"}
            for run in (first, second):
                run.mkdir()
                summary = {"arms": {"attribution": {"paired_differences_pp": {"update:all": {"mean": 1}}}}}
                (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (first / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (second / "config.json").write_text(json.dumps(matched), encoding="utf-8")
            stdout = StringIO()
            with redirect_stdout(stdout):
                export_runs([str(first), str(second)])
            self.assertIn("fedavg,benchmark,update:all,2,1,0.0", stdout.getvalue())
            changes = {"beta": 0, "cap": 3, "blend": 0.25, "train_count": 180,
                       "budgets": {**config["budgets"], "test": 90}, "kernel": None,
                       "graph_recipe_version": 3}
            for key, value in changes.items():
                with self.subTest(key=key):
                    different = {**matched, key: value}
                    if value is None:
                        del different[key]
                    (second / "config.json").write_text(json.dumps(different), encoding="utf-8")
                    stdout, stderr = StringIO(), StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                        export_runs([str(first), str(second)])
                    self.assertEqual(error.exception.code, 2)
                    self.assertEqual(stdout.getvalue(), "")
                    for expected in (str(first), str(second), key):
                        self.assertIn(expected, stderr.getvalue())

            legacy = {**matched, "distance": "cosine", "kernel": "exp(-(distance/bandwidth)^2)"}
            del legacy["graph_recipe_version"]
            (second / "config.json").write_text(json.dumps(legacy), encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                export_runs([str(first), str(second)])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn(str(second), stderr.getvalue())
            self.assertIn("graph recipe cannot be identified", stderr.getvalue())

    def test_permutation_is_relabeling(self):
        graph = build_graph(np.array([[1, 0], [1, 0.3], [0, 1.0]]), [0, 1, 2])
        sample = np.full(3, 1 / 3)
        permutation = [2, 0, 1]
        original, _, _, affinity = coefficients(graph, sample, 0.5, 2)
        permuted, _, _, changed = coefficients(graph, sample, 0.5, 2, permutation)
        np.testing.assert_allclose(changed, affinity[np.ix_(permutation, permutation)])
        np.testing.assert_allclose(permuted, original[permutation])
        self.assertFalse(np.allclose(original, permuted))

    def test_shared_block_zero_blend_and_meta_contract(self):
        start = {"conv.weight": torch.ones(2, 2), "classification.weight": torch.ones(2, 2),
                 "classification.bias": torch.ones(2)}
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                shared = shared_block(start, algorithm)
                self.assertEqual("conv.weight" in shared, algorithm in ("fedavg", "fedprox"))
                graph = {key: val * 2 for key, val in shared.items()}
                for key, value in blend(shared, graph, 0).items():
                    torch.testing.assert_close(value, shared[key], atol=0, rtol=0)
                for key, value in blend(shared, graph, 0.5).items():
                    torch.testing.assert_close(value, shared[key] * 1.5)
        maml = SimpleNamespace(algorithm="fedmaml", outer_lr=0.1)
        state, _ = fog_result(None, start, shared_block(start, "fedmaml"), None, None, maml)
        torch.testing.assert_close(state["classification.weight"], start["classification.weight"] * 0.9)
        meta = SimpleNamespace(algorithm="fedga-meta", outer_lr=0.1, coral=0.01)
        adapted = {key: val * 2 for key, val in shared_block(start, "fedga-meta").items()}
        result = cloud_result(start, [adapted], [200], meta)
        torch.testing.assert_close(result["classification.weight"], start["classification.weight"] * 1.1)
        torch.testing.assert_close(result["classification.bias"], start["classification.bias"])
        torch.testing.assert_close(result["conv.weight"], start["conv.weight"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
