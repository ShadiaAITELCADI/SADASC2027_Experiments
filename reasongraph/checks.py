"""Small local checks that use synthetic data and require no dataset downloads."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

from models.modelcom import CNN

from .aggregation import candidate_weights, cloud_checkpoint, explain_scores, reason_groups
from .data import DOMAINS, DigitTransform, loader, make_manifest, validate_manifest
from .edge import EdgeReport, describe_maps, integrated_gradients, snapshot, train_client, validate_state
from .run import Domain, checkpoint_id, main, run_round


class Checks(unittest.TestCase):
    def test_disjoint_reproducible_manifest_and_shortfall(self):
        labels = np.tile(np.arange(10), 20)
        args = labels, labels, 3, 0.5, 0.2
        manifest = make_manifest(*args, np.random.default_rng(42))
        self.assertEqual(manifest, make_manifest(*args, np.random.default_rng(42)))
        manifest[0]["validation"]["ids"][0] = manifest[0]["train"]["ids"][0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            validate_manifest(manifest, labels, labels)
        with self.assertRaisesRegex(ValueError, "requested 6 probes, available 1"):
            make_manifest(np.arange(10), labels, 3, 0.5, 0.2, np.random.default_rng(42))

    def test_digit_transform(self):
        transform = DigitTransform()
        gray = transform(np.full((16, 16), 128, dtype=np.uint8))
        rgb = transform(np.zeros((28, 28, 3), dtype=np.uint8))
        self.assertEqual(gray.shape, rgb.shape)
        self.assertEqual(gray.shape, (3, 32, 32))
        torch.testing.assert_close(gray[0], gray[2])

    def test_real_edge_on_synthetic_images(self):
        self.check_real_edge("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_edge_on_synthetic_images(self):
        self.check_real_edge("cuda")

    def check_real_edge(self, device):
        torch.manual_seed(42)
        model = CNN(3).to(device)
        start = snapshot(model)
        labels = torch.arange(10).repeat_interleave(2)
        dataset = TensorDataset(torch.rand(26, 3, 32, 32), torch.cat([labels, labels[:6]]))
        report = train_client(
            model, start, 0, loader(dataset, [20, 21, 22], 2, seed=42),
            loader(dataset, [23, 24, 25], 2), loader(dataset, list(range(20)), 20),
            1, 0.01, device,
        )
        self.assertIsNone(report.signature_error)
        self.assertEqual(report.signature.shape, (60,))
        self.assertTrue(np.isfinite(report.signature).all())
        self.assertEqual(report.count, 3)
        with torch.no_grad():
            expected = torch.nn.functional.cross_entropy(
                model(dataset.tensors[0][23:].to(device)), labels[3:6].to(device)
            )
        self.assertAlmostEqual(report.validation_loss, expected.item(), places=5)
        validate_state(start, report.update)
        with self.assertRaisesRegex(ValueError, "conv1"):
            validate_state(start, snapshot(CNN(1)))

    def test_attribution_normalization_and_ig_path(self):
        maps = torch.ones(20, 2, 2) * 3
        targets = torch.arange(10).repeat_interleave(2)
        result = describe_maps(maps, targets).view(10, 3)
        torch.testing.assert_close(result[0], torch.tensor([0.5, 0, 0.5], dtype=torch.float64))
        # For a linear logit with coefficients of one, zero-baseline IG equals the input.
        linear = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 10, bias=False))
        with torch.no_grad():
            linear[1].weight.fill_(1)
        images = torch.rand(20, 3, 2, 2)
        torch.testing.assert_close(integrated_gradients(linear, images, targets), images.mean(1))

    def test_history_weights_fallback_and_complete_linkage(self):
        vector = np.eye(60)[0]
        other = np.eye(60)[1]
        reports = [EdgeReport(0, {}, 2, 1.0, vector, None), EdgeReport(1, {}, 1, 1.05, other, None)]
        history = {}
        scores, _, details = explain_scores(reports, history)
        np.testing.assert_allclose(scores, [2**-0.5, 2**-0.5])
        self.assertEqual(details[0]["cosine_change"], 0)
        reports[0].signature = None
        explain_scores(reports, history)
        np.testing.assert_array_equal(history[0], vector)
        reports[0].signature = other
        _, _, details = explain_scores(reports, history)
        self.assertEqual(details[0]["cosine_change"], 1)
        weights, cv = candidate_weights(reports, np.zeros(2), 1, np.random.default_rng(9), 20)
        self.assertLessEqual(cv, 0.10)
        self.assertEqual(len(weights), 23)
        self.assertGreater(weights["loss"][0][0], weights["fedavg"][0][0])
        for name, (values, fallback, _) in weights.items():
            self.assertAlmostEqual(values.sum(), 1)
            if name.startswith(("fuseexplain", "shuffled")):
                self.assertTrue(fallback)
                np.testing.assert_allclose(values, [2 / 3, 1 / 3])
        chain = {i: np.array([np.cos(i * 0.3), np.sin(i * 0.3)]) for i in range(3)}
        groups = reason_groups(chain, [0, 1, 2, 3], 0.10)
        self.assertEqual(sorted(len(group["members"]) for group in groups), [1, 1, 2])
        self.assertFalse(groups[-1]["valid_signature"])

    def test_paired_and_selected_cloud_broadcast(self):
        labels = np.tile(np.arange(10), 20)
        images = torch.zeros(len(labels), 3, 1, 1)
        dataset = TensorDataset(images, torch.tensor(labels))
        manifest = make_manifest(labels, labels, 3, 0.5, 0.2, np.random.default_rng(4))
        domains = [Domain(name, dataset, dataset, manifest) for name in DOMAINS]
        model = torch.nn.Linear(1, 1, bias=False)
        start = {"weight": torch.zeros(1, 1)}
        args = SimpleNamespace(seed=42, batch_size=8, local_epochs=1, lr=0.01, device="cpu",
                               tau=1.0, permutations=2, group_cut=0.10)
        starts = []

        def fake_train(model, state, client, train, *args):
            starts.append(checkpoint_id(state))
            return EdgeReport(client, {"weight": torch.tensor([[float(client + 1)]])},
                              len(train.dataset), 1.0 + client / 20, np.eye(60)[client], None)

        def fake_evaluate(model, state, tests, device):
            return {client: {"count": len(batches.dataset), "loss": 1.0, "accuracy": 0.5}
                    for client, batches in tests.items()}

        with patch("reasongraph.run.train_client", side_effect=fake_train), patch(
            "reasongraph.run.evaluate_clients", side_effect=fake_evaluate
        ):
            history = {}
            next_state, first = run_round(start, domains, model, history, args, 1)
            _, second = run_round(next_state, domains, model, history, args, 2)
            independent, selected = run_round(start, domains, model, {}, args, 1, "loss")
        self.assertEqual(starts[:15], [checkpoint_id(start)] * 15)
        self.assertEqual(starts[15:30], [checkpoint_id(next_state)] * 15)
        self.assertEqual(len(starts), 45)
        self.assertEqual(second["start_checkpoint"], first["cloud"]["fedavg"]["checkpoint"])
        self.assertEqual(first["broadcast_checkpoint"], checkpoint_id(next_state))
        self.assertEqual(selected["broadcast_checkpoint"], checkpoint_id(independent))
        self.assertEqual(list(selected["cloud"]), ["loss"])
        self.assertNotEqual(checkpoint_id(independent), checkpoint_id(next_state))
        total = sum(len(client["train"]["ids"]) for client in manifest)
        expected = sum((i + 1) * len(client["train"]["ids"]) for i, client in enumerate(manifest)) / total
        self.assertAlmostEqual(next_state["weight"].item(), expected, places=6)
        combined, shares = cloud_checkpoint(start, [start, {"weight": torch.ones(1, 1)}], [1, 3])
        np.testing.assert_allclose(shares, [0.25, 0.75])
        self.assertEqual(combined["weight"].item(), 0.75)
        for fog in first["fogs"].values():
            memberships = [[group["members"] for group in row["groups"]] for row in fog["candidates"].values()]
            self.assertTrue(all(groups == memberships[0] for groups in memberships))

    def test_five_fog_runner_outputs(self):
        class TinyCNN(torch.nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.conv2 = torch.nn.Conv2d(channels, 4, 1)
                self.classifier = torch.nn.Linear(4, 10)

            def forward(self, images):
                return self.classifier(self.conv2(images).relu().mean((2, 3)))

        class Digits(TensorDataset):
            def __init__(self, copies, seed):
                self.targets = torch.arange(10).repeat(copies)
                images = torch.rand(len(self.targets), 3, 4, 4, generator=torch.Generator().manual_seed(seed))
                super().__init__(images, self.targets)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            argv = ["reasongraph.run", "--output", str(output), "--clients", "2", "--rounds", "2",
                    "--local-epochs", "1", "--permutations", "2", "--batch-size", "8"]
            with patch("sys.argv", argv), patch("reasongraph.run.CNN", TinyCNN), patch(
                "reasongraph.run.load_domain", side_effect=lambda *args: (Digits(12, 40), Digits(8, 41))
            ):
                main()
            self.assertEqual({item.name for item in output.iterdir()}, {
                "config.json", "splits.json", "rounds.jsonl", "summary.json", "final_checkpoints.pt",
            })
            first, second = map(json.loads, (output / "rounds.jsonl").read_text().splitlines())
            self.assertEqual(first["broadcast_checkpoint"], second["start_checkpoint"])
            self.assertEqual(len(first["fogs"]), 5)
            self.assertEqual(len(first["cloud"]), 5)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["metrics"]["cloud"]["all"]["fedavg"]["rounds"], 2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
