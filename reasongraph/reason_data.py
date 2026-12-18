"""Fixed-budget splits and controlled one-Fog data conditions."""

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import CLASSES, PROBES_PER_CLASS


def fixed_manifest(train, test, clients, budgets, alpha, rng, scenario="benchmark", audit=False):
    roles = {"train": "train", "validation": "train", "test": "test", "probe": "train"}
    if audit:
        roles["probe_audit"] = "train"
    labels = {"train": train, "test": test}
    pools = {source: [rng.permutation(np.flatnonzero(y == digit)).tolist() for digit in range(CLASSES)]
             for source, y in labels.items()}
    requested_train = clients * (budgets["train"] + budgets["validation"] + 20 * (1 + audit))
    for source, requested in (("train", requested_train), ("test", clients * budgets["test"])):
        if len(labels[source]) < requested:
            raise ValueError(f"{source}: requested {requested} distinct examples, available {len(labels[source])}")
    entries = [{"client": i, "cohort": "minority" if scenario != "benchmark" and i < 4 else "majority"}
               for i in range(clients)]
    for role in roles:
        if role.startswith("probe"):
            for digit, pool in enumerate(pools["train"]):
                needed = PROBES_PER_CLASS * clients * (2 if audit and role == "probe" else 1)
                if len(pool) < needed:
                    raise ValueError(f"Digit {digit}: requested {needed} remaining probes, available {len(pool)}")
            for entry in entries:
                ids = [pool.pop() for pool in pools["train"] for _ in range(PROBES_PER_CLASS)]
                entry[role] = {"source": "train", "ids": ids, "targets": train[ids].tolist()}

    preferences = rng.dirichlet(np.full(CLASSES, alpha), size=clients)
    for role in ("train", "validation", "test"):
        source = roles[role]
        available = pools[source]
        for client in rng.permutation(clients):
            ids = []
            for _ in range(budgets[role]):
                p = preferences[client] * np.array([bool(pool) for pool in available])
                digit = rng.choice(CLASSES, p=p / p.sum())
                ids.append(available[digit].pop())
            entries[client][role] = {"source": source, "ids": ids}
    seen = {"train": set(), "test": set()}
    for entry in entries:
        for role, source in roles.items():
            split = entry[role]
            ids = split["ids"]
            expected = 20 if role.startswith("probe") else budgets[role]
            if len(ids) != expected or len(set(ids)) != expected or seen[source].intersection(ids):
                raise ValueError(f"Invalid {role} budget or overlapping IDs for client {entry['client']}")
            seen[source].update(ids)
            split["class_counts"] = np.bincount(labels[source][ids], minlength=10).tolist()
            if role.startswith("probe") and split["targets"] != np.repeat(np.arange(10), 2).tolist():
                raise ValueError("Probe class ordering differs from the signature contract")
    return entries


class Condition(Dataset):
    def __init__(self, dataset, scenario, cohort, broken=False):
        self.dataset, self.scenario, self.cohort, self.broken = dataset, scenario, cohort, broken

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.cohort == "minority" and self.scenario == "style":
            # Shear digit strokes while preserving the label.
            theta = image.new_tensor([[1, 0.35, 0], [0, 1, 0]])[None]
            grid = torch.nn.functional.affine_grid(theta, (1, *image.shape), align_corners=False)
            image = torch.nn.functional.grid_sample(image[None], grid, align_corners=False)[0]
        if self.cohort == "minority" and self.scenario == "shortcut":
            image = image.clone()
            index_cue = (int(label) + 5) % 10 if self.broken else int(label)
            image[:, :3, :3] = (index_cue + 1) / 10
        return image, label
