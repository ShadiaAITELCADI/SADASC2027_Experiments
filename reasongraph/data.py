"""Official digit dataset splits and reproducible client manifests."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


DOMAINS = ("mnist", "usps", "svhn", "mnistm", "emnist")
CLASSES = 10
PROBES_PER_CLASS = 2


class MNISTM(Dataset):
    def __init__(self, root, split, transform):
        self.transform = transform
        path = root / f"{split}.npz"
        self.images = None
        self.files = None
        if not path.is_file():
            labels = root / f"mnist_m_{split}_labels.txt"
            if not labels.is_file():
                raise FileNotFoundError(f"MNIST-M requires {path} or the official {labels}")
            rows = [line.split() for line in labels.read_text(encoding="utf-8").splitlines() if line.strip()]
            names = [name for name, _ in rows]
            if len(set(names)) != len(names) or any(
                "/" in name or "\\" in name or ":" in name or name in (".", "..") for name in names
            ):
                raise ValueError(f"Invalid or repeated image names in {labels}")
            self.files = [root / f"mnist_m_{split}" / name for name in names]
            missing = sum(not file.is_file() for file in self.files)
            if missing:
                raise FileNotFoundError(f"{labels}: {missing} listed images are missing")
            self.targets = np.asarray([int(target) for _, target in rows])
            return
        with np.load(path, allow_pickle=False) as archive:
            self.images = archive["images"]
            self.targets = archive["labels"]
        if (
            self.images.ndim != 4 or self.images.shape[-1] != 3
            or self.images.dtype != np.uint8 or self.targets.shape != (len(self.images),)
            or not np.issubdtype(self.targets.dtype, np.integer)
        ):
            raise ValueError(f"Invalid MNIST-M arrays in {path}")
    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        if self.files is not None:
            from PIL import Image

            with Image.open(self.files[index]) as image:
                return self.transform(image.convert("RGB")), int(self.targets[index])
        return self.transform(self.images[index]), int(self.targets[index])


class DigitTransform:
    def __init__(self):
        from torchvision.transforms import Compose, Resize, ToTensor

        self.transform = Compose([ToTensor(), Resize((32, 32), antialias=True)])

    def __call__(self, image):
        image = self.transform(image)
        return image.repeat(3, 1, 1) if image.shape[0] == 1 else image


def load_domain(name, root, download):
    from torchvision import datasets

    transform = DigitTransform()
    if name == "mnistm":
        return tuple(MNISTM(root / name, split, transform) for split in ("train", "test"))
    cls = {
        "mnist": datasets.MNIST, "usps": datasets.USPS,
        "svhn": datasets.SVHN, "emnist": datasets.EMNIST,
    }[name]
    common = dict(root=str(root / name), transform=transform, download=download)
    if name == "svhn":
        return cls(split="train", **common), cls(split="test", **common)
    if name == "emnist":
        common["split"] = "digits"
    return cls(train=True, **common), cls(train=False, **common)


def labels_of(dataset):
    targets = dataset.targets if hasattr(dataset, "targets") else dataset.labels
    labels = np.asarray(targets, dtype=np.int64).reshape(-1)
    if len(labels) != len(dataset) or set(labels.tolist()) != set(range(CLASSES)):
        raise ValueError("Expected all ten digit classes in each official source split")
    return labels


def partition_labels(labels, clients, alpha, rng, probes_per_class=0):
    """Reserve disjoint probes before allocating each remaining class by Dirichlet."""
    partitions = [[] for _ in range(clients)]
    probes = [[] for _ in range(clients)]
    mixtures = []
    for target in range(CLASSES):
        indices = rng.permutation(np.flatnonzero(labels == target))
        reserved = clients * probes_per_class
        if len(indices) < reserved:
            raise ValueError(f"Digit {target}: requested {reserved} probes, available {len(indices)}")
        for client in range(clients):
            start = client * probes_per_class
            probes[client].extend(indices[start:start + probes_per_class].tolist())
        proportions = rng.dirichlet(np.full(clients, alpha))
        mixtures.append(proportions)
        counts = rng.multinomial(len(indices) - reserved, proportions)
        for client, chunk in enumerate(np.split(indices[reserved:], np.cumsum(counts)[:-1])):
            partitions[client].extend(chunk.tolist())
    return partitions, probes, mixtures


def make_manifest(train_labels, test_labels, clients, alpha, validation_fraction, rng):
    partitions, probes, mixtures = partition_labels(
        train_labels, clients, alpha, rng, PROBES_PER_CLASS
    )
    # Use the same label skew for each client's held-out population.
    test = [[] for _ in range(clients)]
    for target, proportions in enumerate(mixtures):
        indices = rng.permutation(np.flatnonzero(test_labels == target))
        counts = rng.multinomial(len(indices), proportions)
        for client, chunk in enumerate(np.split(indices, np.cumsum(counts)[:-1])):
            test[client].extend(chunk.tolist())

    manifest = []
    for client, ids in enumerate(partitions):
        ids = rng.permutation(ids).tolist()
        validation_count = max(1, round(len(ids) * validation_fraction))
        if len(ids) <= validation_count or not test[client]:
            raise ValueError(
                f"Client {client}: requested {validation_count} validation, at least one train "
                f"and one test sample, available {len(ids)} train-source and {len(test[client])} test"
            )
        manifest.append({
            "client": client,
            "train": {"source": "train", "ids": ids[validation_count:]},
            "validation": {"source": "train", "ids": ids[:validation_count]},
            "probe": {"source": "train", "ids": probes[client],
                      "targets": train_labels[probes[client]].tolist()},
            "test": {"source": "test", "ids": test[client]},
        })
    validate_manifest(manifest, train_labels, test_labels)
    for entry in manifest:
        for role in ("train", "validation", "probe", "test"):
            labels = test_labels if role == "test" else train_labels
            entry[role]["class_counts"] = np.bincount(labels[entry[role]["ids"]], minlength=CLASSES).tolist()
    return manifest


def validate_manifest(manifest, train_labels, test_labels):
    seen = {"train": set(), "test": set()}
    for entry in manifest:
        for role in ("train", "validation", "probe", "test"):
            split = entry[role]
            source = "test" if role == "test" else "train"
            labels = test_labels if role == "test" else train_labels
            ids = split["ids"]
            if split["source"] != source or not ids or min(ids) < 0 or max(ids) >= len(labels):
                raise ValueError(f"Client {entry['client']}: invalid {role} source or IDs")
            if len(set(ids)) != len(ids) or seen[source].intersection(ids):
                raise ValueError(f"Client {entry['client']}: overlapping {role} sample IDs")
            seen[source].update(ids)
            if role == "probe":
                expected = np.repeat(np.arange(CLASSES), PROBES_PER_CLASS).tolist()
                if labels[ids].tolist() != expected or split["targets"] != expected:
                    raise ValueError(f"Client {entry['client']}: invalid probe class coverage")
    if len(seen["train"]) != len(train_labels) or len(seen["test"]) != len(test_labels):
        raise ValueError("Manifest does not account for both official splits")


def loader(dataset, ids, batch_size, seed=None):
    generator = torch.Generator().manual_seed(0 if seed is None else seed)
    return DataLoader(
        Subset(dataset, ids), batch_size=batch_size, shuffle=seed is not None, generator=generator
    )
