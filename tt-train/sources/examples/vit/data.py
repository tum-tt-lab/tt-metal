# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Batch loading for the ViT example, shared by the datasets (cifar10.py, imagenet.py).

A dataset returns uint8 images and labels for given indices (augmented when given an rng). A Loader
builds whole model-ready batches from it (load, augment, normalize, mixup, patchify) in torch DataLoader
worker processes, ahead of the device. An epoch's sample order and each batch's random draws are pure
functions of (seed, epoch, batch index), so results do not depend on the number of workers and a
resumed run sees the same batches.
"""

from __future__ import annotations

from typing import Callable, Iterator, NamedTuple, Protocol

import numpy as np
import torch


class ImageDataset(Protocol):
    MEAN: tuple[float, float, float]
    STD: tuple[float, float, float]
    IMAGE_SIZE: int
    NUM_CLASSES: int
    SPLITS: tuple[str, ...]  # constructor names; the first is trained on, the others are evaluated

    def __init__(self, split: str, data_dir=None) -> None:
        ...

    def __len__(self) -> int:
        ...

    def load(self, indices: np.ndarray, rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
        """uint8 images (B, 3, IMAGE_SIZE, IMAGE_SIZE) and integer labels (B,); augmented unless rng is None."""


class Batch(NamedTuple):
    inputs: np.ndarray  # prepare(normalized images)
    labels: np.ndarray  # (B,) int
    mix_labels: np.ndarray  # mixup partner labels (the same as labels without mixup)
    lam: float  # target = lam * labels + (1 - lam) * mix_labels; 1.0 without mixup


def normalize(images: np.ndarray, mean, std) -> np.ndarray:
    """uint8 (B, 3, H, W) -> float32, per-channel standardized."""
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return (images.astype(np.float32) / 255.0 - mean) / std


def mixup(images: np.ndarray, labels: np.ndarray, alpha: float, rng: np.random.Generator):
    """big_vision mixup of a batch with itself rolled by one: lam ~ Beta(alpha, alpha), lam = max(lam, 1 - lam).

    Returns (mixed images, partner labels, lam)."""
    lam = float(rng.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    return lam * images + (1.0 - lam) * np.roll(images, 1, axis=0), np.roll(labels, 1), lam


class _Batches(torch.utils.data.Dataset):
    """An (indices, seed or None) item -> one prepared batch; runs in the workers.

    With a seed, the batch is augmented (if augment) and mixed (if mixup > 0) with draws from that seed."""

    def __init__(self, dataset: ImageDataset, prepare: Callable, augment: bool, mixup: float) -> None:
        self.dataset, self.prepare, self.augment, self.mixup = dataset, prepare, augment, mixup

    def __getitem__(self, item):
        indices, seed = item
        rng = None if seed is None else np.random.default_rng(seed)
        images, labels = self.dataset.load(indices, rng if self.augment else None)
        x = normalize(images, self.dataset.MEAN, self.dataset.STD)
        labels = labels.astype(np.int64)
        mix_labels, lam = labels, 1.0
        if rng is not None and self.mixup > 0:
            x, mix_labels, lam = mixup(x, labels, self.mixup, rng)
        # torch tensors travel through shared memory
        return torch.from_numpy(self.prepare(x)), torch.from_numpy(labels), torch.from_numpy(mix_labels), lam


class _Items:
    """The DataLoader's sampler: the (indices, seed) items of the current pass, empty until one starts."""

    def __init__(self) -> None:
        self.items: list = []

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


class Loader:
    """Batches of batch_size images from one dataset split, prepared by `workers` processes.

    The worker processes start here and persist across passes. Create loaders before opening the
    devices: once they are open the process maps a lot of device memory, and fork() then fails with
    ENOMEM (seen with an 8-chip mesh).
    """

    def __init__(
        self,
        dataset: ImageDataset,
        batch_size: int,
        prepare: Callable[[np.ndarray], np.ndarray],
        *,
        workers: int,
        seed: int = 0,
        augment: bool = False,
        mixup: float = 0.0,
    ) -> None:
        self.dataset, self.batch_size, self.seed = dataset, batch_size, seed
        self._items = _Items()
        self._loader = torch.utils.data.DataLoader(
            _Batches(dataset, prepare, augment, mixup),
            sampler=self._items,
            batch_size=None,
            num_workers=workers,
            persistent_workers=workers > 0,
            multiprocessing_context="fork" if workers > 0 else None,  # workers share the dataset copy-on-write
        )
        if workers > 0:
            iter(self._loader)  # starts the workers; there are no items yet, so they do no work

    def __len__(self) -> int:
        return len(self.dataset)

    def epoch(self, epoch: int) -> Iterator[Batch]:
        """One training epoch: a shuffled order, full batches only, random draws seeded by (seed, epoch, batch)."""
        n = len(self.dataset)
        order = np.random.default_rng([self.seed, epoch]).permutation(n)
        stop = n - n % self.batch_size
        starts = range(0, stop, self.batch_size)
        return self._run([(order[s : s + self.batch_size], [self.seed, epoch, b]) for b, s in enumerate(starts)])

    def in_order(self, max_batches: int = 0) -> Iterator[Batch]:
        """The whole split in order (the last batch may be smaller), without augmentation or mixup.

        max_batches > 0 stops after that many batches."""
        n = len(self.dataset)
        starts = range(0, n, self.batch_size)[: max_batches or None]
        return self._run([(np.arange(s, min(s + self.batch_size, n)), None) for s in starts])

    def _run(self, items: list) -> Iterator[Batch]:
        self._items.items = items
        for inputs, labels, mix_labels, lam in self._loader:
            yield Batch(inputs.numpy(), labels.numpy(), mix_labels.numpy(), float(lam))
