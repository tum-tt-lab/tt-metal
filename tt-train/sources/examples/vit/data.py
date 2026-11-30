# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Batch loading for the ViT example, shared by the datasets (cifar10.py, imagenet.py).

Whole batches (load, augment, normalize, patchify) are built ahead of the device in torch DataLoader
worker processes. An epoch's sample order and each batch's augmentation are pure functions of
(seed, epoch, batch index), so results do not depend on the number of workers.
"""

from __future__ import annotations

from typing import Callable, Iterator, Protocol

import numpy as np
import torch


class ImageDataset(Protocol):
    MEAN: tuple[float, float, float]
    STD: tuple[float, float, float]
    IMAGE_SIZE: int
    NUM_CLASSES: int

    def __len__(self) -> int:
        ...

    def load(self, indices: np.ndarray, rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
        """uint8 images (B, 3, IMAGE_SIZE, IMAGE_SIZE) and integer labels (B,); augmented unless rng is None."""


def normalize(images: np.ndarray, mean, std) -> np.ndarray:
    """uint8 (B, 3, H, W) -> float32, per-channel standardized."""
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return (images.astype(np.float32) / 255.0 - mean) / std


class _Batches(torch.utils.data.Dataset):
    """An (indices, augmentation seed or None) item -> one prepared (inputs, labels) batch; runs in the workers."""

    def __init__(self, dataset: ImageDataset, prepare: Callable[[np.ndarray], np.ndarray]) -> None:
        self.dataset = dataset
        self.prepare = prepare

    def __getitem__(self, item):
        indices, seed = item
        images, labels = self.dataset.load(indices, None if seed is None else np.random.default_rng(seed))
        inputs = self.prepare(normalize(images, self.dataset.MEAN, self.dataset.STD))
        return torch.from_numpy(inputs), torch.from_numpy(labels.astype(np.int64))  # torch: shared memory


def batches(
    dataset: ImageDataset,
    batch_size: int,
    prepare: Callable[[np.ndarray], np.ndarray],
    *,
    workers: int,
    epoch: int | None = None,
    seed: int = 0,
    augment: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (prepare(normalized images), labels) numpy batches.

    With epoch: one training epoch in a shuffled order, full batches only, augmented if augment.
    Without: the whole dataset in order (the last batch may be smaller), not augmented.
    """
    train = epoch is not None
    n = len(dataset)
    order = np.random.default_rng([seed, epoch]).permutation(n) if train else np.arange(n)
    stop = n - n % batch_size if train else n
    items = [
        (order[start : start + batch_size], [seed, epoch, b] if train and augment else None)
        for b, start in enumerate(range(0, stop, batch_size))
    ]
    loader = torch.utils.data.DataLoader(
        _Batches(dataset, prepare), sampler=items, batch_size=None, num_workers=workers
    )
    for inputs, labels in loader:
        yield inputs.numpy(), labels.numpy()
