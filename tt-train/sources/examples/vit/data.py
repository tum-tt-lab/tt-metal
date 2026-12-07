# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Batch loading for the ViT example, shared by the datasets (cifar10.py, imagenet.py).

A dataset returns uint8 images and labels for given indices (augmented when given an rng). A Loader
builds whole batches from it (load, augment, patchify, draw the mixup weight) in torch DataLoader worker
processes, ahead of the device. Batches stay uint8: the float work (normalization, mixup) runs on the device,
so the host does less work per image and batches cross shared memory and PCIe in a quarter of the bytes.
An epoch's sample order and each batch's random draws are pure functions of (seed, epoch, batch index), so
results do not depend on the number of workers and a resumed run sees the same batches.

make_loaders builds a run's Loaders from its loader spec: in the training process (local loading) or on each
remote loader server (remote_loader.py), so both make the same batches.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterator, NamedTuple, Protocol

import ml_dtypes
import numpy as np
import torch

import cifar10
import imagenet

DATASETS = {"cifar10": cifar10.CIFAR10, "imagenet": imagenet.ImageNet}
INPUTS_PY = Path(__file__).resolve().parents[2] / "ttml" / "ttml" / "models" / "vit" / "inputs.py"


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
    inputs: np.ndarray  # prepare(images): uint8 pixel patches, or with host_float normalized (and mixed) float32 ones
    # (or their bfloat16 bits as uint16, then_bf16)
    labels: np.ndarray  # (B,) int
    lam: float  # mixup weight: the device mixes lam * image + (1 - lam) * a partner image; 1.0 without mixup


def mixup_lam(alpha: float, rng: np.random.Generator) -> float:
    """big_vision's mixup weight: lam ~ Beta(alpha, alpha), lam = max(lam, 1 - lam)."""
    lam = float(rng.beta(alpha, alpha))
    return max(lam, 1.0 - lam)


def normalize(images: np.ndarray, mean, std) -> np.ndarray:
    """uint8 (B, 3, H, W) -> float32, per-channel standardized."""
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return (images.astype(np.float32) / 255.0 - mean) / std


def then_bf16(prepare: Callable[[np.ndarray], np.ndarray], images: np.ndarray) -> np.ndarray:
    """prepare(images), converted float32 -> bfloat16 in the loader worker (train_vit --host-bf16 loader). Rounds to
    nearest even like ttnn's own conversion, so the device gets the same values. Returned as the uint16 bit patterns,
    which torch and the remote loader's frames can carry; train_vit's Devices.to_device views them as bfloat16 again.
    Use as functools.partial(then_bf16, prepare)."""
    return prepare(images).astype(ml_dtypes.bfloat16).view(np.uint16)


class _Batches(torch.utils.data.Dataset):
    """An (indices, seed or None) item -> one prepared batch; runs in the workers.

    With a seed, the batch is augmented (if augment) and gets a mixup weight (if mixup > 0) drawn from that seed.
    host_float (train_vit --input fp32): the workers also normalize the batch in float32 and mix it; otherwise the
    device does. The batch is split into mix_groups equal parts (one per device, or 1: the whole batch, as before the
    uint8 input), and each image is mixed with its predecessor in its part (the first with the last)."""

    def __init__(
        self, dataset: ImageDataset, prepare: Callable, augment: bool, mixup: float, host_float: bool, mix_groups: int
    ) -> None:
        self.dataset, self.prepare, self.augment, self.mixup = dataset, prepare, augment, mixup
        self.host_float, self.mix_groups = host_float, mix_groups

    def __getitem__(self, item):
        indices, seed = item
        rng = None if seed is None else np.random.default_rng(seed)
        images, labels = self.dataset.load(indices, rng if self.augment else None)
        lam = mixup_lam(self.mixup, rng) if rng is not None and self.mixup > 0 else 1.0
        if self.host_float:
            images = normalize(images, self.dataset.MEAN, self.dataset.STD)
            if lam < 1.0:
                parts = images.reshape(self.mix_groups, -1, *images.shape[1:])  # a full batch: divisible
                images = lam * images + (1.0 - lam) * np.roll(parts, 1, axis=1).reshape(images.shape)
        # torch tensors travel through shared memory
        return torch.from_numpy(self.prepare(images)), torch.from_numpy(labels.astype(np.int64)), lam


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
        prepare: Callable[[np.ndarray], np.ndarray],  # uint8 (B, 3, H, W) images -> Batch.inputs
        *,
        workers: int,
        seed: int = 0,
        augment: bool = False,
        mixup: float = 0.0,
        shard: tuple[int, int] = (0, 1),
        prefetch: int = 2,
        host_float: bool = False,
        mix_groups: int = 1,
    ) -> None:
        """shard (k, n): make only batches k, k + n, k + 2n, ... of each pass (with the same indices and random draws
        as unsharded); n loaders with shards (0, n) ... (n - 1, n) together make every batch (remote_loader.py).
        prefetch: batches in flight per worker (DataLoader prefetch_factor).
        host_float: normalize and mix in the workers (float32 batches), within mix_groups parts (see _Batches)."""
        self.dataset, self.batch_size, self.seed, self.shard = dataset, batch_size, seed, shard
        self._items = _Items()
        self._loader = torch.utils.data.DataLoader(
            _Batches(dataset, prepare, augment, mixup, host_float, mix_groups),
            sampler=self._items,
            batch_size=None,
            num_workers=workers,
            persistent_workers=workers > 0,
            multiprocessing_context="fork" if workers > 0 else None,  # workers share the dataset copy-on-write
            prefetch_factor=prefetch if workers > 0 else None,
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
        k, n = self.shard
        self._items.items = items[k::n]
        for inputs, labels, lam in self._loader:
            yield Batch(inputs.numpy(), labels.numpy(), float(lam))


def _patchify() -> Callable:
    """ttml/models/vit/inputs.py's patchify, loaded by path: importing the ttml package would import ttnn, which the
    remote loader servers cannot (remote_loader.py)."""
    spec = importlib.util.spec_from_file_location("vit_inputs", INPUTS_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.patchify


def make_loaders(
    spec: dict, workers: int, eval_workers: int, shard: tuple[int, int] = (0, 1), prefetch: int = 2
) -> dict[str, Loader]:
    """A Loader per split of a run's loader spec (train_vit.loader_spec); the first split is trained on and gets
    `workers` worker processes, the others `eval_workers`. shard and prefetch: see Loader."""
    dataset_cls = DATASETS[spec["dataset"]]
    data_dir = Path(spec["data_dir"]) if spec["data_dir"] else None
    reads = {"read_threads": spec["read_threads"]} if dataset_cls is imagenet.ImageNet else {}
    prepare = functools.partial(_patchify(), config=SimpleNamespace(**spec["layout"]))
    if spec["bf16"]:
        prepare = functools.partial(then_bf16, prepare)
    return {
        split: Loader(
            dataset_cls(split, data_dir, **reads),
            spec["batch_size"],
            prepare,
            workers=workers if i == 0 else eval_workers,
            seed=spec["seed"],
            augment=s["augment"],
            mixup=s["mixup"],
            shard=shard,
            prefetch=prefetch,
            host_float=spec["host_float"],
            mix_groups=spec["mix_groups"],
        )
        for i, (split, s) in enumerate(spec["splits"].items())
    }
