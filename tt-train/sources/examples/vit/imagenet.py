# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ImageNet-1k (ILSVRC 2012) with the preprocessing of "Better plain ViT baselines" (Beyer et al. 2022).

Splits as in the paper: ``train`` = 99% of the official train set, ``minival`` = the other 1% (a fixed
random subset), ``val`` = the official validation set.

Training augmentation (big_vision ``decode_jpeg_and_inception_crop(224)|flip_lr|randaug(2,10)``):
inception crop (RandomResizedCrop, 5-100% of the area), horizontal flip, RandAugment(2 ops, magnitude
10 of 10, grey fill). torchvision's RandAugment op set differs a bit from big_vision's TF one; the
magnitude scale is the same (10 = maximum). Evaluation: resize the shorter side to 256, center crop 224.
MEAN = STD = 0.5 maps pixels to [-1, 1] (big_vision ``value_range(-1, 1)``).

Data: the Hugging Face copy (``ILSVRC/imagenet-1k``, gated: accept the terms on its page and
``hf auth login``), packed into three files per split for random access::

    <data_dir>/<split>.bin          all JPEG bytes back to back (split: train, validation)
    <data_dir>/<split>_offsets.npy  int64 (N + 1,): image i is bin[offsets[i]:offsets[i + 1]]
    <data_dir>/<split>_labels.npy   int16 (N,), the standard 0..999 class index

That is 6 files instead of 1.33M JPEGs (PROJECT and SCRATCH have file-count quotas). The default
data dir is $IMAGENET_DIR (on JURECA, jureca/env.sh points it at the group's shared packed copy), else
$TT_BASE/datasets/imagenet-1k/packed. Download (~155 GB of Parquet) and pack once, with internet:
    python tt-train/sources/examples/vit/imagenet.py --hf-dir HF_DIR --data-dir DATA_DIR
An existing `datasets.load_dataset("ILSVRC/imagenet-1k")` cache is packed without downloading: pass its
version dir (.../ILSVRC___imagenet-1k/default/0.0.0/<hash>) as HF_DIR.
"""

from __future__ import annotations

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

REPO = "ILSVRC/imagenet-1k"
PACKED = {"train": 1_281_167, "validation": 50_000}  # packed split -> images
MINIVAL_FRACTION = 0.01
SPLIT_SEED = 0
# Default concurrent reads per (worker) process (ImageNet read_threads, train_vit --read-threads). A random read on
# JURECA's GPFS scratch takes ~8 ms (p99 ~35 ms), 4x a decode: read one at a time, a worker would wait on I/O most of
# the time.
READ_THREADS = 16


def default_data_dir() -> Path:
    if os.environ.get("IMAGENET_DIR"):
        return Path(os.environ["IMAGENET_DIR"])
    return Path(os.environ.get("TT_BASE") or Path.home()) / "datasets" / "imagenet-1k" / "packed"


class ImageNet:
    """The train (1268355), minival (12812) or val (50000) split; implements data.ImageDataset."""

    MEAN = (0.5, 0.5, 0.5)
    STD = (0.5, 0.5, 0.5)
    IMAGE_SIZE = 224
    NUM_CLASSES = 1000
    SPLITS = ("train", "minival", "val")

    def __init__(self, split: str, data_dir: Path | None = None, read_threads: int = READ_THREADS) -> None:
        """read_threads: JPEG reads in flight per (worker) process; 1 reads one at a time."""
        self.read_threads = read_threads
        if split not in self.SPLITS:
            raise ValueError(f"split {split!r}, expected one of {self.SPLITS}")
        data_dir = data_dir or default_data_dir()
        packed = "validation" if split == "val" else "train"
        self.path = data_dir / f"{packed}.bin"
        if not self.path.exists():
            raise FileNotFoundError(
                f"ImageNet not found in {data_dir}. Set IMAGENET_DIR or download and pack it (see imagenet.py)"
            )
        self.offsets = np.load(data_dir / f"{packed}_offsets.npy")
        labels = np.load(data_dir / f"{packed}_labels.npy").astype(np.int64)
        if split == "val":
            self.rows = np.arange(len(labels))
        else:
            perm = np.random.default_rng(SPLIT_SEED).permutation(len(labels))
            n_minival = int(round(len(labels) * MINIVAL_FRACTION))
            self.rows = np.sort(perm[n_minival:] if split == "train" else perm[:n_minival])
        self.labels = labels[self.rows]
        self.train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.IMAGE_SIZE, scale=(0.05, 1.0), interpolation=InterpolationMode.BILINEAR
                ),
                transforms.RandomHorizontalFlip(),
                # num_magnitude_bins=11: magnitude 10 is the strongest, like big_vision's _MAX_LEVEL = 10
                transforms.RandAugment(num_ops=2, magnitude=10, num_magnitude_bins=11, fill=[128, 128, 128]),
            ]
        )
        self.eval_transform = transforms.Compose(
            [transforms.Resize(256, interpolation=InterpolationMode.BILINEAR), transforms.CenterCrop(self.IMAGE_SIZE)]
        )
        self._fd, self._pool, self._pid = None, None, None

    def __len__(self) -> int:
        return len(self.rows)

    def _read(self, rows: np.ndarray) -> list[bytes]:
        """The JPEG bytes of rows, read_threads preads at a time; file and threads are opened once per (worker)
        process."""
        if self._pid != os.getpid():
            self._fd, self._pid = os.open(self.path, os.O_RDONLY), os.getpid()
            self._pool = ThreadPoolExecutor(self.read_threads)
        spans = [(int(self.offsets[r]), int(self.offsets[r + 1])) for r in rows]
        return list(self._pool.map(lambda span: os.pread(self._fd, span[1] - span[0], span[0]), spans))

    def load(self, indices: np.ndarray, rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
        if rng is None:
            transform = self.eval_transform
        else:
            transform = self.train_transform
            torch.manual_seed(int(rng.integers(2**63)))  # torchvision draws from torch's global RNG
        images = [
            np.asarray(transform(Image.open(io.BytesIO(jpeg)).convert("RGB"))).transpose(2, 0, 1)
            for jpeg in self._read(self.rows[indices])
        ]
        return np.stack(images), self.labels[indices]


def download(hf_dir: Path, workers: int) -> None:
    """The Parquet shards of both splits from the Hugging Face hub (needs login + accepted terms)."""
    from huggingface_hub import snapshot_download

    t = time.time()
    patterns = [f"data/{s}-*.parquet" for s in PACKED]
    snapshot_download(REPO, repo_type="dataset", local_dir=hf_dir, allow_patterns=patterns, max_workers=workers)
    print(f"downloaded to {hf_dir} in {(time.time() - t) / 60:.1f} min", flush=True)


def find_shards(hf_dir: Path, split: str) -> list[Path]:
    """One split's shards in hf_dir: the hub's Parquet files (data/<split>-*.parquet, from download()) or the
    Arrow files of a `datasets.load_dataset` cache (<hf_dir>/*-<split>-*.arrow, hf_dir = the cache's version dir)."""
    return sorted((hf_dir / "data").glob(f"{split}-*.parquet")) or sorted(hf_dir.glob(f"*-{split}-*.arrow"))


def record_batches(shard: Path):
    """The (image, label) record batches of one Parquet or Arrow (IPC stream) shard."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if shard.suffix == ".parquet":
        yield from pq.ParquetFile(shard).iter_batches(columns=["image", "label"])
    else:
        with pa.memory_map(str(shard)) as source:
            yield from pa.ipc.open_stream(source)


def pack(hf_dir: Path, data_dir: Path, split: str) -> None:
    """Rewrite one split's shards (Parquet or Arrow, no cheap random access by index) as the packed files."""
    shards = find_shards(hf_dir, split)
    if not shards:
        raise FileNotFoundError(f"no {split} shards in {hf_dir}")
    n_shards = int(shards[0].stem.rsplit("-of-", 1)[1])
    if len(shards) != n_shards:
        raise FileNotFoundError(f"{split}: {len(shards)} of {n_shards} shards present; download incomplete")
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = data_dir / f"{split}.bin.tmp"
    offsets, labels, pos, t = [0], [], 0, time.time()
    with open(tmp, "wb") as f:
        for k, shard in enumerate(shards):
            for batch in record_batches(shard):
                for b in batch.column("image").field("bytes").to_pylist():
                    f.write(b)
                    pos += len(b)
                    offsets.append(pos)
                labels.extend(batch.column("label").to_pylist())
            if k % 20 == 0 or k == len(shards) - 1:
                print(f"{split}: shard {k + 1}/{len(shards)}, {len(labels)} images, {pos / 1e9:.1f} GB, "
                      f"{pos / 1e6 / (time.time() - t):.0f} MB/s", flush=True)  # fmt: skip
    labels = np.asarray(labels, dtype=np.int16)
    if len(labels) != PACKED[split] or labels.min() < 0 or labels.max() > 999:
        raise ValueError(
            f"{split}: {len(labels)} images (expected {PACKED[split]}), labels {labels.min()}..{labels.max()}"
        )
    np.save(data_dir / f"{split}_offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(data_dir / f"{split}_labels.npy", labels)
    os.replace(tmp, data_dir / f"{split}.bin")  # last, so a present .bin means the split is complete
    print(f"{split}: packed {len(labels)} images, {pos / 1e9:.1f} GB -> {data_dir}", flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Download ImageNet-1k from the Hugging Face hub and pack it")
    p.add_argument(
        "--hf-dir",
        type=Path,
        required=True,
        help="Parquet download dir (deletable after packing) or a datasets Arrow cache dir",
    )
    p.add_argument("--data-dir", type=Path, default=default_data_dir(), help="packed output directory")
    p.add_argument("--workers", type=int, default=8, help="parallel downloads")
    args = p.parse_args()
    todo = [s for s in PACKED if not (args.data_dir / f"{s}.bin").exists()]
    if not todo:
        print(f"already packed: {args.data_dir}")
    else:
        if not all(find_shards(args.hf_dir, s) for s in todo):
            download(args.hf_dir, args.workers)
        for split in todo:
            pack(args.hf_dir, args.data_dir, split)
