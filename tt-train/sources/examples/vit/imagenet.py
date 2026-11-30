# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ImageNet-1k (ILSVRC 2012) from the Hugging Face hub, with the standard ResNet/ViT preprocessing:
random resized crop + flip for training, resize 256 + center crop 224 for evaluation.

The dataset is gated: accept its terms on huggingface.co/datasets/ILSVRC/imagenet-1k, log in
(`hf auth login`), then download once on a node with internet (~155 GB in the Hugging Face cache):
    python tt-train/sources/examples/vit/imagenet.py
Jobs read the local cache offline (HF_DATASETS_OFFLINE=1, set by train_vit.sbatch).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from datasets import load_dataset

REPO = "ILSVRC/imagenet-1k"


class ImageNet:
    """The train (1281167) or validation (50000) split; implements data.ImageDataset.

    data_dir is the Hugging Face datasets cache (default: $HF_HOME/datasets).
    """

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)
    IMAGE_SIZE = 224
    NUM_CLASSES = 1000

    def __init__(self, train: bool, data_dir: Path | None = None) -> None:
        self.rows = load_dataset(REPO, split="train" if train else "validation", cache_dir=data_dir)
        self.train_transform = T.Compose([T.RandomResizedCrop(self.IMAGE_SIZE), T.RandomHorizontalFlip()])
        self.eval_transform = T.Compose([T.Resize(256), T.CenterCrop(self.IMAGE_SIZE)])

    def __len__(self) -> int:
        return len(self.rows)

    def load(self, indices: np.ndarray, rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
        rows = self.rows[indices.tolist()]  # decodes the JPEGs
        if rng is None:
            transform = self.eval_transform
        else:
            transform = self.train_transform
            torch.manual_seed(int(rng.integers(2**63)))  # torchvision draws from torch's global RNG
        images = [np.asarray(transform(image.convert("RGB"))).transpose(2, 0, 1) for image in rows["image"]]
        return np.stack(images), np.asarray(rows["label"])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Download ImageNet-1k from the Hugging Face hub (needs login + terms)")
    p.add_argument("--data-dir", type=Path, default=None, help="datasets cache (default: $HF_HOME/datasets)")
    print(load_dataset(REPO, num_proc=8, cache_dir=p.parse_args().data_dir))
