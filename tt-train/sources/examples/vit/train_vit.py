# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Train a ViT from scratch on CIFAR-10 or ImageNet-1k with ttml, on one device or data-parallel (DDP) on several.

DDP (--num-devices N > 1): the devices form a 1xN mesh. Parameters are replicated, every micro-batch
of N * --batch-size images is split along the batch dim (each device gets --batch-size), and after
backward the gradients are averaged over the mesh (all-reduce over the Ethernet fabric), so every
device applies the same AdamW update. Needs TT_MESH_GRAPH_DESC_PATH pointing at a 1xN mesh graph
descriptor whose devices are Ethernet-linked (train_vit.sbatch with NDEV=N sets this up).

Gradient accumulation (--accum-steps K): each optimizer step runs K micro-batches, so the global batch
is K * N * --batch-size. ViT-S/16 on ImageNet with the global batch 1024 of Beyer et al. 2022:
1 chip --accum-steps 8, 8 chips --accum-steps 1 (--batch-size 128 in both).

Examples (1 chip, smoke tests):
    python tt-train/sources/examples/vit/train_vit.py --max-steps 50 --eval-batches 2
    python tt-train/sources/examples/vit/train_vit.py --dataset imagenet --model vit-s/16 --max-steps 20 --eval-batches 2
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import math
import os
import sys
import time
from pathlib import Path

import ml_dtypes
import numpy as np
import torch
import ttnn
import ttml
from ttml.checkpointing import load_checkpoint, save_checkpoint
from ttml.common.run_logger import RunLogger
from ttml.common.utils import no_grad, set_seed
from ttml.models.vit import ViT, ViTConfig, patchify, set_recording
from ttml.models.vit.inputs import LAYOUT_FIELDS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cifar10  # noqa: E402
import data  # noqa: E402
import imagenet  # noqa: E402
import remote_loader  # noqa: E402

DATASETS = {"cifar10": cifar10.CIFAR10, "imagenet": imagenet.ImageNet}
# Parameter storage (master weights). With float32, AdamW keeps fp32 params and moments and forward/backward run on
# the params' bf16 view; in bf16, updates below half an ulp (weight decay, late small steps, beta2 decay) are lost.
MASTER_DTYPES = {"float32": ttnn.DataType.FLOAT32, "bfloat16": ttnn.DataType.BFLOAT16}
# --input: where normalization and mixup run. uint8 = on the device (uint8 batches); fp32 = in the loader workers, as
# before the uint8 input (float32 batches, uploaded as bf16).
INPUTS = ("uint8", "fp32")
# --host-bf16 (--input fp32): where a batch's float32 -> bfloat16 conversion runs. One ViT-S/16 batch of 1024 to 8 chips
# (jrc0950, 2026-12-07): ttnn's own conversion is ~310 ms of a 376 ms Tensor.from_numpy (one thread, element by
# element; ml_dtypes does it in ~100 ms), the upload of a bfloat16 array ~67 ms.
HOST_BF16 = ("loader", "ttnn")
# --mixup-partner: the image mixed into each image is its predecessor on the same device (the only choice with
# --input uint8, mixed on the device) or in the whole micro-batch (--input fp32 before --mixup-partner existed).
MIXUP_PARTNERS = ("device", "batch")
MODELS = {
    # ViT-Tiny with 4x4 patches for 32x32 CIFAR
    "vit-ti/4": dict(patch_size=4, embedding_dim=192, num_heads=3, num_blocks=12, dropout=0.1),
    # ViT-S/16 of "Better plain ViT baselines" (Beyer et al. 2022): GAP, fixed sincos2d posemb, tanh pre-logits,
    # big_vision's xavier_uniform encoder init
    "vit-s/16": dict(patch_size=16, embedding_dim=384, num_heads=6, num_blocks=12, dropout=0.0,
                     pool="gap", posemb="sincos2d", head="mlp", encoder_init="xavier", key_bias=False),  # fmt: skip
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_argument_group("model (image size and classes come from the dataset)")
    m.add_argument("--model", choices=MODELS, default="vit-ti/4")
    m.add_argument("--dropout", type=float, default=None, help="default: the model's (vit-ti/4 0.1, vit-s/16 0)")
    t = p.add_argument_group("training")
    t.add_argument("--dataset", choices=DATASETS, default="cifar10")
    t.add_argument("--data-dir", type=Path, default=None, help="dataset location (default: the dataset's own)")
    t.add_argument("--batch-size", type=int, default=128, help="per device and micro-batch")
    t.add_argument("--num-devices", type=int, default=1, help="> 1: data-parallel over a 1xN device mesh")
    t.add_argument(
        "--accum-steps", type=int, default=1, help="micro-batches per optimizer step (gradient accumulation)"
    )
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--max-steps", type=int, default=0, help="> 0 stops after this many steps")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--min-lr-factor", type=float, default=0.01)
    t.add_argument("--warmup-epochs", type=float, default=5.0)
    t.add_argument("--warmup-steps", type=int, default=0, help="> 0 overrides --warmup-epochs")
    t.add_argument("--weight-decay", type=float, default=0.05)
    t.add_argument("--clip-grad-norm", type=float, default=1.0, help="0 disables clipping")
    t.add_argument("--master-dtype", choices=MASTER_DTYPES, default="float32", help="parameter and AdamW state dtype")
    t.add_argument("--no-augment", action="store_true")
    t.add_argument("--mixup", type=float, default=0.0, help="mixup Beta(a, a) parameter; 0 disables")
    t.add_argument(
        "--loader-workers",
        type=int,
        default=4,
        help="host processes that load, augment and patchify (uint8) upcoming batches while the device trains "
        "(0: inline)",
    )
    t.add_argument(
        "--loader-servers",
        type=int,
        default=0,
        help="> 0: batches come from this many remote loader servers instead of --loader-workers (remote_loader.py; "
        "train_vit.sbatch starts them on CPU nodes)",
    )
    t.add_argument("--loader-dir", type=Path, default=None, help="rendezvous directory shared with the loader servers")
    t.add_argument(
        "--input",
        choices=INPUTS,
        default="uint8",
        help="input pipeline: uint8 = the device normalizes and mixes uint8 batches; fp32 = the loader workers do, in "
        "float32 (the pipeline before the uint8 input; with --mixup-partner batch, same results)",
    )
    t.add_argument(
        "--host-bf16",
        choices=HOST_BF16,
        default=None,
        help="--input fp32: where a batch's float32 -> bfloat16 conversion runs (same values either way): loader "
        "(default) = in the loader workers (local or remote), which ship bfloat16 (half the bytes); ttnn = in the "
        "training process, inside the upload (Tensor.from_numpy: slow, as before)",
    )
    t.add_argument(
        "--mixup-partner",
        choices=MIXUP_PARTNERS,
        default=None,
        help="the image mixed into each image: its predecessor on the same device (default; the only choice with "
        "--input uint8) or in the whole micro-batch (--input fp32: the pipeline before the uint8 input)",
    )
    t.add_argument(
        "--read-threads",
        type=int,
        default=imagenet.READ_THREADS,
        help="imagenet: JPEG reads in flight per loader worker (1: one at a time)",
    )
    t.add_argument("--seed", type=int, default=42)
    o = p.add_argument_group("eval / logging / checkpoints")
    o.add_argument("--eval-every", type=int, default=1, help="evaluate every N epochs")
    o.add_argument("--eval-batches", type=int, default=0, help="> 0 limits each eval split to N batches")
    o.add_argument("--log-every", type=int, default=20)
    o.add_argument(
        "--diag-every",
        type=int,
        default=0,
        help="> 0: every N steps, per-parameter grad (before clipping) and weight norms and per-block max "
        "|residual| and |attention logit| (per head), to diag-<metrics name> as step,name,value rows",
    )
    o.add_argument("--metrics", type=Path, default=None, help="CSV file for step/loss/lr/accuracy")
    o.add_argument("--wandb-project", default=None, help="log to this wandb project (off if unset)")
    o.add_argument("--wandb-name", default=None, help="wandb run name (default: vit-<slurm job id>)")
    o.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="saved after every epoch (and kept as <stem>-epochNNN<suffix>), resumed from if present",
    )
    args = p.parse_args()
    if args.num_devices < 1 or args.accum_steps < 1:
        p.error("--num-devices and --accum-steps must be >= 1")
    if args.read_threads < 1:
        p.error("--read-threads must be >= 1")
    if args.input == "fp32":
        args.host_bf16 = args.host_bf16 or "loader"
        args.mixup_partner = args.mixup_partner or "device"
    elif args.host_bf16 is not None or args.mixup_partner == "batch":
        p.error("--host-bf16 and --mixup-partner batch apply to --input fp32 only")
    else:
        args.mixup_partner = "device"
    if args.loader_servers > 0 and args.loader_dir is None:
        p.error("--loader-servers needs --loader-dir")
    return args


TRAIN_COLUMNS = [
    "epoch",
    "images_seen",
    "train/loss",
    "train/lr",
    "train/img_per_s",
    "train/data_wait",  # share of the time spent waiting for the loader workers
    # stability diagnostics, at logged steps only
    "train/grad_norm",  # global grad norm before clipping (empty with --clip-grad-norm 0)
    "train/logit_absmax",  # largest |logit| of the last micro-batch
    "train/tanh_saturated",  # share of tanh pre-logits outputs with |y| > TANH_SATURATED (head="mlp" only)
]
TANH_SATURATED = 0.99
EVAL_METRICS = ["loss", "prec@1"]  # logged as <split>/<metric>, e.g. test/prec@1


class Devices:
    """The opened device(s) plus the host<->mesh batch mapping.

    One device: plain open_device, tensors are copied as they are.
    N devices: a 1xN mesh with DDP; batch tensors are sharded along dim 0 (mapper) and outputs are
    concatenated back along dim 0 (composer). Tensors created without a mapper (parameters, the
    attention mask) are replicated on every device.

    --input uint8: mixup runs on the device(s), after the upload: each image is mixed with its predecessor on the same
    device (the first with the last), so it needs no data from other devices; mix_partners gives their labels.
    --input fp32: the batch arrives normalized and mixed (each image with its predecessor on the same device, or in the
    whole micro-batch: --mixup-partner) and is uploaded as bf16 (--host-bf16 says where it is converted).
    """

    DP_AXIS = 1  # mesh (1, N): the data-parallel axis
    REDUCE_DTYPE = ttnn.DataType.FLOAT32  # the cross-device gradient sum; the average is cast back to bf16

    def __init__(self, num_devices: int, input: str = "uint8", mixup_partner: str = "device") -> None:
        self.n, self.input, self.mixup_partner = num_devices, input, mixup_partner
        self.ctx = ttml.autograd.AutoContext.get_instance()
        if self.n > 1:
            ttml.open_device_mesh(ttml.Mesh((1, self.n), ("_", "dp")))
            self.ctx.initialize_parallelism_context(ttml.autograd.DistributedConfig(enable_ddp=True, enable_tp=False))
            device = self.ctx.get_device()
            self.mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(device, 0)
            self.composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)
        else:
            self.ctx.open_device()
            self.mapper = self.composer = None

    def close(self) -> None:
        ttml.close_device_mesh()  # closes the device (and fabric) in both modes

    def to_device(self, pixels: np.ndarray, y: np.ndarray, lam: float = 1.0):
        """Host batch (data.Batch inputs: uint8 pixel patches, labels) -> (float32 pixels, labels) on device, the
        pixels mixed with weight lam if lam < 1. With N devices each gets len / N."""
        assert len(pixels) % self.n == 0, f"batch {len(pixels)} not divisible by {self.n} devices"
        if self.input == "fp32":  # normalized and mixed in the loader (lam is only for the loss)
            if pixels.dtype == np.uint16:  # bfloat16 bits from the loader workers (--host-bf16 loader)
                pixels = pixels.view(ml_dtypes.bfloat16)
            # A bfloat16 array is uploaded as is; a float32 one is converted by ttnn on the way (--host-bf16 ttnn).
            tt_x = ttml.autograd.Tensor.from_numpy(pixels, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, self.mapper)
            return tt_x, self.labels(y)
        device = self.ctx.get_device()
        # uint8 crosses PCIe (a quarter of float32); the typecast must come before tilize, which rejects uint8.
        x = ttnn.from_torch(torch.from_numpy(pixels), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=device, mesh_mapper=self.mapper)  # fmt: skip
        x = ttnn.to_layout(ttnn.typecast(x, ttnn.DataType.FLOAT32), ttnn.TILE_LAYOUT)
        if lam < 1.0:
            shape = list(x.shape)  # per device
            b = shape[0]
            rolled = ttnn.concat(
                [ttnn.slice(x, [b - 1, 0, 0, 0], shape), ttnn.slice(x, [0, 0, 0, 0], [b - 1, *shape[1:]])], dim=0
            )
            x = ttnn.add(ttnn.multiply(x, lam), ttnn.multiply(rolled, 1.0 - lam))
        return ttml.autograd.Tensor(x, False), self.labels(y)

    def mix_partners(self, y: np.ndarray) -> np.ndarray:
        """The labels of the images mixed into each image of y: its predecessor on the same device, or in the whole
        micro-batch (--mixup-partner batch)."""
        if self.mixup_partner == "batch":
            return np.roll(y, 1)
        return np.roll(y.reshape(self.n, -1), 1, axis=1).reshape(-1)

    def labels(self, y: np.ndarray) -> ttml.autograd.Tensor:
        return ttml.autograd.Tensor.from_numpy(
            y.reshape(-1, 1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, self.mapper
        )

    def to_numpy(self, t: ttml.autograd.Tensor) -> np.ndarray:
        """Device tensor -> host; batch-sharded tensors come back concatenated over all devices."""
        return t.to_numpy(composer=self.composer) if self.composer is not None else t.to_numpy()

    def sync_gradients(self, params) -> None:
        """DDP: average gradients over all devices (no-op on one device), summing in fp32.

        ttml's synchronize_gradients does one all-reduce per parameter (~150 for ViT-Tiny), each
        latency-bound at these sizes. Instead, the gradients of same-shape parameters (e.g. the 12
        blocks' qkv weights) are concatenated along dim 0, each bucket is averaged once and the result is
        sliced back out: ~13 collectives. The result matches per-parameter sync up to one bf16 rounding step
        in a few elements.
        """
        if self.n == 1:
            return
        buckets = collections.defaultdict(list)
        for t in params.values():
            if t.is_grad_initialized():
                g = t.get_grad()
                buckets[(tuple(g.shape), g.dtype)].append((t, g))
        for (shape, _), members in buckets.items():
            grads = [g for _, g in members]
            flat = grads[0] if len(grads) == 1 else ttnn.concat(grads, dim=0)
            avg = ttml.core.distributed.synchronize_tensor(flat, [self.DP_AXIS], reduce_dtype=self.REDUCE_DTYPE)
            if len(members) == 1:
                members[0][0].set_grad(avg)
                continue
            k = shape[0]
            for i, (t, _) in enumerate(members):
                t.set_grad(ttnn.slice(avg, [i * k, 0, 0, 0], [(i + 1) * k, *shape[1:]]))


def host_logits(devices: Devices, logits: ttml.autograd.Tensor, config: ViTConfig) -> np.ndarray:
    return devices.to_numpy(logits).astype(np.float32).reshape(-1, config.num_classes)


def host_loss(devices: Devices, logits: np.ndarray, b: data.Batch) -> float:
    """The training loss of a batch, mixup included."""
    loss = host_cross_entropy(logits, b.labels)
    if b.lam == 1.0:
        return loss
    return b.lam * loss + (1.0 - b.lam) * host_cross_entropy(logits, devices.mix_partners(b.labels))


def host_cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    """Mean CE in fp32 on the host. The device loss is a bf16 scalar whose batch mean is too coarse to log."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(y)), y].mean())


def lr_at(step: int, total: int, warmup: int, base: float, min_factor: float) -> float:
    """Linear warmup, then cosine decay to base * min_factor."""
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * progress)))


def train_step(
    model: ViT,
    optimizer,
    devices: Devices,
    params,
    batches: list[data.Batch],
    clip_grad_norm: float,
    inspect_grads=None,
):
    """One optimizer step: forward and backward of each micro-batch (gradients accumulate), DDP gradient
    average, clipping, update. Returns the last micro-batch's (logits, loss) and the global gradient norm
    before clipping (a device tensor; None without clipping).

    With mixup the loss is lam * CE(labels) + (1 - lam) * CE(devices.mix_partners(labels)). The caller sets the
    learning rate before and calls ctx.reset_graph() once it has read the outputs. inspect_grads(params) runs on
    the averaged gradients before clipping.
    """
    optimizer.zero_grad()
    for i, b in enumerate(batches):
        if i > 0:
            devices.ctx.reset_graph()  # the previous micro-batch's graph; its gradients stay in the parameters
        tt_x, tt_y = devices.to_device(b.inputs, b.labels, b.lam)
        logits = model(tt_x)
        loss = ttml.ops.loss.cross_entropy_loss(logits, tt_y, ttml.ops.ReduceType.MEAN)
        if b.lam < 1.0:
            tt_y_mix = devices.labels(devices.mix_partners(b.labels))
            loss_mix = ttml.ops.loss.cross_entropy_loss(logits, tt_y_mix, ttml.ops.ReduceType.MEAN)
            loss = loss * b.lam + loss_mix * (1.0 - b.lam)
        (loss * (1.0 / len(batches)) if len(batches) > 1 else loss).backward(False)
    devices.sync_gradients(params)  # clip below sees the averaged gradients
    if inspect_grads is not None:
        inspect_grads(params)
    grad_norm = ttml.core.clip_grad_norm(params, clip_grad_norm, 2.0, False) if clip_grad_norm > 0 else None
    optimizer.step()
    model.zero_key_biases()  # no-op unless key_bias=False
    return logits, loss, grad_norm


class Diagnostics:
    """Per-layer stability diagnostics (--diag-every), appended to a CSV as step,name,value rows:
    grad_norm/<param> (DDP-averaged, before clipping), weight_norm/<param> (fp32 masters), and per block
    block<i>/resid_absmax, block<i>/attn_logit_absmax and .../attn_logit_absmax_h<h> (real query rows only;
    from the last micro-batch, on all devices)."""

    def __init__(self, path: Path, devices: Devices, config: ViTConfig) -> None:
        self.devices, self.config = devices, config
        self.file = path.open("a")
        if path.stat().st_size == 0:
            self.file.write("step,name,value\n")
        self.rows: dict[str, float] = {}

    def _host(self, t: ttnn.Tensor) -> np.ndarray:
        return self.devices.to_numpy(ttml.autograd.Tensor(t, False)).astype(np.float32)

    def _norm(self, t: ttnn.Tensor) -> float:
        sq = ttnn.sum(ttnn.sum(ttnn.multiply(t, t), dim=-1, keepdim=True), dim=-2, keepdim=True)
        return math.sqrt(float(self._host(sq).reshape(self.devices.n, -1)[0].sum()))  # replicated: device 0's

    def grads(self, params) -> None:
        for name, t in params.items():
            if t.is_grad_initialized():
                self.rows[f"grad_norm/{name}"] = self._norm(t.get_grad())

    def finish(self, step: int, model: ViT, params) -> None:
        for name, t in params.items():
            self.rows[f"weight_norm/{name}"] = self._norm(t.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        real = slice(self.config.first_patch_row, self.config.seq_len)
        for i, block in enumerate(model.blocks):
            stats = block.attention.stats
            self.rows[f"block{i}/resid_absmax"] = float(self._host(stats["resid_absmax"])[..., real, :].max())
            per_head = self._host(stats["attn_logit_absmax"])[..., real, :].max(axis=(0, 2, 3))  # (H,)
            self.rows[f"block{i}/attn_logit_absmax"] = float(per_head.max())
            for h, v in enumerate(per_head):
                self.rows[f"block{i}/attn_logit_absmax_h{h}"] = float(v)
        self.file.writelines(f"{step},{k},{v:.6g}\n" for k, v in self.rows.items())
        self.file.flush()
        top = sorted((v, k[10:]) for k, v in self.rows.items() if k.startswith("grad_norm/"))[-3:][::-1]
        blocks = [
            self.rows[f"block{i}/{s}"] for s in ("attn_logit_absmax", "resid_absmax") for i in range(len(model.blocks))
        ]
        n = len(model.blocks)
        print(
            f"diag {step:6d}  top grad norms "
            + ", ".join(f"{k} {v:.3g}" for v, k in top)
            + f"  attn logit max/block {' '.join(f'{v:.0f}' for v in blocks[:n])}"
            + f"  resid max/block {' '.join(f'{v:.0f}' for v in blocks[n:])}",
            flush=True,
        )
        self.rows = {}


def evaluate(model: ViT, devices: Devices, batches, config: ViTConfig) -> tuple[float, float]:
    """Loss and top-1 accuracy over data.Batch-es. A batch not divisible by the device count is padded with
    repeats of its first sample, and the padded logits are dropped."""
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with no_grad():
        for b in batches:
            x, y = b.inputs, b.labels
            if pad := -len(y) % devices.n:
                x = np.concatenate([x, np.repeat(x[:1], pad, axis=0)])
            tt_x, _ = devices.to_device(x, np.resize(y, len(x)))  # padded labels are unused
            logits = host_logits(devices, model(tt_x), config)[: len(y)]
            correct += int((logits.argmax(axis=1) == y).sum())
            loss_sum += host_cross_entropy(logits, y) * len(y)
            total += len(y)
    model.train()
    return loss_sum / total, correct / total


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    micro_batch = args.batch_size * args.num_devices  # images per forward/backward over all devices
    global_batch = micro_batch * args.accum_steps  # images per optimizer step

    dataset_cls = DATASETS[args.dataset]
    train_split, *eval_splits = dataset_cls.SPLITS
    reads = {"read_threads": args.read_threads} if dataset_cls is imagenet.ImageNet else {}
    train_set = dataset_cls(train_split, args.data_dir, **reads)
    eval_sets = {split: dataset_cls(split, args.data_dir, **reads) for split in eval_splits}
    print(f"{args.dataset}: " + ", ".join(f"{s} {len(d)}" for s, d in {train_split: train_set, **eval_sets}.items()))
    model_args = MODELS[args.model] | ({} if args.dropout is None else {"dropout": args.dropout})
    config = ViTConfig(image_size=dataset_cls.IMAGE_SIZE, num_classes=dataset_cls.NUM_CLASSES,
                       pixel_mean=dataset_cls.MEAN, pixel_std=dataset_cls.STD, host_normalized=args.input == "fp32",
                       **model_args)  # fmt: skip

    # Before the devices open (see data.Loader). split -> (dataset, augment, mixup)
    splits = {
        train_split: (train_set, not args.no_augment, args.mixup),
        **{s: (d, False, 0.0) for s, d in eval_sets.items()},
    }
    mix_groups = 1 if args.mixup_partner == "batch" else args.num_devices  # --input fp32: mixup in the loader workers
    if args.loader_servers > 0:
        spec = {
            "dataset": args.dataset,
            "data_dir": str(args.data_dir.resolve()) if args.data_dir else None,
            "batch_size": micro_batch,
            "seed": args.seed,
            "layout": {f: getattr(config, f) for f in LAYOUT_FIELDS},  # patchify's config on the servers
            "host_float": args.input == "fp32",
            "mix_groups": mix_groups,
            "bf16": args.host_bf16 == "loader",
            "read_threads": args.read_threads,
            "loaders": {s: {"split": s, "augment": aug, "mixup": mix} for s, (_, aug, mix) in splits.items()},
        }
        loaders = remote_loader.connect(args.loader_dir, args.loader_servers, spec)
    else:
        prepare = functools.partial(patchify, config=config)
        if args.host_bf16 == "loader":
            prepare = functools.partial(data.then_bf16, prepare)
        loaders = {s: data.Loader(d, micro_batch, prepare, workers=args.loader_workers, seed=args.seed, augment=aug,
                                  mixup=mix, host_float=args.input == "fp32", mix_groups=mix_groups)
                   for s, (d, aug, mix) in splits.items()}  # fmt: skip
    train_loader = loaders[train_split]
    eval_loaders = {split: loaders[split] for split in eval_splits}

    devices = Devices(args.num_devices, args.input, args.mixup_partner)
    ctx = devices.ctx
    try:
        model = ViT(config)
        params = model.parameters()
        n_params = sum(int(np.prod(t.shape())) for t in params.values())
        print(
            f"ViT: {config}\n  tokens {config.seq_len} (padded {config.padded_seq_len}), "
            f"patch_dim {config.patch_dim}, params {n_params / 1e6:.2f}M"
        )

        # Before the optimizer (its state follows the param dtype) and before a checkpoint load (which casts into it).
        ttml.core.store_trainable_parameters_as(params, MASTER_DTYPES[args.master_dtype])
        optimizer = ttml.optimizers.create_optimizer(
            {  # AdamW; no weight decay on biases, LayerNorm and position embeddings
                "type": "AdamW",
                "lr": args.lr,
                "beta1": 0.9,
                "beta2": 0.999,
                "epsilon": 1e-8,
                "weight_decay": args.weight_decay,
                "param_groups": [{"modules": ["bias", "gamma", "beta", "pos_emb"], "weight_decay": 0.0}],
            },
            params,
        )

        steps_per_epoch = len(train_set) // global_batch  # drop the last partial batch
        total_steps = args.max_steps or args.epochs * steps_per_epoch
        warmup_steps = args.warmup_steps or int(args.warmup_epochs * steps_per_epoch)
        print(
            f"{total_steps} steps ({steps_per_epoch}/epoch), global batch {global_batch} "
            f"({args.accum_steps} accum x {args.num_devices} device(s) x {args.batch_size}), warmup {warmup_steps}"
        )

        step, epoch = 0, 0
        if args.checkpoint and args.checkpoint.exists():
            header = load_checkpoint(str(args.checkpoint), model_params=params, optimizer=optimizer)
            step, epoch = header["step"], header["epoch"]
            model.zero_key_biases()  # a checkpoint from a key_bias=True run: no function change, see ViTConfig
            print(f"resumed from {args.checkpoint}: epoch {epoch}, step {step}")

        job_id = os.environ.get("SLURM_JOB_ID")
        diag = None
        if args.diag_every > 0:
            diag_path = args.metrics.with_name(f"diag-{args.metrics.name}") if args.metrics else Path("diag.csv")
            diag = Diagnostics(diag_path, devices, config)
        logger = RunLogger(
            csv_path=args.metrics,
            columns=TRAIN_COLUMNS + [f"{split}/{m}" for split in eval_splits for m in EVAL_METRICS],
            wandb_project=args.wandb_project,
            run_name=args.wandb_name or (f"vit-{job_id}" if job_id else None),
            config={
                **vars(args),
                "global_batch_size": global_batch,
                **{f"model/{k}": v for k, v in dataclasses.asdict(config).items()},
            },
            tags=["vit", args.dataset] + (["ddp", f"{args.num_devices}dev"] if args.num_devices > 1 else []),
            # x-axis: training images seen; steps are not comparable across device counts (global batch N x 128)
            step_metric="images_seen",
        )
        logger.summary(n_params=n_params, total_steps=total_steps)
        with logger:
            model.train()
            first_step = last_log_step = step  # first_step > 0 after a resume
            data_wait, t0 = 0.0, time.time()

            def log(row: dict) -> None:
                logger.log({"epoch": epoch, "images_seen": step * global_batch, **row}, step=step)

            while step < total_steps:
                micro_batches = train_loader.epoch(epoch)
                for _ in range(steps_per_epoch):
                    if step >= total_steps:
                        break
                    t = time.time()
                    batches = [next(micro_batches) for _ in range(args.accum_steps)]
                    data_wait += time.time() - t
                    lr = lr_at(step, total_steps, warmup_steps, args.lr, args.min_lr_factor)
                    optimizer.set_lr(lr)
                    diag_step = diag is not None and (step + 1) % args.diag_every == 0
                    set_recording(model, diag_step)
                    logits, _, grad_norm = train_step(
                        model,
                        optimizer,
                        devices,
                        params,
                        batches,
                        args.clip_grad_norm,
                        inspect_grads=diag.grads if diag_step else None,
                    )
                    step += 1
                    if diag_step:
                        diag.finish(step, model, params)

                    if step % args.log_every == 0 or step == first_step + 1:
                        logits_np = host_logits(devices, logits, config)
                        loss_val = host_loss(devices, logits_np, batches[-1])
                        row = {"train/loss": loss_val, "train/lr": lr,
                               "train/logit_absmax": float(np.abs(logits_np).max())}  # fmt: skip
                        if grad_norm is not None:  # replicated on every device
                            row["train/grad_norm"] = float(devices.to_numpy(grad_norm).max())
                        if model.pre_logits_value is not None:
                            y = devices.to_numpy(ttml.autograd.Tensor(model.pre_logits_value, False))
                            row["train/tanh_saturated"] = float((np.abs(y) > TANH_SATURATED).mean())
                        # after the reads above, which wait for the device; a run's first step includes compilation
                        if step > first_step + 1:
                            elapsed = time.time() - t0
                            row |= {"train/img_per_s": (step - last_log_step) * global_batch / elapsed,
                                    "train/data_wait": data_wait / elapsed}  # fmt: skip
                        t0, last_log_step, data_wait = time.time(), step, 0.0
                        print(
                            f"step {step:6d}  epoch {epoch}  lr {lr:.2e}  loss {loss_val:.4f}  "
                            f"{row.get('train/img_per_s', 0.0):7.1f} img/s  "
                            f"data wait {row.get('train/data_wait', 0.0):.0%}  "
                            f"grad norm {row.get('train/grad_norm', float('nan')):.3g}  "
                            f"|logit| max {row['train/logit_absmax']:.3g}  "
                            f"tanh sat {row.get('train/tanh_saturated', float('nan')):.1%}",
                            flush=True,
                        )
                        log(row)
                    ctx.reset_graph()

                epoch += 1
                if epoch % args.eval_every == 0 or step >= total_steps:
                    row = {}
                    for split, split_loader in eval_loaders.items():
                        split_batches = split_loader.in_order(args.eval_batches)
                        row[f"{split}/loss"], row[f"{split}/prec@1"] = evaluate(model, devices, split_batches, config)
                    print(
                        f"== epoch {epoch}  step {step}  "
                        + "  ".join(
                            f"{split} loss {row[f'{split}/loss']:.4f} prec@1 {row[f'{split}/prec@1'] * 100:.2f}%"
                            for split in eval_loaders
                        ),  # fmt: skip
                        flush=True,
                    )
                    log(row)
                if args.checkpoint:
                    save_checkpoint(str(args.checkpoint), header={"epoch": epoch, "step": step},
                                    model_params=params, optimizer=optimizer)  # fmt: skip
                    # Keep every epoch: a hard link survives the next save, which replaces the file by a rename.
                    kept = args.checkpoint.with_name(f"{args.checkpoint.stem}-epoch{epoch:03d}{args.checkpoint.suffix}")
                    kept.unlink(missing_ok=True)  # a rerun of this epoch after a resume
                    os.link(args.checkpoint, kept)
                t0, last_log_step, data_wait = time.time(), step, 0.0  # rates without eval and checkpointing
    finally:
        devices.close()


if __name__ == "__main__":
    main()
