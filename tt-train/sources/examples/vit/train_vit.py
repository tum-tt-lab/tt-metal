# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Train a ViT from scratch on CIFAR-10 with ttml, on one device or data-parallel (DDP) on several.

DDP (--num-devices N > 1): the devices form a 1xN mesh. Parameters are replicated, every global
batch of N * --batch-size images is split along the batch dim (each device gets --batch-size), and
after backward the gradients are averaged over the mesh (all-reduce over the Ethernet fabric), so
every device applies the same AdamW update. Needs TT_MESH_GRAPH_DESC_PATH pointing at a 1xN mesh
graph descriptor whose devices are Ethernet-linked (train_vit.sbatch with NDEV=N sets this up).

Example (1 chip, smoke test):
    python tt-train/sources/examples/vit/train_vit.py --max-steps 50 --eval-batches 2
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

import numpy as np
import ttnn
import ttml
from ttml.common.run_logger import RunLogger
from ttml.common.utils import no_grad, set_seed
from ttml.models.vit import ViT, ViTConfig, patchify

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cifar10  # noqa: E402
import data  # noqa: E402

DATASETS = {"cifar10": cifar10.CIFAR10}
MODELS = {
    "vit-ti/4": dict(patch_size=4, embedding_dim=192, num_heads=3, num_blocks=12),  # ViT-Tiny for 32x32 CIFAR
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_argument_group("model (image size and classes come from the dataset)")
    m.add_argument("--model", choices=MODELS, default="vit-ti/4")
    m.add_argument("--dropout", type=float, default=0.1)
    t = p.add_argument_group("training")
    t.add_argument("--dataset", choices=DATASETS, default="cifar10")
    t.add_argument("--data-dir", type=Path, default=None, help="dataset location (default: the dataset's own)")
    t.add_argument("--batch-size", type=int, default=128, help="per device; global batch = this * --num-devices")
    t.add_argument("--num-devices", type=int, default=1, help="> 1: data-parallel over a 1xN device mesh")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--max-steps", type=int, default=0, help="> 0 stops after this many steps")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--min-lr-factor", type=float, default=0.01)
    t.add_argument("--warmup-epochs", type=float, default=5.0)
    t.add_argument("--weight-decay", type=float, default=0.05)
    t.add_argument("--clip-grad-norm", type=float, default=1.0, help="0 disables clipping")
    t.add_argument("--no-augment", action="store_true")
    t.add_argument(
        "--loader-workers",
        type=int,
        default=4,
        help="host processes that load, augment and patchify upcoming batches while the device trains (0: inline)",
    )
    t.add_argument("--seed", type=int, default=42)
    o = p.add_argument_group("eval / logging")
    o.add_argument("--eval-every", type=int, default=1, help="evaluate every N epochs")
    o.add_argument("--eval-batches", type=int, default=0, help="> 0 limits each eval split to N batches")
    o.add_argument("--log-every", type=int, default=20)
    o.add_argument("--metrics", type=Path, default=None, help="CSV file for step/loss/lr/accuracy")
    o.add_argument("--wandb-project", default=None, help="log to this wandb project (off if unset)")
    o.add_argument("--wandb-name", default=None, help="wandb run name (default: vit-<slurm job id>)")
    return p.parse_args()


TRAIN_COLUMNS = ["epoch", "images_seen", "train/loss", "train/loss_device_bf16", "train/lr", "train/img_per_s"]
EVAL_METRICS = ["loss", "prec@1"]  # logged as <split>/<metric>, e.g. test/prec@1


class Devices:
    """The opened device(s) plus the host<->mesh batch mapping.

    One device: plain open_device, tensors are copied as they are.
    N devices: a 1xN mesh with DDP; batch tensors are sharded along dim 0 (mapper) and outputs are
    concatenated back along dim 0 (composer). Tensors created without a mapper (parameters, the
    attention mask) are replicated on every device.
    """

    DP_AXIS = 1  # mesh (1, N): the data-parallel axis
    REDUCE_DTYPE = ttnn.DataType.FLOAT32  # the cross-device gradient sum; the average is cast back to bf16

    def __init__(self, num_devices: int) -> None:
        self.n = num_devices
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

    def to_device(self, patches: np.ndarray, y: np.ndarray):
        """Host batch (data.Batch inputs, labels) -> (patches, labels) on device; with N devices each gets len / N."""
        assert len(patches) % self.n == 0, f"batch {len(patches)} not divisible by {self.n} devices"
        tt_x = ttml.autograd.Tensor.from_numpy(patches, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, self.mapper)
        return tt_x, self.labels(y)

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


def create_optimizer(params, lr: float, weight_decay: float):
    """AdamW; no weight decay on biases, LayerNorm and position embeddings."""
    return ttml.optimizers.create_optimizer(
        {
            "type": "AdamW",
            "lr": lr,
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-8,
            "weight_decay": weight_decay,
            "param_groups": [{"modules": ["bias", "gamma", "beta", "pos_emb"], "weight_decay": 0.0}],
        },
        params,
    )


def train_step(model: ViT, optimizer, devices: Devices, params, tt_x, tt_y, clip_grad_norm: float):
    """One optimizer step: forward, backward, DDP gradient average, clipping, update. Returns (logits, loss).

    The caller sets the learning rate before and calls ctx.reset_graph() once it has read the outputs.
    """
    optimizer.zero_grad()
    logits = model(tt_x)
    loss = ttml.ops.loss.cross_entropy_loss(logits, tt_y, ttml.ops.ReduceType.MEAN)
    loss.backward(False)
    devices.sync_gradients(params)  # clip below sees the averaged gradients
    if clip_grad_norm > 0:
        ttml.core.clip_grad_norm(params, clip_grad_norm, 2.0, False)
    optimizer.step()
    return logits, loss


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
    if args.num_devices < 1:
        raise SystemExit("--num-devices must be >= 1")
    set_seed(args.seed)
    global_batch = args.batch_size * args.num_devices

    dataset_cls = DATASETS[args.dataset]
    train_split, *eval_splits = dataset_cls.SPLITS
    train_set = dataset_cls(train_split, args.data_dir)
    eval_sets = {split: dataset_cls(split, args.data_dir) for split in eval_splits}
    print(f"{args.dataset}: " + ", ".join(f"{s} {len(d)}" for s, d in {train_split: train_set, **eval_sets}.items()))
    config = ViTConfig(
        image_size=dataset_cls.IMAGE_SIZE,
        num_classes=dataset_cls.NUM_CLASSES,
        dropout=args.dropout,
        **MODELS[args.model],
    )

    # Before the devices open (see data.Loader).
    loader = functools.partial(data.Loader, batch_size=global_batch, prepare=functools.partial(patchify, config=config),
                               workers=args.loader_workers, seed=args.seed)  # fmt: skip
    train_loader = loader(train_set, augment=not args.no_augment)
    eval_loaders = {split: loader(d) for split, d in eval_sets.items()}

    devices = Devices(args.num_devices)
    ctx = devices.ctx
    try:
        model = ViT(config)
        params = model.parameters()
        n_params = sum(int(np.prod(t.shape())) for t in params.values())
        print(
            f"ViT: {config}\n  tokens {config.seq_len} (padded {config.padded_seq_len}), "
            f"patch_dim {config.patch_dim}, params {n_params / 1e6:.2f}M"
        )

        optimizer = create_optimizer(params, args.lr, args.weight_decay)

        steps_per_epoch = len(train_set) // global_batch  # drop the last partial batch
        total_steps = args.max_steps or args.epochs * steps_per_epoch
        warmup_steps = int(args.warmup_epochs * steps_per_epoch)
        print(
            f"{total_steps} steps ({steps_per_epoch}/epoch), global batch {global_batch} "
            f"({args.num_devices} device(s) x {args.batch_size}), warmup {warmup_steps}"
        )

        job_id = os.environ.get("SLURM_JOB_ID")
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
            step, epoch, last_log_step = 0, 0, 0
            t0 = time.time()

            def log(row: dict) -> None:
                logger.log({"epoch": epoch, "images_seen": step * global_batch, **row}, step=step)

            while step < total_steps:
                for b in train_loader.epoch(epoch):
                    if step >= total_steps:
                        break
                    lr = lr_at(step, total_steps, warmup_steps, args.lr, args.min_lr_factor)
                    optimizer.set_lr(lr)
                    tt_x, tt_y = devices.to_device(b.inputs, b.labels)
                    logits, loss = train_step(model, optimizer, devices, params, tt_x, tt_y, args.clip_grad_norm)
                    step += 1

                    if step % args.log_every == 0 or step == 1:
                        loss_val = host_cross_entropy(host_logits(devices, logits, config), b.labels)
                        device_loss = float(devices.to_numpy(loss).mean())  # mean of per-device means
                        # after the reads above, which wait for the device; step 1 includes compilation
                        ips = (step - last_log_step) * global_batch / (time.time() - t0) if step > 1 else 0.0
                        t0, last_log_step = time.time(), step
                        print(
                            f"step {step:6d}  epoch {epoch}  lr {lr:.2e}  loss {loss_val:.4f} "
                            f"(device bf16 {device_loss:.4f})  {ips:7.1f} img/s",
                            flush=True,
                        )
                        row = {"train/loss": loss_val, "train/loss_device_bf16": device_loss, "train/lr": lr}
                        log(row | ({"train/img_per_s": ips} if step > 1 else {}))
                    ctx.reset_graph()

                epoch += 1
                if epoch % args.eval_every == 0 or step >= total_steps:
                    row = {}
                    for split, split_loader in eval_loaders.items():
                        batches = split_loader.in_order(args.eval_batches)
                        row[f"{split}/loss"], row[f"{split}/prec@1"] = evaluate(model, devices, batches, config)
                    print(
                        f"== epoch {epoch}  step {step}  "
                        + "  ".join(f"{split} loss {row[f'{split}/loss']:.4f} prec@1 {row[f'{split}/prec@1'] * 100:.2f}%"
                                    for split in eval_loaders),  # fmt: skip
                        flush=True,
                    )
                    log(row)
                    t0, last_log_step = time.time(), step
    finally:
        devices.close()


if __name__ == "__main__":
    main()
