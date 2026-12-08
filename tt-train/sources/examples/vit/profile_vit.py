from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import ttnn
import ttml
from ttml.common.profiler_utils import profiler_marker, profiler_marker_end, profiler_marker_start
from ttml.models import vit as vit_mod
from ttml.models.nanogpt import gpt_mlp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_vit  # noqa: E402

DATASET_SHAPES = {"imagenet": (224, 1000), "cifar10": (32, 10)}
ZONES = {"on": False}


def zone_start(x, name):
    return profiler_marker_start(x, name) if ZONES["on"] else x


def zone_end(x, name):
    return profiler_marker_end(x, name) if ZONES["on"] else x


def block_forward(self, x, mask):
    h = zone_start(x, "[Block] ln1")
    h = zone_end(self.ln1(h), "[Block] ln1")
    h = zone_start(h, "[Block] attn")
    h = zone_end(self.attention(h, mask), "[Block] attn")
    x = ttml.ops.binary.add(h, x)
    h = zone_start(x, "[Block] ln2")
    h = zone_end(self.ln2(h), "[Block] ln2")
    h = zone_start(h, "[Block] mlp")
    h = zone_end(self.mlp(h), "[Block] mlp")
    return ttml.ops.binary.add(h, x)


def attention_forward(self, x, mask=None):
    x = zone_start(x, "[Attn] qkv_linear")
    qkv = zone_end(self.qkv_linear(x), "[Attn] qkv_linear")
    qkv = zone_start(qkv, "[Attn] heads+sdpa+fusion")
    q, k, v = ttml.ops.multi_head_utils.heads_creation(qkv, self.num_heads)
    if self.impl == "composite":
        attn = ttml.ops.attention.scaled_dot_product_attention_composite(q, k, v, mask)
    else:
        attn = ttml.ops.attention.scaled_dot_product_attention(q, k, v, mask)
    attn = zone_end(ttml.ops.multi_head_utils.heads_fusion(attn), "[Attn] heads+sdpa+fusion")
    attn = zone_start(attn, "[Attn] out_linear")
    return zone_end(self.out_linear(attn), "[Attn] out_linear")


def mlp_forward(self, x):
    x = zone_start(x, "[MLP] fc1")
    x = zone_end(self.fc1(x), "[MLP] fc1")
    x = zone_start(x, "[MLP] gelu")
    x = zone_end(ttml.ops.unary.gelu(x), "[MLP] gelu")
    x = zone_start(x, "[MLP] fc2")
    return zone_end(self.fc2(x), "[MLP] fc2")


def git_describe() -> str:
    repo = Path(__file__).resolve().parents[4]
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "tt-train"]).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=train_vit.MODELS, default="vit-s/16")
    p.add_argument("--dataset", choices=DATASET_SHAPES, default="imagenet", help="only sets image size and classes")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--master-dtype", choices=train_vit.MASTER_DTYPES, default="float32")
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--steps", type=int, default=None, help="timed or profiled steps (default: 10 timing, 4 profile)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--timing-json", type=Path, help="timing mode: write wall-clock ms/step here")
    mode.add_argument("--meta-json", type=Path, help="profile mode (under tracy): write run metadata here")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    profile = args.meta_json is not None
    steps = args.steps or (4 if profile else 10)
    image_size, num_classes = DATASET_SHAPES[args.dataset]
    config = vit_mod.ViTConfig(image_size=image_size, num_classes=num_classes, **train_vit.MODELS[args.model])
    if profile:
        vit_mod.EncoderBlock.forward = block_forward
        vit_mod.ViTAttention.forward = attention_forward
        gpt_mlp.GPTMLP.forward = mlp_forward

    rng = np.random.default_rng(0)
    images = rng.standard_normal((args.batch_size, 3, image_size, image_size), dtype=np.float32)
    patches = vit_mod.patchify(images, config)
    labels = rng.integers(0, num_classes, args.batch_size)

    devices = train_vit.Devices(1)
    ctx = devices.ctx
    try:
        model = vit_mod.ViT(config)
        params = model.parameters()
        ttml.core.store_trainable_parameters_as(params, train_vit.MASTER_DTYPES[args.master_dtype])
        optimizer = ttml.optimizers.create_optimizer(
            {  # as train_vit.py: AdamW, no weight decay on biases, LayerNorm and position embeddings
                "type": "AdamW",
                "lr": 1e-3,
                "beta1": 0.9,
                "beta2": 0.999,
                "epsilon": 1e-8,
                "weight_decay": 0.1,
                "param_groups": [{"modules": ["bias", "gamma", "beta", "pos_emb"], "weight_decay": 0.0}],
            },
            params,
        )
        device = ctx.get_device()

        def marker(name: str) -> None:
            if profile:
                profiler_marker(None, name)

        def step(k: int) -> None:
            optimizer.zero_grad()
            tt_x, tt_y = devices.to_device(patches, labels)
            marker("dataloader_step_done")
            loss = ttml.ops.loss.cross_entropy_loss(model(tt_x), tt_y, ttml.ops.ReduceType.MEAN)
            marker("forward_pass_done")
            loss.backward(False)
            marker("backward_pass_done")
            ttml.core.clip_grad_norm(params, 1.0, 2.0, False)
            marker("gradient_sync_done")
            optimizer.step()
            model.zero_key_biases()
            marker("optimizer_step_done")
            ctx.reset_graph()
            if profile:
                profiler_marker(None, f"iteration_{k}", dump_results=True)  # flush the device profiler buffers

        for k in range(args.warmup_steps):  # compiles forward, backward and optimizer kernels
            step(-args.warmup_steps + k)
        ttnn.synchronize_device(device)

        if profile:
            ZONES["on"] = True
            profiler_marker(None, "compilation_finished")
            for k in range(steps):
                step(k)
            ttnn.synchronize_device(device)
        else:
            t0 = time.perf_counter()
            for k in range(steps):
                step(k)
            ttnn.synchronize_device(device)
            ms = (time.perf_counter() - t0) / steps * 1e3
            print(f"[timing] batch {args.batch_size}: {ms:.1f} ms/step, {args.batch_size / ms * 1e3:.1f} img/s")

        out = args.meta_json or args.timing_json
        out.parent.mkdir(parents=True, exist_ok=True)
        info = {
            "model": args.model,
            "dataset_shape": args.dataset,
            "image_size": image_size,
            "num_classes": num_classes,
            "batch_size": args.batch_size,
            "master_dtype": args.master_dtype,
            "padded_seq_len": config.padded_seq_len,
            "seq_len": config.seq_len,
            "steps": steps,
            "git": git_describe(),
            "date": datetime.date.today().isoformat(),
            "vit_config": {k: v for k, v in vars(config).items()},
        }
        if not profile:
            info["ms_per_step"] = ms
        out.write_text(json.dumps(info, indent=2) + "\n")
    finally:
        devices.close()


if __name__ == "__main__":
    main()
