"""The log of a run of train.py: what is printed, written to CSV files and sent to wandb. It only reads values;
it changes nothing of the training.
"""

import math
import os
import time
from pathlib import Path

import numpy as np
import ttml
import ttnn
from ttml.common.run_logger import RunLogger
from ttml.models.vit import attention_logit_absmax, row_absmax

import chips
import dataset
import plan
from dataset import B, E, G
from evaluate import cross_entropy, logits
from steps import mask
from theta import C, D, F, H, L, M, P, n
from update import EPOCHS, WARMUP, eta, inspect_gradient, last_grad_norm


class Log:
    """The log of the baseline (../train_vit.py), with its column names: one row every --log-every updates and one
    after every epoch, printed, written to the CSV file --metrics and sent to wandb --wandb-project.
    The loss is computed on the host in 32 bits from the logits of the last micro-batch. The rates leave out the
    first update (it compiles), the evaluation and the saving."""

    COLUMNS = ["epoch", "images_seen", "train/loss", "train/lr", "train/img_per_s", "train/data_wait",
               "train/grad_norm", "train/logit_absmax", "train/tanh_saturated",
               "minival/loss", "minival/prec@1", "val/loss", "val/prec@1"]  # fmt: skip
    TANH_SATURATED = 0.99
    KEEP = {"cls#0", "tanh#0"}  # the values that stay on the chips after a run, as in the baseline: logits, tanh

    # The model of the page under the setting names of the baseline, for wandb.
    MODEL = {"image_size": 224, "patch_size": 16, "in_channels": 3, "num_classes": C, "embedding_dim": D,
             "num_heads": H, "num_blocks": L, "dropout": 0.0, "pool": "gap", "posemb": "sincos2d", "head": "mlp",
             "attention": "fused", "encoder_init": "xavier", "key_bias": False,
             "pixel_mean": (0.5, 0.5, 0.5), "pixel_std": (0.5, 0.5, 0.5)}  # fmt: skip

    def __init__(self, args, theta):
        R, A = args.chips, G // (args.chips * B)
        n_params = sum(int(np.prod(p.shape())) for p in theta.params.values())
        total = args.updates or EPOCHS * E
        print(f"ViT-S/16: {self.MODEL}\n  tokens {n} (padded {M}), patch_dim {P}, MLP width {F}, "
              f"params {n_params / 1e6:.2f}M")  # fmt: skip
        print(f"{total} updates ({E}/epoch), global batch {G} ({A} accum x {R} chip(s) x {B}), warmup {WARMUP}",
              flush=True)  # fmt: skip
        job = os.environ.get("SLURM_JOB_ID")
        config = {k: [str(x) for x in v] if isinstance(v, list) else v for k, v in vars(args).items()}
        self.logger = RunLogger(
            csv_path=args.metrics, columns=self.COLUMNS, wandb_project=args.wandb_project,
            run_name=args.wandb_name or (f"vit-{job}" if job else None),
            config={**config, "global_batch_size": G, **{f"model/{k}": v for k, v in self.MODEL.items()}},
            tags=["vit", "imagenet"] + (["ddp", f"{args.chips}dev"] if args.chips > 1 else []),
            step_metric="images_seen",  # steps are not comparable across other batch sizes
        )  # fmt: skip
        self.logger.summary(n_params=n_params, total_steps=total)
        self.every, self.t, self.theta = args.log_every, None, theta
        plan.keep = set(self.KEEP)
        self.diag, self.diag_every = None, args.diag_every
        if args.diag_every > 0:
            self.diag = Diagnostics(args.metrics.with_name(f"diag-{args.metrics.name}") if args.metrics
                                    else Path("diag.csv"))  # fmt: skip

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        self.logger.close(exit_code=0 if error is None else 1)
        if self.diag is not None:
            self.diag.file.close()

    def before(self, t):
        """Before update t. On an update with diagnostics, they look at the gradient g_t before the clipping, and
        the block values of this update stay on the chips for them."""
        if self.diag is not None and t % self.diag_every == 0:
            inspect_gradient(self.diag.gradients)
            plan.keep = self.KEEP | self.diag.KEEP

    def update(self, t, epoch, y, lam):
        """After update t. y and lam belong to its last micro-batch."""
        if self.diag is not None and t % self.diag_every == 0:
            self.diag.finish(t, self.theta)
            plan.keep = set(self.KEEP)
            for name in self.diag.KEEP:  # the block values are freed again
                plan.values["objective"].pop(name, None)
        if self.t is not None and t % self.every:
            return
        row, last = {"train/lr": eta(t)}, plan.values["objective"]
        if "cls#0" in last:  # not there if a change has fused cls with the step after it
            y_hat = logits(last["cls#0"])
            row["train/loss"] = lam * cross_entropy(y_hat, y) + (1 - lam) * cross_entropy(y_hat, chips.partners(y))
            row["train/logit_absmax"] = float(np.abs(y_hat).max())
        if "tanh#0" in last:  # the share of the outputs of the tanh (13) that are saturated
            row["train/tanh_saturated"] = float((np.abs(chips.to_host(last["tanh#0"])) > self.TANH_SATURATED).mean())
        norm = last_grad_norm()
        if norm is not None:
            row["train/grad_norm"] = norm
        if self.t is not None:  # after the reads above, which wait for the chips
            seconds = time.time() - self.time
            row["train/img_per_s"] = (t - self.t) * G / seconds
            row["train/data_wait"] = (dataset.waited - self.waited) / seconds
        nan = float("nan")
        print(f"update {t:6d}  epoch {epoch}  eta {eta(t):.2e}  loss {row.get('train/loss', nan):.4f}  "
              f"{row.get('train/img_per_s', 0.0):7.1f} img/s  data wait {row.get('train/data_wait', 0.0):.0%}  "
              f"grad norm {row.get('train/grad_norm', nan):.3g}  |logit| max {row.get('train/logit_absmax', nan):.3g}  "
              f"tanh sat {row.get('train/tanh_saturated', nan):.1%}", flush=True)  # fmt: skip
        self.logger.log({"epoch": epoch, "images_seen": t * G, **row}, step=t)
        self.restart(t)

    def evaluation(self, t, epoch, results):
        """After an epoch. results: for each evaluation set its (accuracy, loss)."""
        row = {}
        for name, (acc, l) in results.items():
            row |= {f"{name}/loss": l, f"{name}/prec@1": acc}
        print(f"== epoch {epoch}  update {t}  "
              + "  ".join(f"{name} loss {l:.4f} prec@1 {acc * 100:.2f}%" for name, (acc, l) in results.items()),
              flush=True)  # fmt: skip
        self.logger.log({"epoch": epoch, "images_seen": t * G, **row}, step=t)

    def restart(self, t):
        """The rates of the next row count from here."""
        self.t, self.time, self.waited = t, time.time(), dataset.waited


class Diagnostics:
    """The diagnostics per layer of the baseline (--diag-every), added to a CSV file as rows step,name,value:
    grad_norm/<parameter> (the mean over the chips, before the clipping), weight_norm/<parameter> (the stored
    32-bit values), and for each block block<l>/resid_absmax (the largest |value| of Z_l), block<l>/attn_logit_absmax
    and .../attn_logit_absmax_h<h> (the largest |q k^T| / sqrt(D/H), per head). The block values are from the real
    rows of the last micro-batch, on all chips. A value is left out if a change has fused its step with another."""

    KEEP = {f"{step}#{l}" for step in ("qkv", "add2") for l in range(L)}  # the block values that finish() reads

    def __init__(self, path):
        self.file = path.open("a")
        if path.stat().st_size == 0:
            self.file.write("step,name,value\n")
        self.rows = {}

    def gradients(self, g):
        """Called by the step clip with g_t, before the clipping."""
        for name, p in g.items():
            if p.is_grad_initialized():
                self.rows[f"grad_norm/{name}"] = norm(p.get_grad())

    def finish(self, t, theta):
        """After update t: the other values, the rows into the file, and one line on the screen."""
        for name, p in theta.params.items():
            self.rows[f"weight_norm/{name}"] = norm(p.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        last = plan.values["objective"]
        for l in range(L):
            if f"add2#{l}" in last:  # Z_l of (6)
                Z = host(row_absmax(last[f"add2#{l}"].get_value()))
                self.rows[f"block{l}/resid_absmax"] = float(Z[..., :n, :].max())
            if f"qkv#{l}" in last:  # the inputs of the softmax in (11), computed again from [Q K V]
                QKV = ttml.autograd.Tensor(last[f"qkv#{l}"].get_value(), False)  # no gradient: nothing is recorded
                Q, K, _ = ttml.ops.multi_head_utils.heads_creation(QKV, H)
                per_head = host(attention_logit_absmax(Q, K, mask()))[..., :n, :].max(axis=(0, 2, 3))  # (H,)
                self.rows[f"block{l}/attn_logit_absmax"] = float(per_head.max())
                for head, v in enumerate(per_head):
                    self.rows[f"block{l}/attn_logit_absmax_h{head}"] = float(v)
        self.file.writelines(f"{t},{k},{v:.6g}\n" for k, v in self.rows.items())
        self.file.flush()
        top = sorted((v, k[10:]) for k, v in self.rows.items() if k.startswith("grad_norm/"))[-3:][::-1]
        attn, resid = ([self.rows[f"block{l}/{s}"] for l in range(L) if f"block{l}/{s}" in self.rows]
                       for s in ("attn_logit_absmax", "resid_absmax"))  # fmt: skip
        print(f"diag {t:6d}  top grad norms " + ", ".join(f"{k} {v:.3g}" for v, k in top)
              + f"  attn logit max/block {' '.join(f'{v:.0f}' for v in attn)}"
              + f"  resid max/block {' '.join(f'{v:.0f}' for v in resid)}", flush=True)  # fmt: skip
        self.rows = {}


def host(t):
    """A ttnn tensor from the chips as an array in 32 bits."""
    return chips.to_host(ttml.autograd.Tensor(t, False)).astype(np.float32)


def norm(t):
    """The 2-norm of a ttnn tensor that is the same on every chip (that of the first chip)."""
    sq = ttnn.sum(ttnn.sum(ttnn.multiply(t, t), dim=-1, keepdim=True), dim=-2, keepdim=True)
    return math.sqrt(float(host(sq).reshape(chips.R, -1)[0].sum()))
