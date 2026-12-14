"""Training of ViT-S/16 on ImageNet as math_draft.md describes it. This file is the loop; each line of it names
the section or the equation that it runs.

    python train.py                                       1 chip, 8 micro-steps per update
    python train.py --chips 8 --checkpoint RUN/theta.bin  8 chips, saved after every epoch and continued from there
    python train.py --updates 20 --changes changes/001_fc1_gelu.py
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ttml.checkpointing import load_checkpoint, save_checkpoint
from ttml.common.utils import set_seed

import chips
import dataset
import plan
from dataset import B, E, G, batches, evaluation_sets, loss, mixup, rho, training_set
from evaluate import cross_entropy, evaluate, logits
from model import h
from plan import planned
from theta import start, to_chips
from update import EPOCHS, eta, start_moments, update


@planned
def objective(u, y, lam, theta):  # the mean loss of one micro-batch
    x = mixup("mixup", rho("rho", u), lam)  # (1), (2)
    return loss("loss", h(x, theta), y, lam)  # (3)


def backward(l, factor):
    """(8) to (15): from the loss back through every step. ttml does this for the baseline steps, and a change file
    brings its own backward. The gradients add up in theta, each micro-batch with the factor 1/A: (16)."""
    (l * factor).backward(False)
    chips.ctx.reset_graph()


def main():
    args = options()
    R, A = args.chips, G // (args.chips * B)
    set_seed(args.seed)

    S = training_set(R, args.workers, args.seed)  # Section 1
    S_eval = evaluation_sets(R, args.workers)  # Section 4
    chips.open_chips(R)
    try:
        theta = to_chips(start(np.random.default_rng(args.seed)))  # Section 3, "Start"
        theta.moments = start_moments(theta)
        plan.use_changes(args.changes, theta)
        first_epoch = load(args.checkpoint, theta)
        report = Report()

        for epoch in range(first_epoch, EPOCHS):  # (4)
            for k, (lam, micro_batches) in enumerate(batches(S, epoch, A, args.seed), start=1):
                t = epoch * E + k  # the number of this update
                for u, y in micro_batches:
                    backward(objective(u, y, lam, theta), 1 / A)  # (16)
                report(t, epoch, y, lam)
                update(theta, eta(t))  # (17), (18), (19)
                if t == args.updates:
                    return
            for name, S_name in S_eval.items():  # Section 4
                acc, l = evaluate(S_name, theta)
                print(f"== epoch {epoch + 1}  {name}: accuracy {acc:.2%}  loss {l:.4f}", flush=True)
            save(args.checkpoint, theta, epoch + 1)
    finally:
        chips.close_chips()


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chips", type=int, default=1, choices=[1, 2, 4, 8], help="R")
    p.add_argument("--changes", type=Path, nargs="*", default=[], help="change files; none by default")
    p.add_argument("--updates", type=int, default=0, help="stop after this many updates (for tests)")
    p.add_argument("--checkpoint", type=Path, default=None, help="saved after every epoch; continued from if present")
    p.add_argument("--workers", type=int, default=7, help="loader processes")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class Report:
    """One line every 50 updates: the loss of the last micro-batch (from its logits, in 32 bits on the host),
    images per second, and the share of the time the loop waited for images. Call it before update: it reads the
    values of the last objective."""

    def __init__(self):
        self.t = None

    def __call__(self, t, epoch, y, lam):
        if self.t is not None and t % 50:
            return
        line = f"update {t:6d}  epoch {epoch}  eta {eta(t):.2e}"
        if "cls#0" in plan.values:  # not there if a change has fused cls with the step after it
            y_hat = logits(plan.values["cls#0"])
            l = lam * cross_entropy(y_hat, y) + (1 - lam) * cross_entropy(y_hat, chips.partners(y))
            line += f"  loss {l:.4f}"
        now = time.time()
        if self.t is not None:  # not for the first update: it includes the compilation
            seconds = now - self.time
            line += f"  {(t - self.t) * G / seconds:7.1f} img/s  waited for images {(dataset.waited - self.waited) / seconds:.0%}"
        print(line, flush=True)
        self.t, self.time, self.waited = t, now, dataset.waited


def load(path, theta):
    """Continues from a checkpoint if there is one. Returns the epoch to start with."""
    if path is None or not path.exists():
        return 0
    epoch = load_checkpoint(str(path), model_params=theta.params, optimizer=theta.moments)["epoch"]
    print(f"continued from {path}: epoch {epoch}", flush=True)
    return epoch


def save(path, theta, epoch):
    if path is not None:
        save_checkpoint(str(path), header={"epoch": epoch}, model_params=theta.params, optimizer=theta.moments)


if __name__ == "__main__":
    main()
