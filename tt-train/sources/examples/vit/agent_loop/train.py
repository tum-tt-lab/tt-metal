"""Training of ViT-S/16 on ImageNet as math_draft.md describes it. This file is the loop; each line of it names
the section or the equation that it runs.

    python train.py                                       1 chip, 8 micro-steps per update, the current baseline
    python train.py --chips 8 --checkpoint RUN/theta.bin  8 chips, saved after every epoch and continued from there
    python train.py --updates 20 --changes changes/001_fc1_gelu.py     a trial: this change on top of the baseline

The current baseline is the steps of the page with the accepted change files (changes/accepted.txt).
"""

import argparse
import os
from pathlib import Path

from ttml.checkpointing import load_checkpoint, save_checkpoint
from ttml.common.utils import set_seed

import chips
import plan
from dataset import B, E, G, batches, loaders, loss, mixup, upload
from evaluate import evaluate
from log import Log
from model import h
from plan import planned
from theta import start, to_chips
from update import EPOCHS, eta, init_optimizer, update


@planned
def objective(x, y, lam, theta):  # the mean loss of one micro-batch
    x_mixed = mixup("mixup", upload("upload", x), lam)  # (2)
    return loss("loss", h(x_mixed, theta), y, lam)  # (3)


def backward(l, factor):
    """(8) to (15): from the loss back through every step. ttml does this for the baseline steps, and a change file
    brings its own backward. The gradients add up in theta, each micro-batch with the factor 1/A: (16)."""
    (l * factor).backward(False)
    chips.ctx.reset_graph()


def main():
    args = options()
    R, A = args.chips, G // (args.chips * B)
    set_seed(args.seed)

    sets = loaders(R, args.workers, args.seed, args.loader_servers, args.loader_dir)  # on CPUs, fixed
    S, S_eval = sets.pop("train"), sets  # S of (1): the inputs x with their classes y. Section 4: minival, val
    # TODO: Make the job script that also starts the cpu node
    chips.open_chips(R)
    try:
        theta = to_chips(start(args.seed))  # Section 3, "Start"
        optimizer = init_optimizer(theta)  # kappa_0 = nu_0 = 0 of (18)
        plan.use_changes(args.changes, theta)
        first_epoch = load(args.checkpoint, theta, optimizer)

        with Log(args, theta) as log:
            for epoch in range(first_epoch, EPOCHS):  # (4)
                for k, (lam, micro_batches) in enumerate(batches(S, epoch, A, args.seed), start=1):
                    t = epoch * E + k  # the number of this update
                    log.before(t)  # only for the diagnostics
                    for x, y in micro_batches:
                        backward(objective(x, y, lam, theta), 1 / A)  # (16)
                    update(theta, optimizer, eta(t))  # (17), (18), (19)
                    log.update(t, epoch, y, lam)
                    if t == args.updates:
                        return
                if (epoch + 1) % args.eval_every == 0 or epoch + 1 == EPOCHS:
                    results = {name: evaluate(S_name, theta, args.eval_batches) for name, S_name in S_eval.items()}
                    log.evaluation(t, epoch + 1, results)  # Section 4
                save(args.checkpoint, theta, optimizer, epoch + 1)
                log.restart(t)  # the rates leave out the evaluation and the saving
    finally:
        chips.close_chips()


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chips", type=int, default=1, choices=[1, 2, 4, 8], help="R")
    p.add_argument("--changes", type=Path, nargs="*", default=[], help="the change files of a trial")
    p.add_argument("--updates", type=int, default=0, help="stop after this many updates (for tests)")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="saved after every epoch (and kept as <stem>-epochNNN<suffix>); continued from if present",
    )
    p.add_argument("--workers", type=int, default=7, help="loader processes on this node")
    p.add_argument("--loader-servers", type=int, default=0, help="> 0: this many loader servers on CPU nodes load")
    p.add_argument("--loader-dir", type=Path, default=None, help="the folder where the loader servers are found")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=1, help="evaluate every this many epochs")
    p.add_argument("--eval-batches", type=int, default=0, help="> 0: only this many batches of each evaluation set")
    p.add_argument("--log-every", type=int, default=20, help="one line of the log every this many updates")
    p.add_argument("--diag-every", type=int, default=0,
                   help="> 0: every this many updates, the diagnostics per layer (see log.py) are added to "
                   "diag-<name of --metrics>")  # fmt: skip
    p.add_argument("--metrics", type=Path, default=None, help="CSV file for the log")
    p.add_argument("--wandb-project", default=None, help="log to this wandb project (off if not given)")
    p.add_argument("--wandb-name", default=None, help="wandb run name (default: vit-<slurm job id>)")
    return p.parse_args()


def load(path, theta, optimizer):
    """Continues from a checkpoint if there is one. Returns the epoch to start with."""
    if path is None or not path.exists():
        return 0
    epoch = load_checkpoint(str(path), model_params=theta.params, optimizer=optimizer)["epoch"]
    print(f"continued from {path}: epoch {epoch}, update {epoch * E}", flush=True)
    return epoch


def save(path, theta, optimizer, epoch):
    if path is None:
        return
    save_checkpoint(str(path), header={"epoch": epoch}, model_params=theta.params, optimizer=optimizer)
    # Every epoch is kept: a hard link survives the next save, which replaces the file by a rename.
    kept = path.with_name(f"{path.stem}-epoch{epoch:03d}{path.suffix}")
    kept.unlink(missing_ok=True)  # this epoch was run again after a continue
    os.link(path, kept)


if __name__ == "__main__":
    main()
