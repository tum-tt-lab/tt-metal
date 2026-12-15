"""The data: Section 1 of math_draft.md, and the evaluation sets of Section 4.

The first half of the file is the part on CPUs. It is fixed, not a step of the plan: the photos, the transform tau and
the map patch of (1) come from the loader of the old code (../data.py, ../imagenet.py), made on this node or on CPU
nodes (../remote_loader.py). The batches and lambda are made here.
The second half is the steps that run on the chips: upload, mixup (2) and loss (3).
"""

import sys
import time
from pathlib import Path

import numpy as np
import ttml
import ttnn

import chips
from plan import step

sys.path.append(str(Path(__file__).resolve().parents[1]))  # examples/vit: the old loader
import data  # noqa: E402
import remote_loader  # noqa: E402

G = 1024  # images per update
B = 128  # images per chip in one micro-step
E = 1238  # batches per epoch, floor(N / G)

waited = 0.0  # seconds the training loop has waited for images so far


# --------------------------------------------------------------------------------------------- on CPUs
def loaders(R, workers, seed, servers, folder):
    """S of Section 1 ("train") and the sets of Section 4 ("minival", "val"), in micro-batches of R x B images,
    as the inputs x of (1) with their classes y.
    servers = 0: `workers` processes on this node make them. servers > 0: that many loader servers on CPU nodes make
    them and send them here; they meet this process through files in `folder`. Both ways give the same batches.
    Call this before the chips are opened: the loader starts worker processes, and that fails once the chips are open.
    """
    spec = {
        "dataset": "imagenet", "data_dir": None, "batch_size": R * B, "seed": seed, "read_threads": 16,
        "layout": {"patch_size": 16, "first_patch_row": 0},  # patch of (1): 14 x 14 patches as rows
        "loader_float": False, "bf16": False,  # the values stay uint8; the chips do the rest
        "splits": {"train": {"augment": True, "mixup": 0.0},  # tau, new in every epoch; lambda is drawn in batches()
                   "minival": {"augment": False, "mixup": 0.0}, "val": {"augment": False, "mixup": 0.0}},  # tau_0
    }  # fmt: skip
    if servers > 0:
        return remote_loader.connect(folder, servers, spec)
    return data.make_loaders(spec, workers, workers)


def sizes():
    """The number of images in S ("train") and in the evaluation sets."""
    return {name: len(data.DATASETS["imagenet"](name)) for name in ("train", "minival", "val")}


def batches(S, epoch, A, seed):
    """The batches S_1, ..., S_E of an epoch. Each one is (lam, micro_batches): one lambda of (2) and A micro-batches
    (x, y) of R x B images each. The images that do not fill a batch are skipped."""
    global waited
    stream = S.epoch(epoch)
    for k in range(1, E + 1):
        lam_0 = np.random.default_rng([seed, epoch, k, 1]).beta(0.2, 0.2)  # the 1: not the stream of the transforms
        lam = float(max(lam_0, 1 - lam_0))  # (2)
        start = time.time()
        micro_batches = [(b.inputs, b.labels) for b in (next(stream) for _ in range(A))]
        waited += time.time() - start
        yield lam, micro_batches


# --------------------------------------------------------------------------------------------- on the chips
@step
def upload(x):  # Section 1, "Upload": the inputs x of (1) onto the chips, uint8 on the way and 32 bits there
    return ttml.autograd.Tensor(chips.upload(x), False)  # no gradient flows into the data


@step
def mixup(X, lam):  # (2), in 32 bits. The partner is the previous image on the same chip, the first takes the last
    if lam == 1.0:
        return X
    x = X.get_value(NATIVE)
    shape = list(x.shape)
    b = shape[0]
    partner = ttnn.concat([ttnn.slice(x, [b - 1, 0, 0, 0], shape), ttnn.slice(x, [0, 0, 0, 0], [b - 1, *shape[1:]])],
                          dim=0)  # fmt: skip
    return ttml.autograd.Tensor(ttnn.add(ttnn.multiply(x, lam), ttnn.multiply(partner, 1.0 - lam)), False)


@step
def loss(y_hat, y, lam):  # (3), as the mean over the micro-batch; the backward pass starts with (8)
    mean = ttml.ops.ReduceType.MEAN
    own = ttml.ops.loss.cross_entropy_loss(y_hat, chips.classes(y), mean)
    if lam == 1.0:
        return own
    partner = ttml.ops.loss.cross_entropy_loss(y_hat, chips.classes(chips.partners(y)), mean)
    return own * lam + partner * (1.0 - lam)


NATIVE = ttml.autograd.PreferredPrecision.NATIVE  # the value as it is stored, not its 16-bit copy
