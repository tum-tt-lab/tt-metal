"""The data: Section 1 of math_draft.md, and the evaluation sets of Section 4.

The first half of the file runs on the host: the photos, the transform tau, the batches and lambda. It uses the
loader of the old code (../data.py, ../imagenet.py). Create the sets before the chips are opened: the loader starts
worker processes, and that fails once the chips are open.
The second half is the steps that run on the chips: rho (1), mixup (2) and loss (3).
"""

import functools
import sys
import time
from pathlib import Path

import numpy as np
import ttml
import ttnn
from torchvision.transforms import InterpolationMode, RandomResizedCrop

import chips
from plan import step
from theta import M, P, n

sys.path.append(str(Path(__file__).resolve().parents[1]))  # examples/vit: the old loader
import data  # noqa: E402
import imagenet  # noqa: E402

G = 1024  # images per update
B = 128  # images per chip in one micro-step
E = 1238  # batches per epoch, floor(N / G)

waited = 0.0  # seconds the training loop has waited for images so far


# --------------------------------------------------------------------------------------------- on the host
def training_set(R, workers, seed):
    """S of Section 1, in micro-batches of R x B images: the photos with a new random transform tau in every epoch."""
    photos = imagenet.ImageNet("train")
    photos.train_transform.transforms[0] = RandomResizedCrop(  # tau: the crop with the aspect ratio of the page
        224, scale=(0.05, 1.0), ratio=(0.75, 1.33), interpolation=InterpolationMode.BILINEAR
    )
    return data.Loader(photos, R * B, patches, workers=workers, seed=seed, augment=True)


def evaluation_sets(R, workers):
    """minival and val of Section 4, with the fixed transform tau_0."""
    return {name: data.Loader(imagenet.ImageNet(name), R * B, patches, workers=workers) for name in ("minival", "val")}


def patches(images):
    """The first half of rho (1): 14 x 14 patches of 16 x 16 pixels, each as one row of 768 values
    (channel by channel, each channel row by row). The values stay uint8; the chips do the rest."""
    b = len(images)
    return images.reshape(b, 3, 14, 16, 14, 16).transpose(0, 2, 4, 1, 3, 5).reshape(b, 1, n, P)


def batches(S, epoch, A, seed):
    """The batches S_1, ..., S_E of an epoch. Each one is (lam, micro_batches): one lambda of (2) and A micro-batches
    (u, y) of R x B images each. The images that do not fill a batch are skipped."""
    global waited
    stream = S.epoch(epoch)
    for k in range(1, E + 1):
        lam_0 = np.random.default_rng([seed, epoch, k]).beta(0.2, 0.2)
        lam = max(lam_0, 1 - lam_0)  # (2)
        start = time.time()
        micro_batches = [(b.inputs, b.labels) for b in (next(stream) for _ in range(A))]
        waited += time.time() - start
        yield lam, micro_batches


# --------------------------------------------------------------------------------------------- on the chips
@step
def rho(u):  # (1), the second half
    x = chips.upload(u)
    x = ttnn.add(ttnn.multiply(x, scale()), shift())  # v / 127.5 - 1
    x = ttnn.pad(x, [(0, 0), (0, 0), (0, M - n), (0, 0)], 0.0)  # the 28 zero rows
    return ttml.autograd.Tensor(ttnn.typecast(x, ttnn.DataType.BFLOAT16), False)  # no gradient flows into the data


@step
def mixup(X, lam):  # (2): the partner is the previous image on the same chip, the first takes the last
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
    own = ttml.ops.loss.cross_entropy_loss(y_hat, chips.labels(y), mean)
    if lam == 1.0:
        return own
    partner = ttml.ops.loss.cross_entropy_loss(y_hat, chips.labels(chips.partners(y)), mean)
    return own * lam + partner * (1.0 - lam)


NATIVE = ttml.autograd.PreferredPrecision.NATIVE  # the value as it is stored, not its 16-bit copy


@functools.cache
def scale():
    return chips.constant(np.full((1, 1, 1, P), 1 / 127.5), ttnn.DataType.FLOAT32).get_value(NATIVE)


@functools.cache
def shift():
    return chips.constant(np.full((1, 1, n, P), -1.0), ttnn.DataType.FLOAT32).get_value(NATIVE)
