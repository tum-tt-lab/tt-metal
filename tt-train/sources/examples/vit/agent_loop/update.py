"""The update: Section 3 of math_draft.md. One batch takes theta_{t-1} to theta_t.

The gradient is already in theta when update is called: every backward pass of a micro-batch adds to it.
"""

import functools
import math

import numpy as np
import ttml
import ttnn

import chips
from dataset import E
from plan import planned, step
from theta import D

EPOCHS = 90


@planned
def update(theta, eta_t):
    g = clip("clip", mean("mean", theta))  # (16), (17)
    return adamw("adamw", theta, g, eta_t)  # (18)


def eta(t):  # (19)
    if t <= 10**4:
        return 1e-3 * (t - 1) / 10**4
    return 1e-3 * 0.5 * (1 + math.cos(math.pi * (t - 1 - 10**4) / (EPOCHS * E - 10**4)))


@step
def mean(theta):  # (16): over the R chips here; over the A micro-steps by the factor 1/A in the backward pass
    chips.mean_over_chips(theta.params)
    return theta.params


@step
def clip(g):  # (17)
    ttml.core.clip_grad_norm(g, 1.0, 2.0, False)
    return g


@step
def adamw(theta, g, eta_t):  # (18)
    theta.moments.set_lr(eta_t)
    theta.moments.step()
    for p in theta.blocks:  # the key part of b_qkv stays 0 (Section 2.1)
        p.qkv.b.assign(ttml.autograd.Tensor(ttnn.multiply(p.qkv.b.get_value(NATIVE), no_key()), False))
    theta.moments.zero_grad()  # the next batch starts from the gradient 0
    return theta


def start_moments(theta):
    """kappa_0 = nu_0 = 0 of (18): ttml's AdamW, which holds the two moments of every parameter.
    The weight decay delta is 0.1 for the weights W and 0 for b, gamma and beta."""
    return ttml.optimizers.create_optimizer(
        {"type": "AdamW", "lr": 0.0, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.1,
         "param_groups": [{"modules": ["bias", "gamma", "beta"], "weight_decay": 0.0}]}, theta.params)  # fmt: skip


NATIVE = ttml.autograd.PreferredPrecision.NATIVE  # the value as it is stored, not its 16-bit copy


@functools.cache
def no_key():
    """1 everywhere, 0 in the key part of b_qkv (its second third)."""
    m = np.ones((1, 1, 1, 3 * D))
    m[..., D : 2 * D] = 0.0
    return chips.constant(m, ttnn.DataType.FLOAT32).get_value(NATIVE)
