"""The steps of the model: Section 2 of math_draft.md. One function per kind of step, with the ttml calls of the
old model. ttml also runs the backward pass of these calls: the second half of each equation in Section 2.2.
"""

import functools

import numpy as np
import ttml
import ttnn
from ttml.models.vit import autograd_ops

import chips
from plan import step
from theta import D, H, M, P, n


@step
def rho(X):  # the first step of the model (Section 2, first paragraph): in 32 bits, then rounded once to 16 bits
    x = ttnn.add(ttnn.multiply(X.get_value(NATIVE), scale()), shift())  # v / 127.5 - 1
    x = ttnn.pad(x, [(0, 0), (0, 0), (0, M - n), (0, 0)], 0.0)  # the 28 zero rows
    return ttml.autograd.Tensor(ttnn.typecast(x, ttnn.DataType.BFLOAT16), False)  # no gradient flows into the data


@step
def linear(X, p):  # (9)
    return ttml.ops.linear.linear(X, p.W, p.b)


@step
def layernorm(X, p):  # (10)
    return ttml.ops.layernorm.layernorm(X, p.gamma, p.beta)


@step
def attention(QKV):  # (11)
    Q, K, V = ttml.ops.multi_head_utils.heads_creation(QKV, H)
    O = ttml.ops.attention.scaled_dot_product_attention(Q, K, V, mask())
    return ttml.ops.multi_head_utils.heads_fusion(O)


@step
def gelu(X):  # (12)
    return ttml.ops.unary.gelu(X)


@step
def tanh(X):  # (13)
    return autograd_ops.tanh(X)


@step
def add(X, X2):  # (14)
    return ttml.ops.binary.add(X, X2)


@step
def pool(X):  # (15)
    return autograd_ops.mean_tokens(X, pool_weights())


NATIVE = ttml.autograd.PreferredPrecision.NATIVE  # the value as it is stored, not its 16-bit copy


@functools.cache
def scale():
    """For rho: 1 / 127.5 for every value."""
    return chips.constant(np.full((1, 1, 1, P), 1 / 127.5), ttnn.DataType.FLOAT32).get_value(NATIVE)


@functools.cache
def shift():
    """For rho: -1 for every value of the n rows."""
    return chips.constant(np.full((1, 1, n, P), -1.0), ttnn.DataType.FLOAT32).get_value(NATIVE)


@functools.cache
def mask():
    """For (11): 1 in the columns of the n real tokens, 0 in the columns of the padding rows."""
    m = np.zeros((1, 1, M, M))
    m[..., :n] = 1.0
    return chips.constant(m, ttnn.DataType.BFLOAT16)


@functools.cache
def pool_weights():
    """For (15): 1/n in the n real rows, 0 in the padding rows."""
    w = np.zeros((1, 1, M, D))
    w[0, 0, :n] = 1.0 / n
    return chips.constant(w, ttnn.DataType.BFLOAT16).get_value()
