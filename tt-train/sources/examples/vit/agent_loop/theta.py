"""The parameters theta of math_draft.md: which arrays there are (Section 2.1), their first values (Section 3,
"Start"), and how they are put on the chips.

On the page a weight W has the shape rows x columns of Y = X W + b. ttml keeps it transposed, as (1, 1, columns, rows).
"""

from types import SimpleNamespace

import numpy as np
import ttml
import ttnn

import chips

P, D, F, H, L, C = 768, 384, 1536, 6, 12, 1000  # Section 2: patch values, width, MLP width, heads, blocks, classes
n, M = 196, 224  # Section 1: real tokens, and rows with the padding


class Bundle:
    """The parameters of one step: W and b of a linear layer, or gamma and beta of a LayerNorm."""

    def __init__(self, name, **arrays):
        self.name, self.fields = name, list(arrays)
        self.__dict__.update(arrays)

    def items(self):
        return [(field, getattr(self, field)) for field in self.fields]


def shapes():
    """Every array of theta with its shape on the page (Section 2.1), such as "blocks.3.fc1.W": (D, F)."""
    out = {"embed.W": (P, D), "embed.b": (D,)}
    for l in range(L):
        b = f"blocks.{l}"
        out.update({f"{b}.ln1.gamma": (D,), f"{b}.ln1.beta": (D,), f"{b}.qkv.W": (D, 3 * D), f"{b}.qkv.b": (3 * D,),
                    f"{b}.out.W": (D, D), f"{b}.out.b": (D,), f"{b}.ln2.gamma": (D,), f"{b}.ln2.beta": (D,),
                    f"{b}.fc1.W": (D, F), f"{b}.fc1.b": (F,), f"{b}.fc2.W": (F, D), f"{b}.fc2.b": (D,)})  # fmt: skip
    out.update({"ln.gamma": (D,), "ln.beta": (D,), "pre.W": (D, D), "pre.b": (D,), "cls.W": (D, C), "cls.b": (C,)})
    return out


# ------------------------------------------------------------------------------------------- Section 3, "Start"
def truncated_normal(rng, shape, variance):
    """A standard normal restricted to [-2, 2], then scaled to the variance."""
    z = rng.standard_normal(shape)
    while (outside := np.abs(z) > 2).any():
        z[outside] = rng.standard_normal(outside.sum())
    return z * np.sqrt(variance) / 0.87962566103423978  # the standard deviation of the restricted normal


def xavier(rng, rows, columns):
    xi = np.sqrt(6 / (rows + columns))
    return rng.uniform(-xi, xi, (rows, columns))


def start(rng):
    """theta_0 as {name: array}, in the layout of the page."""
    a = {name: np.zeros(shape) for name, shape in shapes().items()}  # W_cls = 0, all biases 0, all beta 0
    a["embed.W"] = truncated_normal(rng, (P, D), 1 / P)
    a["pre.W"] = truncated_normal(rng, (D, D), 1 / D)
    for l in range(L):
        b = f"blocks.{l}"
        a[f"{b}.qkv.W"] = np.concatenate([xavier(rng, D, D) for _ in range(3)], axis=1)  # each D x D part
        a[f"{b}.out.W"] = xavier(rng, D, D)
        a[f"{b}.fc1.W"] = xavier(rng, D, F)
        a[f"{b}.fc2.W"] = xavier(rng, F, D)
        a[f"{b}.fc1.b"] = 1e-6 * rng.standard_normal(F)
        a[f"{b}.fc2.b"] = 1e-6 * rng.standard_normal(D)
    for name in a:
        if name.endswith(".gamma"):
            a[name][:] = 1.0
    return a


def position_table():
    """T of (5): for the patch in grid row a1 and column a2, sin(a2 w), cos(a2 w), sin(a1 w), cos(a1 w) with
    w_q = 10000^(-q / (D/4 - 1)). The padding rows are 0."""
    a1, a2 = np.divmod(np.arange(n), 14)
    w = 10000.0 ** -(np.arange(D // 4) / (D // 4 - 1))
    T = np.zeros((M, D))
    T[:n] = np.concatenate([np.sin(np.outer(a2, w)), np.cos(np.outer(a2, w)),
                            np.sin(np.outer(a1, w)), np.cos(np.outer(a1, w))], axis=1)  # fmt: skip
    return T


# ------------------------------------------------------------------------------------------- theta on the chips
CHIP_FIELD = {"W": "weight", "b": "bias", "gamma": "gamma", "beta": "beta"}  # the last part of a name in ttml


def to_chips(arrays):
    """theta on the chips from {name: array}: theta.embed, theta.blocks[l].fc1, ... are Bundles of ttml tensors,
    theta.T is the position table, and theta.params is the same tensors as one map for ttml (clipping, AdamW,
    checkpoints)."""
    tensors, params = {}, ttml.NamedParameters()
    for name, array in arrays.items():
        *path, field = name.split(".")
        array = array.T if field == "W" else array.reshape(1, -1)
        t = chips.constant(array.reshape(1, 1, *array.shape), ttnn.DataType.FLOAT32)
        t.set_requires_grad(True)
        tensors[name] = params["/".join(path + [CHIP_FIELD[field]])] = t
    ttml.core.store_trainable_parameters_as(params, ttnn.DataType.FLOAT32)  # the stored values stay in 32 bits

    def bundle(name, *fields):
        return Bundle(name, **{f: tensors[f"{name}.{f}"] for f in fields})

    blocks = [SimpleNamespace(ln1=bundle(f"blocks.{l}.ln1", "gamma", "beta"), qkv=bundle(f"blocks.{l}.qkv", "W", "b"),
                              out=bundle(f"blocks.{l}.out", "W", "b"), ln2=bundle(f"blocks.{l}.ln2", "gamma", "beta"),
                              fc1=bundle(f"blocks.{l}.fc1", "W", "b"), fc2=bundle(f"blocks.{l}.fc2", "W", "b"))
              for l in range(L)]  # fmt: skip
    T = chips.constant(position_table().reshape(1, 1, M, D), ttnn.DataType.BFLOAT16).get_value()
    return SimpleNamespace(embed=bundle("embed", "W", "b"), T=T, blocks=blocks, ln=bundle("ln", "gamma", "beta"),
                           pre=bundle("pre", "W", "b"), cls=bundle("cls", "W", "b"), params=params)  # fmt: skip
