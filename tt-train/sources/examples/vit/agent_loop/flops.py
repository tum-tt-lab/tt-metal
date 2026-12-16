"""The FLOPs of each step of math_draft.md, for one image and one call of the step: one table for the forward, one for
the backward. The listed steps of a block (qkv, attn, out, fc1, fc2) are called once in each of the 12 blocks.

The names are those at the right of the equations; the number in brackets is the equation that is counted.
Only products of two matrices count, with 2 FLOPs per multiply-add. Sums do not count, also not the gradient of b in
(9), which is a sum over the rows (less than 0.2% of the step). Steps that are not listed have no such product: they do
only a few operations per value, so the map (README.md) compares them with the limit of data movement.
"""

from theta import C, D, F, M, P


def product(rows, inner, columns):  # one matrix product: (rows x inner) times (inner x columns)
    return 2 * rows * inner * columns


def linear_backward(rows, inp, out):  # (9): dY W^T, then X^T dY
    return product(rows, out, inp) + product(inp, rows, out)


FORWARD = {
    "embed": product(M, P, D),  # (9)
    "qkv": product(M, D, 3 * D),  # (9)
    "attn": product(M, D, M) + product(M, M, D),  # (11): Q K^T, then P V, each summed over the H heads
    "out": product(M, D, D),  # (9)
    "fc1": product(M, D, F),  # (9)
    "fc2": product(M, F, D),  # (9)
    "pre": product(1, D, D),  # (9), one row per image after the pooling
    "cls": product(1, D, C),  # (9)
}

BACKWARD = {  # in the order in which the backward pass runs
    "cls": linear_backward(1, D, C),  # (9)
    "pre": linear_backward(1, D, D),  # (9)
    "fc2": linear_backward(M, F, D),  # (9)
    "fc1": linear_backward(M, D, F),  # (9)
    "out": linear_backward(M, D, D),  # (9)
    "attn": product(M, D, M) + 3 * product(M, M, D),  # (11): dO V^T, then dQ, dK and dV
    "qkv": linear_backward(M, D, 3 * D),  # (9)
    "embed": product(P, M, D),  # (9): only X^T dY, as the data needs no gradient
}
