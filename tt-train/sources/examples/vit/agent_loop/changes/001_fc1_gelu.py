"""Example of a change: fc1 and gelu as one step, U = GELU(X W_1 + b_1). Equations (9) and (12).
Not used by default:  python train.py --changes changes/001_fc1_gelu.py

Forward: one ttnn.linear with the GELU fused into the matmul.
Backward: the fused forward does not keep A = X W_1 + b_1, so A is computed again. Then (12) and (9).

Rules for a change file:
- forward(ctx, ...) gets what the claimed steps take from outside, in the order of first use: here X, then the
  parameter bundle of fc1. It computes with ttnn on .get_value() and returns ttnn tensors.
- backward(ctx, ...) gets the gradient of each result and returns one gradient per argument of forward; for a
  bundle a dict such as {"W": ..., "b": ...}.
- A change for steps without a gradient (upload, mixup, rho, mean, clip, adamw) has only a forward.
"""

import ttml
import ttnn

from plan import replaces


@replaces("fc1 gelu")
class Fc1Gelu:
    def forward(ctx, X, p):
        ctx.X, ctx.W, ctx.b = X.get_value(), p.W.get_value(), p.b.get_value()
        return ttnn.linear(ctx.X, ctx.W, bias=ctx.b, transpose_b=True, activation="gelu", **settings())

    def backward(ctx, dU):
        A = ttnn.linear(ctx.X, ctx.W, bias=ctx.b, transpose_b=True, **settings())
        dA = ttnn.gelu_bw(dU, A)[0]  # (12)
        x, w, b, a = (ttml.autograd.Tensor(v, True) for v in (ctx.X, ctx.W, ctx.b, A))
        a.set_grad(dA)
        ttml.ops.linear.ttnn_linear_backward(x, w, b, a)  # (9): fills the gradients of x, w and b
        return x.get_grad(), {"W": w.get_grad(), "b": b.get_grad()}


def settings():
    """As ttml's own linear layer: full precision, 32-bit sums, all cores."""
    device = ttml.autograd.AutoContext.get_instance().get_device()
    grid = device.compute_with_storage_grid_size()
    return dict(compute_kernel_config=ttnn.init_device_compute_kernel_config(
                    device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, packer_l1_acc=True),
                core_grid=ttnn.CoreGrid(x=grid.x, y=grid.y))  # fmt: skip
