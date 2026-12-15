"""The chips: open R of them, move data to them and back, and average the gradients over them.
Copied from the class Devices of the old train_vit.py.

With R > 1, the inputs x and the classes y of a micro-batch are split along the first axis, one share of B images
per chip. A tensor made without the mapper (the parameters theta, the masks) is the same on every chip.
"""

import collections

import numpy as np
import torch
import ttml
import ttnn

R = 1  # the number of chips, Section 1
ctx = mapper = composer = None


def open_chips(r):
    global R, ctx, mapper, composer
    R, ctx = r, ttml.autograd.AutoContext.get_instance()
    if R == 1:
        ctx.open_device()
        return
    ttml.open_device_mesh(ttml.Mesh((1, R), ("_", "dp")))
    ctx.initialize_parallelism_context(ttml.autograd.DistributedConfig(enable_ddp=True, enable_tp=False))
    mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(ctx.get_device(), 0)
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(ctx.get_device(), 0)


def close_chips():
    ttml.close_device_mesh()


def constant(array, dtype):
    """A host array as a ttml tensor, the same on every chip."""
    return ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(array, np.float32), ttnn.Layout.TILE, dtype)


def upload(x):
    """The inputs x of a micro-batch (whole numbers 0 to 255) as float32 on the chips, one share per chip."""
    X = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(x)), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=ctx.get_device(), mesh_mapper=mapper)  # fmt: skip
    return ttnn.to_layout(ttnn.typecast(X, ttnn.DataType.FLOAT32), ttnn.TILE_LAYOUT)


def classes(y):
    """The classes y of a micro-batch on the chips, one share per chip."""
    y = y.reshape(-1, 1).astype(np.uint32)
    return ttml.autograd.Tensor.from_numpy(y, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper)


def partners(y):
    """y_pi(i) of (3): the class of the partner pi(i), the previous image on the same chip (the first takes the
    last)."""
    return np.roll(y.reshape(R, -1), 1, axis=1).reshape(-1)


def to_host(X):
    """A tensor from the chips as a numpy array; the shares of the chips are put together again."""
    return X.to_numpy(composer=composer) if composer is not None else X.to_numpy()


def mean_over_chips(params):
    """(16), the mean over the R chips: replaces the gradient g of every parameter p of theta by its mean over the
    chips, summed in 32 bits. params is theta.params.
    Gradients of the same shape are averaged together in one transfer (about 13 transfers, not 150)."""
    if R == 1:
        return
    same_shape = collections.defaultdict(list)
    for p in params.values():
        if p.is_grad_initialized():
            g = p.get_grad()
            same_shape[(tuple(g.shape), g.dtype)].append((p, g))
    for (shape, _), members in same_shape.items():
        grads = [g for _, g in members]
        joined = grads[0] if len(grads) == 1 else ttnn.concat(grads, dim=0)
        mean = ttml.core.distributed.synchronize_tensor(joined, [1], reduce_dtype=ttnn.DataType.FLOAT32)
        if len(members) == 1:
            members[0][0].set_grad(mean)
            continue
        size = shape[0]
        for j, (p, _) in enumerate(members):
            p.set_grad(ttnn.slice(mean, [j * size, 0, 0, 0], [(j + 1) * size, *shape[1:]]))
