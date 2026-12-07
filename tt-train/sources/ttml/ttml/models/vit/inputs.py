# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-side ViT input preparation (:func:`patchify`), re-exported by ``ttml.models.vit``.

numpy only, no ttnn or ttml imports: data loaders on machines that cannot import ttnn (e.g. the ViT example's
remote loader servers on JURECA CPU nodes) load this file by path.
"""

from __future__ import annotations

import numpy as np

# The ViTConfig attributes patchify reads; any object with them (e.g. a SimpleNamespace) works as its config.
LAYOUT_FIELDS = ("patch_size", "first_patch_row")


def patchify(images: np.ndarray, config) -> np.ndarray:
    """(B, C, H, W) images -> (B, 1, seq_len, patch_dim) pixel patches of the same dtype (e.g. uint8).

    With pool='cls', row 0 is the zero [CLS] slot. The other rows hold the flattened patches (C, P, P
    order, like a conv weight) in row-major grid order. The model pads the rows to padded_seq_len.
    """
    B, C, H, W = images.shape
    P = config.patch_size
    g = H // P
    patches = images.reshape(B, C, g, P, g, P).transpose(0, 2, 4, 1, 3, 5).reshape(B, 1, g * g, C * P * P)
    r0 = config.first_patch_row
    return np.concatenate([np.zeros((B, 1, r0, C * P * P), images.dtype), patches], axis=2) if r0 else patches
