# SPDX-License-Identifier: Apache-2.0
"""Bit-exact A5 E2M1 panels. No hardware selection, JIT or global memory allocation at import."""

import torch


def table_bytes():
    # Decode the low nibble first. A5 uses E4M3 / 64 and multiplies by
    # exactly 64 at FIXPIPE, including the two signs of zero.
    return bytes(((v & 7) << 2) | ((v & 8) << 4) for pair in range(256) for v in (pair, pair >> 4))


def pack(weight, scale, columns=64):
    if (
        columns not in (64, 96, 128, 192, 256)
        or weight.shape != (128, 1536, 768)
        or scale.shape != (128, 1536, 48)
        or weight.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or weight.device != scale.device
        or not weight.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError("Expected the original contiguous HY4 W4A8 checkpoint tensors")
    # Use only detached views. Materialize the final panels once per layer.
    lane = columns // 2
    w = weight.detach().view(128, 1536 // lane, lane, 48, 16)
    raw = w.transpose(2, 3).contiguous().view(128 * 1536 // lane, columns * 384)
    s = scale.detach().view(128, 96, 16, 24, 2)
    sw = s.transpose(2, 3).contiguous().view(12288, 24, 16, 2)
    table = torch.tensor(list(table_bytes()), dtype=torch.uint8, device=weight.device)
    return raw, sw, table
