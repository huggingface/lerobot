# Adapted from shengshu-ai/Motubrain-2.0, commit 5338d43 (CC BY-NC-SA 4.0).
"""Triton implementations of RMS normalization with a channel scale and optional RoPE."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _sum_adjacent(values, count: tl.constexpr):
    even, odd = tl.split(tl.reshape(values, (count // 2, 2)))
    return even + odd


@triton.jit
def _affine_forward(x_ptr, w_ptr, out_ptr, width: tl.constexpr, eps: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, 128)
    sums = tl.full((128,), 0, tl.float32)
    for group in tl.static_range(triton.cdiv(width, 512)):
        for element in tl.static_range(4):
            col = group * 512 + 4 * lanes + element
            value = tl.load(x_ptr + row * width + col, col < width, 0).to(tl.float32)
            sums = tl.fma(value, value, sums)

    # Pair adjacent lanes within each warp, then combine opposite warp pairs.
    s64 = _sum_adjacent(sums, 128)
    s32 = _sum_adjacent(s64, 64)
    s16 = _sum_adjacent(s32, 32)
    s8 = _sum_adjacent(s16, 16)
    s4 = _sum_adjacent(s8, 8)
    low, high = tl.split(tl.trans(tl.reshape(s4, (2, 2))))
    inverse = libdevice.rsqrt(tl.sum(low + high, 0) / width + eps)

    col = tl.arange(0, block)
    value = tl.load(x_ptr + row * width + col, col < width, 0).to(tl.float32)
    weight = tl.load(w_ptr + col, col < width, 0).to(tl.float32)
    normalized = (value * inverse).to(x_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + row * width + col, normalized * weight, col < width)


def affine_rms_inference(x, weight, eps):
    """Apply BF16 affine RMSNorm with the packed CUDA kernel's rounding order."""
    x = x.contiguous()
    output = torch.empty_like(x)
    width = x.size(-1)
    _affine_forward[(x.numel() // width,)](
        x,
        weight,
        output,
        width,
        eps,
        triton.next_power_of_2(width),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _forward(
    x_ptr,
    scale_ptr,
    cos_ptr,
    sin_ptr,
    partner_ptr,
    out_ptr,
    width: tl.constexpr,
    per_scale,
    heads: tl.constexpr,
    positions,
    offset: tl.constexpr,
    rotary: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, block)
    valid = i < width
    x = tl.load(x_ptr + row * width + i, valid, 0).to(tl.float32)
    scale = tl.load(scale_ptr + (row // per_scale) * width + i, valid, 0).to(tl.float32)
    if not rotary and block >= 8 and block < 1024:
        # Accumulate each contiguous eight-channel group before the row sum.
        lane = tl.arange(0, block // 8)
        partial = tl.full((block // 8,), 0, tl.float32)
        for channel in tl.static_range(8):
            value = tl.gather(x, lane * 8 + channel, 0)
            partial = tl.fma(value, value, partial)
        squares = tl.sum(partial, 0)
    else:
        squares = tl.sum(x * x, 0)
    inv = tl.rsqrt(squares / width + 1e-6)
    out = x * inv * (scale + offset)
    if rotary:
        pos = (row // heads) % positions
        c = tl.load(cos_ptr + pos * width + i, valid, 0)
        s = tl.load(sin_ptr + pos * width + i, valid, 0)
        j = tl.load(partner_ptr + i, valid, 0)
        out = tl.fma(tl.gather(out, j, 0), s, out * c)
    tl.store(out_ptr + row * width + i, out, valid)


def scaled_rms_forward(x, scale, offset, cos=None, sin=None, partner=None):
    """Normalize and scale each row, optionally applying rotary embedding."""
    width = x.size(-1)
    x, scale = x.contiguous(), scale.contiguous()
    out = torch.empty_like(x)
    rotary = cos is not None
    _forward[(x.numel() // width,)](
        x,
        scale,
        cos,
        sin,
        partner,
        out,
        width,
        x.numel() // scale.numel(),
        x.size(-2) if rotary else 1,
        cos.numel() // width if rotary else 0,
        offset,
        rotary,
        triton.next_power_of_2(width),
        num_warps=1 if rotary else 4,
    )
    return out
