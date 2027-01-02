# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""NATTEN's neighborhood attention in plain PyTorch, for the Video VAE without NATTEN and on any device."""

import itertools
import logging
import math
from collections.abc import Sequence
from functools import cache

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

# Keys one chunk of queries gathers, in elements: 1 GiB in float32, which bounds the extra memory.
_NEIGHBORHOOD_CHUNK_ELEMENTS = 2**28


def _window(size: int, kernel: int, causal: bool, device: torch.device) -> tuple[Tensor, Tensor | None]:
    """The ``(size, kernel)`` key positions each query of one axis attends to, and for a causal window, which
    of them it sees.

    These are NATTEN's rules with dilation 1: the window is centered on the query (an even window reaches
    one key further back) and shifted inward at the borders. A causal window ends at the query, so the first
    queries see fewer keys.
    """
    if size < kernel:
        raise ValueError(f"A window of {kernel} keys needs at least {kernel} positions per axis, got {size}")
    query = torch.arange(size, device=device)
    start = (query - (kernel - 1 if causal else kernel // 2)).clamp(0, size - kernel)
    keys = start[:, None] + torch.arange(kernel, device=device)
    return keys, (keys <= query[:, None] if causal else None)


def _neighbors(x: Tensor, windows: list[Tensor]) -> Tensor:
    """Gather ``(batch, *spatial, heads, dim)`` into ``(batch, *queries, heads, window, dim)``."""
    n = len(windows)
    batch, *spatial, heads, dim = x.shape
    # Gather whole rows by a flat (position, head) index, ordered so the window axes merge without a copy.
    row = torch.arange(heads, device=x.device).view([1] * n + [-1] + [1] * n)
    stride = heads
    for axis in reversed(range(n)):
        shape = [1] * (2 * n + 1)
        shape[axis], shape[n + 1 + axis] = windows[axis].shape
        row = row + windows[axis].view(shape) * stride
        stride *= spatial[axis]
    return x.reshape(batch, -1, dim)[:, row].flatten(n + 2, 2 * n + 1)


@cache
def _warn_without_natten() -> None:
    logger.warning(
        "NATTEN's fused kernels are not available, so the Video VAE computes its attention on CUDA in "
        "plain PyTorch, which is much slower. They need an NVIDIA GPU, Ampere or newer, and a NATTEN wheel "
        "built for your torch, see https://huggingface.co/docs/lerobot/flux3."
    )


# Compiling it takes about 15 minutes for a DROID clip, and can crash on the CPU.
@torch.compiler.disable()
def neighborhood_attention(
    q: Tensor, k: Tensor, v: Tensor, kernel_size: Sequence[int], is_causal: Sequence[bool]
) -> Tensor:
    """``q``, ``k`` and ``v`` are ``(batch, *spatial, heads, head_dim)``. Along every spatial axis each query
    attends to the keys of its window (see ``_window``). Computed in float32, returned in the dtype of ``v``.
    Autocast is off here, or the bfloat16 autocast the policy encodes videos under would multiply in bfloat16.
    """
    if q.is_cuda:
        _warn_without_natten()
    n = q.dim() - 3
    sizes = q.shape[1:-2]
    windows = [_window(*axis, q.device) for axis in zip(sizes, kernel_size, is_causal, strict=True)]
    # Queries per chunk along each axis. The last axes stay whole while they fit, so big frames split by rows.
    fit = max(1, _NEIGHBORHOOD_CHUNK_ELEMENTS // math.prod([q.shape[0], *q.shape[-2:], *kernel_size]))
    chunks: list[int] = []
    for size in reversed(sizes):
        chunks.insert(0, min(size, fit))
        fit = max(1, fit // size)
    out = v.new_empty(v.shape)
    ranges = [range(0, size, chunk) for size, chunk in zip(sizes, chunks, strict=True)]
    with torch.autocast(q.device.type, enabled=False):
        for starts in itertools.product(*ranges):
            queries, slab, keys = [slice(None)], [slice(None)], []
            for start, chunk, (window, _), kernel in zip(starts, chunks, windows, kernel_size, strict=True):
                # The keys of these queries lie within kernel - 1 positions of them, so only those are upcast.
                first = max(0, start - kernel + 1)
                queries.append(slice(start, start + chunk))
                slab.append(slice(first, start + chunk + kernel - 1))
                keys.append(window[start : start + chunk] - first)
            query = (q[tuple(queries)].float() * q.shape[-1] ** -0.5).unsqueeze(-1)
            logits = (_neighbors(k[tuple(slab)].float(), keys) @ query).squeeze(-1).unflatten(-1, kernel_size)
            for axis, (_, seen) in enumerate(windows):
                if seen is not None:
                    shape = [1] * (2 * n + 1)
                    shape[axis], shape[n + 1 + axis] = -1, kernel_size[axis]
                    logits = logits.masked_fill(~seen[queries[axis + 1]].view(shape), float("-inf"))
            weights = logits.flatten(-n).softmax(-1).unsqueeze(-2)
            out[tuple(queries)] = (weights @ _neighbors(v[tuple(slab)].float(), keys)).squeeze(-2)
    return out
