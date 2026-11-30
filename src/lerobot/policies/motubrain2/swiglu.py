# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-round SwiGLU used by Motubrain 2.0's low-precision inference MLP."""

import torch

from .reference.operators import has_triton

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
else:

    @triton.jit
    def _swiglu_kernel(packed, output, count, width: tl.constexpr, block: tl.constexpr):
        index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
        offset = index // width * (2 * width) + index % width
        gate = tl.load(packed + offset, index < count, other=0).to(tl.float32)
        value = tl.load(packed + offset + width, index < count, other=0).to(tl.float32)
        sigmoid = 1.0 / (1.0 + tl.exp(-gate))
        tl.store(output + index, gate * sigmoid * value, index < count)


def inference_swiglu(packed: torch.Tensor) -> torch.Tensor:
    width = packed.shape[-1] // 2
    if triton is not None and packed.is_cuda and not torch.is_grad_enabled():
        result = packed.new_empty((*packed.shape[:-1], width))
        if result.numel():
            _swiglu_kernel[(triton.cdiv(result.numel(), 256),)](
                packed.contiguous(), result, result.numel(), width, 256
            )
        return result
    gate, value = packed.float().chunk(2, dim=-1)
    return (gate * torch.sigmoid(gate) * value).to(packed.dtype)


def _release_swiglu(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    gate_fp32 = gate.float()
    return (gate_fp32 * torch.sigmoid(gate_fp32) * value.float()).to(gate.dtype)


_compiled_release_swiglu = torch.compile(_release_swiglu, fullgraph=True, dynamic=True)


def reference_swiglu(packed: torch.Tensor) -> torch.Tensor:
    """Follow the released SwiGLU's eager/compiled dispatch and FP32 rounding."""
    gate, value = packed.chunk(2, dim=-1)
    if packed.is_cuda and has_triton():
        return _compiled_release_swiglu(gate, value)
    return _release_swiglu(gate, value)
