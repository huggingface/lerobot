#!/usr/bin/env python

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

import pytest
import torch
from torch import nn

from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel


def _make_stub_expert(
    num_attention_heads: int = 15,
    num_key_value_heads: int = 5,
    attention_implementation: str = "eager",
) -> SmolVLMWithExpertModel:
    model = SmolVLMWithExpertModel.__new__(SmolVLMWithExpertModel)
    nn.Module.__init__(model)
    model.num_attention_heads = num_attention_heads
    model.num_key_value_heads = num_key_value_heads
    model.attention_implementation = attention_implementation
    return model


DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    ),
]


def test_config_default_and_dispatch():
    cfg = SmolVLAConfig()
    assert cfg.attention_implementation == "eager"

    eager_model = _make_stub_expert(attention_implementation="eager")
    assert eager_model.get_attention_interface() == eager_model.eager_attention_forward

    sdpa_model = _make_stub_expert(attention_implementation="sdpa")
    assert sdpa_model.get_attention_interface() == sdpa_model.sdpa_attention_forward


def test_invalid_attention_implementation_raises():
    with pytest.raises(ValueError, match="Unsupported attention_implementation"):
        SmolVLAConfig(attention_implementation="flash_v99")
    with pytest.raises(ValueError, match="Unsupported attention_implementation"):
        SmolVLMWithExpertModel(load_vlm_weights=False, attention_implementation="flash_v99")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("q_len,kv_len", [(12, 12), (5, 16)])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(8, 8), (15, 5)])
def test_sdpa_matches_eager(device, dtype, atol, q_len, kv_len, num_heads, num_kv_heads):
    torch.manual_seed(0)
    batch_size, head_dim = 2, 16

    model = _make_stub_expert(
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        attention_implementation="sdpa",
    )
    q = torch.randn(batch_size, q_len, num_heads, head_dim, dtype=dtype, device=device)
    k = torch.randn(batch_size, kv_len, num_kv_heads, head_dim, dtype=dtype, device=device)
    v = torch.randn(batch_size, kv_len, num_kv_heads, head_dim, dtype=dtype, device=device)

    # Random mask ensuring at least one valid token per row.
    mask = torch.rand(batch_size, q_len, kv_len, device=device) > 0.3
    mask[:, :, 0] = True

    eager_out = model.eager_attention_forward(mask, batch_size, head_dim, q, k, v)
    sdpa_out = model.sdpa_attention_forward(mask, batch_size, head_dim, q, k, v)

    assert sdpa_out.shape == eager_out.shape
    assert sdpa_out.dtype == dtype
    torch.testing.assert_close(sdpa_out, eager_out, atol=atol, rtol=atol)


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_all_masked_row_no_nan(device):
    torch.manual_seed(0)
    batch_size, q_len, kv_len, head_dim = 2, 4, 8, 16
    model = _make_stub_expert(num_attention_heads=8, num_key_value_heads=4, attention_implementation="sdpa")

    q = torch.randn(batch_size, q_len, 8, head_dim, device=device)
    k = torch.randn(batch_size, kv_len, 4, head_dim, device=device)
    v = torch.randn(batch_size, kv_len, 4, head_dim, device=device)
    mask = torch.ones(batch_size, q_len, kv_len, dtype=torch.bool, device=device)
    mask[0, 2, :] = False  # completely masked padding row

    eager_out = model.eager_attention_forward(mask, batch_size, head_dim, q, k, v)
    sdpa_out = model.sdpa_attention_forward(mask, batch_size, head_dim, q, k, v)

    assert not torch.isnan(sdpa_out).any()
    assert not torch.isinf(sdpa_out).any()
    torch.testing.assert_close(sdpa_out, eager_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "device,autocast_dtype",
    [
        ("cpu", torch.bfloat16),
        pytest.param(
            "cuda",
            torch.float16,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
        pytest.param(
            "cuda",
            torch.bfloat16,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
    ],
)
def test_sdpa_all_masked_row_under_autocast(device, autocast_dtype):
    torch.manual_seed(0)
    batch_size, q_len, kv_len, head_dim = 2, 4, 8, 16
    model = _make_stub_expert(num_attention_heads=8, num_key_value_heads=4, attention_implementation="sdpa")

    q = torch.randn(batch_size, q_len, 8, head_dim, device=device)
    k = torch.randn(batch_size, kv_len, 4, head_dim, device=device)
    v = torch.randn(batch_size, kv_len, 4, head_dim, device=device)
    mask = torch.ones(batch_size, q_len, kv_len, dtype=torch.bool, device=device)
    mask[0, 2, :] = False

    eager_out = model.eager_attention_forward(mask, batch_size, head_dim, q, k, v)
    with torch.amp.autocast(device_type=device, dtype=autocast_dtype):
        sdpa_out = model.sdpa_attention_forward(mask, batch_size, head_dim, q, k, v)

    assert not torch.isnan(sdpa_out).any()
    assert not torch.isinf(sdpa_out).any()
    torch.testing.assert_close(sdpa_out, eager_out, atol=1e-5, rtol=1e-5)


def test_sdpa_accepts_additive_float_mask():
    torch.manual_seed(0)
    batch_size, q_len, kv_len, head_dim = 2, 6, 10, 16
    model = _make_stub_expert(num_attention_heads=8, num_key_value_heads=4, attention_implementation="sdpa")

    q = torch.randn(batch_size, q_len, 8, head_dim)
    k = torch.randn(batch_size, kv_len, 4, head_dim)
    v = torch.randn(batch_size, kv_len, 4, head_dim)
    bool_mask = torch.rand(batch_size, q_len, kv_len) > 0.25
    bool_mask[:, :, 0] = True
    float_mask = torch.where(bool_mask, 0.0, torch.finfo(torch.float32).min)

    out_bool = model.sdpa_attention_forward(bool_mask, batch_size, head_dim, q, k, v)
    out_float = model.sdpa_attention_forward(float_mask, batch_size, head_dim, q, k, v)
    torch.testing.assert_close(out_float, out_bool, atol=1e-6, rtol=1e-6)


def test_sdpa_onnx_opset23_exports_fused_attention(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    batch_size, q_len, kv_len, head_dim = 1, 6, 6, 16
    expert = _make_stub_expert(num_attention_heads=8, num_key_value_heads=4, attention_implementation="sdpa")

    class Wrapper(nn.Module):
        def forward(self, mask, q, k, v):
            return expert.sdpa_attention_forward(mask, batch_size, head_dim, q, k, v)

    mask = torch.ones(batch_size, q_len, kv_len, dtype=torch.bool)
    q = torch.randn(batch_size, q_len, 8, head_dim)
    k = torch.randn(batch_size, kv_len, 4, head_dim)
    v = torch.randn(batch_size, kv_len, 4, head_dim)

    onnx_path = tmp_path / "sdpa.onnx"
    torch.onnx.export(
        Wrapper().eval(),
        (mask, q, k, v),
        str(onnx_path),
        opset_version=23,
        input_names=["mask", "q", "k", "v"],
        output_names=["out"],
        dynamo=True,
    )
    proto = onnx.load(str(onnx_path))
    op_types = [n.op_type for n in proto.graph.node]
    assert "Attention" in op_types, f"Expected fused Attention node in {op_types}"
