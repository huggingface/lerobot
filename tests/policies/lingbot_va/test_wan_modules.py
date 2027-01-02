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

"""Unit tests for Wan2.2 RoPE, KV-cache, and transformer block helpers in LingBot-VA."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("diffusers")

from lerobot.policies.lingbot_va.utils import (
    WanAttention,
    WanRotaryPosEmbed,
    WanTransformer3DModel,
    WanTransformerBlock,
)


@pytest.mark.parametrize("head_dim", [96, 128])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_wan_rotary_pos_embed_matches_reference_and_non_persistent(head_dim: int, batch_size: int) -> None:
    rope = WanRotaryPosEmbed(head_dim, (1, 2, 2), 1024)
    assert "freqs_base" in dict(rope.named_buffers())
    assert "freqs_base" not in rope.state_dict()

    f_base, h_base, w_base = rope._precompute_freqs_base()
    grid_ids = torch.randint(0, 32, (batch_size, 3, 64), dtype=torch.int64)
    expected_freqs = torch.cat(
        [
            grid_ids[:, 0, :].unsqueeze(-1) * f_base,
            grid_ids[:, 1, :].unsqueeze(-1) * h_base,
            grid_ids[:, 2, :].unsqueeze(-1) * w_base,
        ],
        dim=-1,
    ).float()
    expected = torch.polar(torch.ones_like(expected_freqs), expected_freqs)

    actual = rope(grid_ids)
    assert actual.dtype == torch.complex64
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_wan_attention_rope_matches_reference(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    attn = WanAttention(dim=72, heads=3, dim_head=24, attn_mode="torch").to(dtype).eval()
    rope = WanRotaryPosEmbed(24, (1, 2, 2), 64)
    grid_ids = torch.randint(0, 16, (1, 3, 12), dtype=torch.int64)
    rotary_emb = rope(grid_ids)[:, :, None]

    x = torch.randn(1, 12, 72, dtype=dtype)
    with torch.no_grad():
        actual = attn(x, x, x, rotary_emb=rotary_emb, update_cache=0)

        q = attn.norm_q(attn.to_q(x)).to(dtype).unflatten(2, (3, 24))
        k = attn.norm_k(attn.to_k(x)).to(dtype).unflatten(2, (3, 24))
        v = attn.to_v(x).unflatten(2, (3, 24))
        q_ref = (
            torch.view_as_real(
                torch.view_as_complex(q.to(torch.float64).reshape(1, 12, 3, 12, 2)) * rotary_emb
            )
            .flatten(3)
            .to(dtype)
        )
        k_ref = (
            torch.view_as_real(
                torch.view_as_complex(k.to(torch.float64).reshape(1, 12, 3, 12, 2)) * rotary_emb
            )
            .flatten(3)
            .to(dtype)
        )
        expected = attn.to_out[0](attn.attn_op(q_ref, k_ref, v).flatten(2, 3).type_as(q_ref))

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def test_wan_attention_readonly_pass_does_not_mutate_or_evict_cache() -> None:
    torch.manual_seed(1)
    attn = WanAttention(dim=32, heads=2, dim_head=16, attn_mode="torch").eval()
    attn.init_kv_cache(
        "pos", total_token_len=6, num_head=2, head_dim=16, device="cpu", dtype=torch.float32, batch_size=1
    )

    with torch.no_grad():
        # Empty cache read-only pass matches no-cache pass exactly.
        q0 = torch.randn(1, 2, 32)
        out_empty = attn(q0, q0, q0, rotary_emb=None, update_cache=0, cache_name="pos")
        attn.clear_cache("pos")
        out_nocache = attn(q0, q0, q0, rotary_emb=None, update_cache=0, cache_name="pos")
        torch.testing.assert_close(out_empty, out_nocache)

        # Populate cache to 100% capacity: 4 observed + 2 predicted = 6 slots.
        attn.init_kv_cache(
            "pos", total_token_len=6, num_head=2, head_dim=16, device="cpu", dtype=torch.float32, batch_size=1
        )
        q_obs = torch.randn(1, 4, 32)
        out_obs = attn(q_obs, q_obs, q_obs, rotary_emb=None, update_cache=2, cache_name="pos")
        q_pred = torch.randn(1, 2, 32)
        out_pred = attn(q_pred, q_pred, q_pred, rotary_emb=None, update_cache=1, cache_name="pos")

        cache = attn.attn_caches["pos"]
        mask_before = cache["mask"].clone()
        id_before = cache["id"].clone()
        is_pred_before = cache["is_pred"].clone()
        k_before = cache["k"].clone()
        v_before = cache["v"].clone()

        # Read-only pass (update_cache=0) on a full cache must attend over all 6 cached + 2 new tokens
        # without evicting or mutating any cache state.
        q_ro = torch.randn(1, 2, 32)
        out_ro = attn(q_ro, q_ro, q_ro, rotary_emb=None, update_cache=0, cache_name="pos")

        assert torch.equal(cache["mask"], mask_before)
        assert torch.equal(cache["id"], id_before)
        assert torch.equal(cache["is_pred"], is_pred_before)
        assert torch.equal(cache["k"], k_before)
        assert torch.equal(cache["v"], v_before)

        # Verify exact mathematical equivalence against explicit full-history attention.
        q_proj = attn.norm_q(attn.to_q(q_ro)).unflatten(2, (2, 16))
        k_proj = attn.norm_k(attn.to_k(q_ro)).unflatten(2, (2, 16))
        v_proj = attn.to_v(q_ro).unflatten(2, (2, 16))
        k_full = torch.cat([k_before, k_proj], dim=1)
        v_full = torch.cat([v_before, v_proj], dim=1)
        expected_ro = attn.to_out[0](attn.attn_op(q_proj, k_full, v_full).flatten(2, 3).type_as(q_proj))
        torch.testing.assert_close(out_ro, expected_ro, atol=1e-5, rtol=1e-5)

        # Verify a subsequent write pass (update_cache=1) evicts the 2 oldest slots and preserves remaining 4 + new 2.
        out_pred2 = attn(q_ro, q_ro, q_ro, rotary_emb=None, update_cache=1, cache_name="pos")
        assert int(cache["mask"].sum().item()) == 6
        assert int(cache["is_pred"].sum().item()) == 4
        assert out_obs.shape == (1, 4, 32)
        assert out_pred.shape == out_pred2.shape == (1, 2, 32)


def test_wan_attention_allocate_slots_overflow_and_restore() -> None:
    attn = WanAttention(dim=16, heads=2, dim_head=8, attn_mode="torch").eval()
    attn.init_kv_cache(
        "pos", total_token_len=4, num_head=2, head_dim=8, device="cpu", dtype=torch.float32, batch_size=1
    )
    with pytest.raises(RuntimeError, match="KV cache exhausted"):
        attn.allocate_slots("pos", key_size=5)

    with torch.no_grad():
        q = torch.randn(1, 2, 16)
        attn(q, q, q, rotary_emb=None, update_cache=1, cache_name="pos")
        assert int(attn.attn_caches["pos"]["mask"].sum().item()) == 2
        active_slots = attn.attn_caches["pos"]["mask"].nonzero(as_tuple=False).squeeze(-1)
        attn.restore_cache("pos", active_slots)
        assert not attn.attn_caches["pos"]["mask"].any()
        assert (attn.attn_caches["pos"]["id"] == -1).all()
        assert not attn.attn_caches["pos"]["is_pred"].any()


def test_wan_transformer_block_and_model_adaln_forward_parity() -> None:
    torch.manual_seed(2)
    block = WanTransformerBlock(
        dim=72, ffn_dim=96, num_heads=3, cross_attn_norm=True, attn_mode="torch"
    ).eval()
    x = torch.randn(1, 8, 72)
    enc = torch.randn(1, 5, 72)
    temb = torch.randn(1, 8, 6, 72)
    rope = WanRotaryPosEmbed(24, (1, 2, 2), 64)
    rotary_emb = rope(torch.randint(0, 16, (1, 3, 8), dtype=torch.int64))[:, :, None]

    with torch.no_grad():
        actual = block(x, enc, temb, rotary_emb, update_cache=0)

        table = block.scale_shift_table[None] + temb.float()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = table.unbind(dim=2)
        h = (block.norm1(x.float()) * (1.0 + scale_msa) + shift_msa).type_as(x)
        h = (x.float() + block.attn1(h, h, h, rotary_emb, update_cache=0) * gate_msa).type_as(x)
        h_norm2 = block.norm2(h.float()).type_as(h)
        h = h + block.attn2(h_norm2, enc, enc, None, update_cache=0)
        h_norm3 = (block.norm3(h.float()) * (1.0 + c_scale_msa) + c_shift_msa).type_as(h)
        expected = (h.float() + block.ffn(h_norm3).float() * c_gate_msa).type_as(h)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    model = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=3,
        attention_head_dim=24,
        in_channels=8,
        out_channels=8,
        action_dim=6,
        text_dim=32,
        freq_dim=32,
        ffn_dim=64,
        num_layers=2,
        attn_mode="torch",
    ).eval()
    inp = {
        "noisy_latents": torch.randn(1, 8, 2, 4, 4),
        "text_emb": torch.randn(1, 4, 32),
        "timesteps": torch.full((1, 2), 500.0),
        "grid_id": torch.randint(0, 8, (1, 3, 8), dtype=torch.int64),
    }
    with torch.no_grad():
        out_video = model(inp, update_cache=0, action_mode=False)
    assert out_video.shape == (1, 2 * 4 * 4, 8)
