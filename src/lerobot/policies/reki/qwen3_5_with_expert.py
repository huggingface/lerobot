# Copyright 2026 Kyutai and The HuggingFace Inc. team. All rights reserved.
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

"""Qwen3.5 VLM backbone paired with the REKI DiT action expert and register memory."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
import types
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import torch.nn.functional as F  # noqa: N812
import torch.utils.checkpoint
from torch import Tensor, nn

from lerobot.utils.import_utils import _transformers_available, require_package

from ..pi_gemma import PiGemmaRMSNorm, _gated_residual

if TYPE_CHECKING or _transformers_available:
    from transformers import AttentionInterface, AutoConfig, AutoModelForImageTextToText, PreTrainedModel
    from transformers.activations import ACT2FN
    from transformers.initialization import no_init_weights
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5GatedDeltaNet,
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
        apply_rotary_pos_emb,
        apply_rotary_pos_emb_vision,
        rotate_half,
    )
else:
    AttentionInterface = None
    AutoConfig = None
    AutoModelForImageTextToText = None
    PreTrainedModel = nn.Module  # type: ignore[misc,assignment]
    ACT2FN = {}
    no_init_weights = contextlib.nullcontext
    Qwen3_5Config = None
    Qwen3_5DecoderLayer = nn.Module  # type: ignore[misc,assignment]
    Qwen3_5GatedDeltaNet = None
    Qwen3_5RMSNorm = nn.RMSNorm  # type: ignore[misc,assignment]
    Qwen3_5TextRotaryEmbedding = nn.Module  # type: ignore[misc,assignment]
    apply_rotary_pos_emb = None
    apply_rotary_pos_emb_vision = None
    rotate_half = None

FLA_RUNTIME_READY = False
try:
    from fla.modules.conv import causal_conv1d as fla_causal_conv1d
    from fla.modules.fused_norm_gate import rms_norm_gated as fla_rms_norm_gated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gated_delta_rule

    FLA_RUNTIME_READY = True
except Exception:  # pragma: no cover - optional flash-linear-attention or Triton unavailable
    fla_causal_conv1d = None
    fla_rms_norm_gated = None
    fla_chunk_gated_delta_rule = None

try:
    from torch.nn.attention.varlen import varlen_attn as torch_varlen_attn

    VARLEN_ATTN_PARAMS: dict[str, Any] = dict(inspect.signature(torch_varlen_attn).parameters)
    HAS_TORCH_VARLEN = True
except Exception:  # pragma: no cover
    torch_varlen_attn = None
    VARLEN_ATTN_PARAMS = {}
    HAS_TORCH_VARLEN = False

TEXT_VARLEN_ATTENTION = "reki_varlen"

FLA_INFERENCE_CONFIGS: dict[tuple[str, str], tuple[dict[str, Any], int, int]] = {
    ("fla.modules.fused_norm_gate", "layer_norm_gated_fwd_kernel"): ({"BT": 16}, 16, 3),
    ("fla.modules.l2norm", "l2norm_fwd_kernel"): ({"BT": 8}, 4, 3),
    ("fla.ops.utils.solve_tril", "merge_16x16_to_64x64_inverse_kernel"): (
        {"DOT_PRECISION": "ieee"},
        4,
        3,
    ),
}
_fla_inference_tuners: list[tuple[Any, list[Any]]] | None = None


def _sdpa_segment_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_q: Tensor,
    cu_k: Tensor,
    is_causal: bool,
) -> Tensor:
    """Pure-PyTorch per-segment SDPA fallback matching `varlen_attn` semantics."""
    out = torch.zeros((q.shape[0], q.shape[1], v.shape[2]), dtype=q.dtype, device=q.device)
    n_rep = q.shape[1] // k.shape[1]
    q_bounds = cu_q.detach().cpu().tolist()
    k_bounds = cu_k.detach().cpu().tolist()
    for seg_idx in range(len(q_bounds) - 1):
        q_start, q_end = int(q_bounds[seg_idx]), int(q_bounds[seg_idx + 1])
        if q_start == q_end:
            continue
        k_start, k_end = int(k_bounds[seg_idx]), int(k_bounds[seg_idx + 1])
        q_seg = q[q_start:q_end].transpose(0, 1).unsqueeze(0)
        k_seg = k[k_start:k_end].transpose(0, 1).unsqueeze(0)
        v_seg = v[k_start:k_end].transpose(0, 1).unsqueeze(0)
        if n_rep > 1:
            k_seg = k_seg.repeat_interleave(n_rep, dim=1)
            v_seg = v_seg.repeat_interleave(n_rep, dim=1)
        seg_out = F.scaled_dot_product_attention(q_seg, k_seg, v_seg, is_causal=is_causal)
        out[q_start:q_end] = seg_out.squeeze(0).transpose(0, 1)
    return out


def varlen_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_q: Tensor,
    cu_k: Tensor,
    max_q: int,
    max_k: int,
    is_causal: bool = False,
) -> Tensor:
    """Run variable-length multi-head/GQA attention over packed `[T, H, D]` rows.

    Uses PyTorch's CUDA `varlen_attn` FlashAttention kernel for fp16/bf16 CUDA tensors, and
    falls back to exact per-segment `F.scaled_dot_product_attention` on CPU or float32 tensors.
    """
    if HAS_TORCH_VARLEN and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        if "is_causal" in VARLEN_ATTN_PARAMS:
            kwargs: dict[str, Any] = {"is_causal": is_causal}
        else:
            kwargs = {"window_size": (-1, 0) if is_causal else (-1, -1)}
            if "enable_gqa" in VARLEN_ATTN_PARAMS:
                kwargs["enable_gqa"] = True
        out = torch_varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs)
        return cast(Tensor, out)
    return _sdpa_segment_attention(q, k, v, cu_q, cu_k, is_causal=is_causal)


def cu_seqlens(counts: Tensor) -> Tensor:
    """Return int32 cumulative sequence lengths `[0, c_0, c_0 + c_1, ...]`."""
    return torch.cat([torch.zeros(1, device=counts.device, dtype=torch.int32), counts.cumsum(0)]).to(
        torch.int32
    )


def cu_single(n: int, device: torch.device) -> Tensor:
    """Build single-segment int32 `cu_seqlens = [0, n]` directly on `device`."""
    if n == 0:
        return torch.zeros(2, dtype=torch.int32, device=device)
    return torch.arange(0, 2 * n, n, dtype=torch.int32, device=device)


def cu_seqlens_from(lens: list[int], device: torch.device) -> Tensor:
    """Build int32 `cu_seqlens` for host-known segment lengths on `device`."""
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device=device)
    for idx, length in enumerate(lens):
        cu[idx + 1] = length
    return cu.cumsum(0, dtype=torch.int32)


def register_shared_row_offsets(cs_per_sample: Tensor, n_reg: int, n_draws: int) -> Tensor:
    """Return within-block MRoPE slot offsets when `n_draws` share one `[R registers]` prefix."""
    device = cs_per_sample.device
    cs_long = cs_per_sample.long()
    total_rows = int(cs_long.sum().item())
    cu_e = torch.zeros(cs_long.shape[0] + 1, dtype=torch.long, device=device)
    cu_e[1:] = cs_long.cumsum(0)
    off = torch.arange(total_rows, device=device) - cu_e[:-1].repeat_interleave(cs_long)
    cs_act = ((cs_long - n_reg) // n_draws).clamp_min(1).repeat_interleave(cs_long)
    return torch.where(off < n_reg, off, n_reg + (off - n_reg) % cs_act)


def gated_residual(x: Tensor, y: Tensor, gate: Tensor | None) -> Tensor:
    """Apply `_gated_residual` with non-optional tensor inputs."""
    res = _gated_residual(x, y, gate)
    assert res is not None
    return res


class RegisterAdaRMSNorm(PiGemmaRMSNorm):
    """Adaptive RMSNorm on action rows and plain unmodulated RMSNorm (gate=1) on register rows."""

    def __init__(self, dim: int, eps: float = 1e-6, cond_dim: int | None = None) -> None:
        super().__init__(dim, eps=eps, cond_dim=cond_dim)
        self.register_weight = nn.Parameter(torch.zeros(dim))

    def forward(  # type: ignore[override]
        self,
        x: Tensor,
        cond: Tensor | None = None,
        *,
        is_register: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        """Normalize `x` with AdaRMS modulation on action rows and plain RMSNorm on registers."""
        normed, gate = super().forward(x, cond=cond)
        plain = (self._norm(x) * (1.0 + self.register_weight.float())).type_as(x)
        sel = is_register.unsqueeze(-1)
        normed = torch.where(sel, plain, normed)
        if gate is not None:
            gate = torch.where(sel, torch.ones_like(gate), gate)
        return normed, gate


def modulated_norm(
    norm: PiGemmaRMSNorm,
    x: Tensor,
    modulation: Tensor,
    is_register: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Evaluate `RegisterAdaRMSNorm` from precomputed `modulation = norm.dense(cond)`."""
    scale, shift, gate = modulation.chunk(3, dim=-1)
    normed = (norm._norm(x) * (1.0 + scale.float()) + shift.float()).to(x.dtype)
    gate = gate.to(x.dtype)
    if is_register is None:
        return normed, gate
    reg_weight: Tensor = cast(RegisterAdaRMSNorm, norm).register_weight
    plain = (norm._norm(x) * (1.0 + reg_weight.float())).type_as(x)
    sel = is_register.unsqueeze(-1)
    return torch.where(sel, plain, normed), torch.where(sel, torch.ones_like(gate), gate)


class RegisterCache:
    """Right-aligned per-episode ring buffer of pre-RoPE expert register keys and values."""

    def __init__(
        self,
        num_layers: int,
        n_reg: int,
        capacity: int,
        n_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.n_reg = n_reg
        self.capacity = capacity
        shape = (num_layers, capacity * n_reg, n_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.n_valid = torch.zeros((), dtype=torch.int32, device=device)
        self.n_frames = 0
        for tensor in (self.k, self.v, self.n_valid):
            torch._dynamo.mark_static_address(tensor)

    def reset(self) -> None:
        """Reset valid-frame count to zero while keeping buffer storage fixed."""
        self.n_frames = 0
        self.n_valid.zero_()

    def append_frame(self, k_new: Tensor, v_new: Tensor) -> None:
        """Append the current frame's pre-RoPE register `k_new`/`v_new` `[L, R, H, D]`."""
        if self.capacity == 0:
            return
        self.k.copy_(torch.cat([self.k[:, self.n_reg :], k_new], dim=1))
        self.v.copy_(torch.cat([self.v[:, self.n_reg :], v_new], dim=1))
        self.n_frames = min(self.n_frames + 1, self.capacity)
        self.n_valid.fill_(self.n_frames)


@contextlib.contextmanager
def fla_inference_configs() -> Iterator[None]:
    """Pin autotuned FLA Triton kernels to deterministic launch configs during inference prefill."""
    if not FLA_RUNTIME_READY:
        yield
        return

    global _fla_inference_tuners
    if _fla_inference_tuners is None:
        try:
            from triton.runtime.autotuner import Autotuner

            tuners: list[tuple[Any, list[Any]]] = []
            for (module_name, kernel_name), (kwargs, num_warps, num_stages) in FLA_INFERENCE_CONFIGS.items():
                tuner = getattr(importlib.import_module(module_name), kernel_name, None)
                if tuner is None:
                    continue
                while not isinstance(tuner, Autotuner) and hasattr(tuner, "fn"):
                    tuner = tuner.fn
                if not isinstance(tuner, Autotuner):
                    continue
                pinned = [
                    cfg
                    for cfg in tuner.configs
                    if cfg.kwargs == kwargs and cfg.num_warps == num_warps and cfg.num_stages == num_stages
                ]
                if len(pinned) == 1:
                    tuners.append((tuner, pinned))
            _fla_inference_tuners = tuners
        except Exception:  # pragma: no cover
            _fla_inference_tuners = []

    saved = [(tuner, tuner.configs) for tuner, _ in _fla_inference_tuners]
    for tuner, pinned in _fla_inference_tuners:
        tuner.configs = pinned
    try:
        yield
    finally:
        for tuner, configs in saved:
            tuner.configs = configs


class LinearPatchEmbed(nn.Module):
    """Qwen3.5 vision patch embed with the `t=2` temporal `Conv3d` folded into a single `Linear`."""

    def __init__(self, in_features: int, embed_dim: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.proj = nn.Linear(in_features, embed_dim, bias=True)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Project flattened single-frame vision patches `[N_patches, C * p * p]`."""
        weight = self.proj.weight
        if hidden_states.shape[-1] != self.in_features:
            raise ValueError(
                f"LinearPatchEmbed expected last dim {self.in_features}, got {hidden_states.shape[-1]}."
            )
        return self.proj(hidden_states.to(weight.dtype))

    @classmethod
    def from_conv3d(cls, patch_embed: nn.Module, fold_weights: bool = True) -> LinearPatchEmbed:
        """Replace a `Qwen3_5VisionPatchEmbed` (`Conv3d`) with its temporally folded `Linear`."""
        conv = patch_embed.proj
        if not isinstance(conv, nn.Conv3d):
            raise TypeError(f"Expected nn.Conv3d vision patch embed, got {type(conv).__name__}.")
        embed_dim = conv.weight.shape[0]
        in_features = int(conv.weight.shape[1] * conv.weight.shape[3] * conv.weight.shape[4])
        module = cls(in_features, embed_dim).to(conv.weight.device, conv.weight.dtype)
        if fold_weights:
            with torch.no_grad():
                folded = conv.weight.sum(dim=2).reshape(embed_dim, in_features)
                module.proj.weight.copy_(folded)
                if conv.bias is not None and module.proj.bias is not None:
                    module.proj.bias.copy_(conv.bias)
        return module


def linearize_vision_patch_embed(vlm: Any, fold_weights: bool = True) -> None:
    """Swap `vlm.model.visual.patch_embed` from `Conv3d` to `LinearPatchEmbed`."""
    visual = vlm.model.visual
    patch_embed = visual.patch_embed
    if isinstance(patch_embed, LinearPatchEmbed):
        return
    visual.patch_embed = LinearPatchEmbed.from_conv3d(patch_embed, fold_weights=fold_weights)


def _text_varlen_attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[Tensor, None]:
    """Causal attention callback registered in Transformers' `AttentionInterface` for packed BS=1."""
    del module, attention_mask, scaling
    out = varlen_attention(
        query[0].transpose(0, 1).contiguous(),
        key[0].transpose(0, 1).contiguous(),
        value[0].transpose(0, 1).contiguous(),
        kwargs["cu_seq_lens_q"],
        kwargs["cu_seq_lens_k"],
        kwargs["max_length_q"],
        kwargs["max_length_k"],
        is_causal=True,
    )
    return out.unsqueeze(0), None


if _transformers_available and AttentionInterface is not None:
    AttentionInterface.register(TEXT_VARLEN_ATTENTION, _text_varlen_attention)
    if Qwen3_5GatedDeltaNet is not None:
        logging.getLogger(Qwen3_5GatedDeltaNet.__module__).addFilter(
            lambda record: "fast path is not available" not in record.getMessage()
        )


def install_vision_varlen(vlm: nn.Module) -> None:
    """Patch Qwen3.5 vision blocks to use `varlen_attention` across packed image grids."""
    visual = getattr(getattr(vlm, "model", vlm), "visual", None)
    if visual is None:
        raise RuntimeError("install_vision_varlen: vision tower not found on VLM.")

    cu_cache: dict[str, Any] = {"host": None}

    def attn_forward(
        self: Any,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs: Any,
    ) -> Tensor:
        del max_seqlen, kwargs
        assert position_embeddings is not None
        seq_len = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        if cu_cache["host"] is not cu_seqlens:
            lens = cu_seqlens[1:] - cu_seqlens[:-1]
            dev = cu_seqlens.to(device=q.device, dtype=torch.int32)
            cu_cache.update(host=cu_seqlens, dev=dev, max=int(lens.max().item()))
        out = varlen_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            cu_cache["dev"],
            cu_cache["dev"],
            cu_cache["max"],
            cu_cache["max"],
        )
        return self.proj(out.reshape(seq_len, -1))

    for blk in visual.blocks:
        blk.attn.forward = types.MethodType(attn_forward, blk.attn)


def _packed_gdn_forward(
    attn: Any,
    hidden_states: Tensor,
    cu_seqlens_t: Tensor,
    cu_seqlens_cpu: Tensor | None = None,
) -> Tensor:
    """Run Qwen3.5 Gated-DeltaNet over packed segments without cross-sample state leakage."""
    use_fla = (
        FLA_RUNTIME_READY and hidden_states.is_cuda and hidden_states.dtype in (torch.float16, torch.bfloat16)
    )
    if not use_fla:
        bounds = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens_t.detach().cpu()).tolist()
        pieces: list[Tensor] = []
        for idx in range(len(bounds) - 1):
            start, end = int(bounds[idx]), int(bounds[idx + 1])
            if start < end:
                pieces.append(attn(hidden_states[:, start:end, :]))
        return torch.cat(pieces, dim=1) if pieces else hidden_states

    assert fla_causal_conv1d is not None
    assert fla_chunk_gated_delta_rule is not None
    assert fla_rms_norm_gated is not None

    batch_size, seq_len, _ = hidden_states.shape
    mixed_qkv = attn.in_proj_qkv(hidden_states)
    z = attn.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, attn.head_v_dim)
    b = attn.in_proj_b(hidden_states)
    a = attn.in_proj_a(hidden_states)

    mixed_qkv, _ = fla_causal_conv1d(
        x=mixed_qkv,
        weight=attn.conv1d.weight.squeeze(1),
        bias=attn.conv1d.bias,
        activation=attn.activation,
        cu_seqlens=cu_seqlens_t,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )

    query, key, value = torch.split(mixed_qkv, [attn.key_dim, attn.key_dim, attn.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, attn.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, attn.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, attn.head_v_dim)

    beta = b.sigmoid()
    g = -attn.A_log.float().exp() * F.softplus(a.float() + attn.dt_bias)
    rep = attn.num_v_heads // attn.num_k_heads
    if rep > 1:
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    core_attn_out, _ = fla_chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )

    core_attn_out = fla_rms_norm_gated(
        core_attn_out.reshape(-1, attn.head_v_dim),
        z.reshape(-1, attn.head_v_dim),
        attn.norm.weight,
        None,
        activation=attn.activation,
        eps=attn.layer_norm_epsilon,
    )
    return attn.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))


class _PackedQwen3_5DecoderLayer(Qwen3_5DecoderLayer):  # noqa: N801
    """`Qwen3_5DecoderLayer` forwarding `gdn_cu_seqlens` to `linear_attn`."""

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        cache_position: torch.LongTensor | None = None,
        gdn_cu_seqlens: Tensor | None = None,
        gdn_cu_seqlens_cpu: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Run one Qwen3.5 decoder block on packed variable-length sequences."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.block_type == "linear_attention":
            if gdn_cu_seqlens is None:
                raise ValueError("Packed GDN layer requires `gdn_cu_seqlens`.")
            hidden_states = _packed_gdn_forward(
                self.linear_attn, hidden_states, gdn_cu_seqlens, gdn_cu_seqlens_cpu
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


def install_packed_decoder_layers(text_model: nn.Module) -> None:
    """Swap every `Qwen3_5DecoderLayer` in `text_model` to `_PackedQwen3_5DecoderLayer`."""
    layers = getattr(text_model, "layers", [])
    for layer in layers:
        if type(layer) not in (Qwen3_5DecoderLayer, _PackedQwen3_5DecoderLayer):
            raise TypeError(f"Expected Qwen3_5DecoderLayer, got {type(layer).__name__}.")
        layer.__class__ = _PackedQwen3_5DecoderLayer


def _init_expert_linears(module: nn.Module, std: float) -> None:
    """Initialize linear weights in `module` from `N(0, std)` with zero biases."""
    for child in module.modules():
        if isinstance(child, nn.Linear):
            nn.init.normal_(child.weight, mean=0.0, std=std)
            if child.bias is not None:
                nn.init.zeros_(child.bias)


class ActionExpertMLP(nn.Module):
    """SwiGLU feed-forward network of an action-expert block."""

    def __init__(self, expert_hidden: int, expert_intermediate: int, hidden_act: str) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(expert_hidden, expert_intermediate, bias=False)
        self.up_proj = nn.Linear(expert_hidden, expert_intermediate, bias=False)
        self.down_proj = nn.Linear(expert_intermediate, expert_hidden, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x: Tensor) -> Tensor:
        """Apply gated SwiGLU projection."""
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class ActionExpertSelfAttention(nn.Module):
    """Self-attention projections with QK RMSNorm for an action-expert block."""

    def __init__(self, vlm_text_config: Any, expert_hidden: int, num_heads: int) -> None:
        super().__init__()
        self.head_dim = expert_hidden // num_heads
        self.n_q_heads = num_heads
        self.n_kv_heads = num_heads
        eps = vlm_text_config.rms_norm_eps

        self.q_proj = nn.Linear(expert_hidden, expert_hidden, bias=False)
        self.k_proj = nn.Linear(expert_hidden, expert_hidden, bias=False)
        self.v_proj = nn.Linear(expert_hidden, expert_hidden, bias=False)
        self.o_proj = nn.Linear(expert_hidden, expert_hidden, bias=False)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=eps)


class ActionExpertCrossAttention(nn.Module):
    """Cross-attention projections from expert hidden states to final-layer VLM tokens."""

    def __init__(self, vlm_text_config: Any, expert_hidden: int, num_heads: int) -> None:
        super().__init__()
        self.head_dim = expert_hidden // num_heads
        self.n_q_heads = num_heads
        self.n_kv_heads = num_heads
        eps = vlm_text_config.rms_norm_eps
        vlm_hidden = vlm_text_config.hidden_size

        self.q_proj = nn.Linear(expert_hidden, expert_hidden, bias=False)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=eps)
        self.k_proj = nn.Linear(vlm_hidden, expert_hidden, bias=False)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=eps)
        self.v_proj = nn.Linear(vlm_hidden, expert_hidden, bias=False)
        self.o_proj = nn.Linear(expert_hidden, expert_hidden, bias=False)


def _rope1(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embeddings `(cos, sin)` to a single `[..., M, H, D]` tensor."""
    cos_u, sin_u = cos.unsqueeze(-2), sin.unsqueeze(-2)
    rotary_dim = cos_u.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_embed = (x_rot * cos_u) + (rotate_half(x_rot) * sin_u)
    return torch.cat([x_embed, x_pass], dim=-1)


def _cached_cross_attn(
    c_attn: ActionExpertCrossAttention,
    q_ca_hidden: Tensor,
    cos_ca: Tensor,
    sin_ca: Tensor,
    k_ca: Tensor,
    v_ca: Tensor,
    cu_q: Tensor,
    cu_k: Tensor,
    head_dim: int,
    n_rows: int,
) -> Tensor:
    """Evaluate single-sample cross-attention against precomputed VLM source `k_ca`/`v_ca`."""
    q_ca = c_attn.q_norm(c_attn.q_proj(q_ca_hidden).view(n_rows, c_attn.n_q_heads, head_dim))
    q_ca = _rope1(q_ca, cos_ca, sin_ca)
    y_ca = varlen_attention(q_ca, k_ca, v_ca, cu_q, cu_k, n_rows, k_ca.shape[0]).view(n_rows, -1)
    return c_attn.o_proj(y_ca)


class _RegisterAttentionIndex(NamedTuple):
    """Cached gather and `cu_seqlens` indices for training-time register-memory self-attention."""

    kv_idx: Tensor
    cu_q: Tensor
    cu_kv: Tensor
    max_q: int
    max_kv: int


class ActionExpertLayer(nn.Module):
    """One DiT block of the REKI action expert: self-attention, cross-attention, SwiGLU MLP."""

    def __init__(
        self, vlm_text_config: Any, expert_hidden: int, expert_intermediate: int, num_heads: int
    ) -> None:
        super().__init__()
        eps = vlm_text_config.rms_norm_eps
        self.self_attn = ActionExpertSelfAttention(vlm_text_config, expert_hidden, num_heads)
        self.cross_attn = ActionExpertCrossAttention(vlm_text_config, expert_hidden, num_heads)
        self.mlp = ActionExpertMLP(expert_hidden, expert_intermediate, vlm_text_config.hidden_act)
        _init_expert_linears(self.self_attn, vlm_text_config.initializer_range)
        _init_expert_linears(self.cross_attn, vlm_text_config.initializer_range)
        _init_expert_linears(self.mlp, vlm_text_config.initializer_range)
        self.input_layernorm: nn.Module = Qwen3_5RMSNorm(expert_hidden, eps=eps)
        self.cross_attn_layernorm: nn.Module = Qwen3_5RMSNorm(expert_hidden, eps=eps)
        self.post_attention_layernorm: nn.Module = Qwen3_5RMSNorm(expert_hidden, eps=eps)

    def forward(self, hidden: Tensor, *, mode: str = "train", **kwargs: Any) -> Any:
        """Execute one DiT expert block so FSDP2 forward hooks unshard/reshard cleanly."""
        if mode == "train":
            return self._forward_train(
                hidden,
                adarms_cond=kwargs["adarms_cond"],
                is_register=kwargs["is_register"],
                sa_cos=kwargs["sa_cos"],
                sa_sin=kwargs["sa_sin"],
                reg_attn=kwargs["reg_attn"],
                src=kwargs["src"],
                cu_q_ca=kwargs["cu_q_ca"],
                cu_src=kwargs["cu_src"],
                max_q_ca=kwargs["max_q_ca"],
                max_src=kwargs["max_src"],
                a_cos=kwargs["a_cos"],
                a_sin=kwargs["a_sin"],
                s_cos=kwargs["s_cos"],
                s_sin=kwargs["s_sin"],
            )
        if mode == "build_ca_kv":
            return self._forward_build_ca_kv(hidden, kwargs["s_cos"], kwargs["s_sin"])
        if mode == "modulations":
            return self._forward_modulations(hidden)
        if mode == "denoise_first":
            return self._forward_denoise_first(
                hidden,
                mod_triple=kwargs["mod_triple"],
                is_register=kwargs["is_register"],
                n_reg=kwargs["n_reg"],
                n_act=kwargs["n_act"],
                n_mem=kwargs["n_mem"],
                cos=kwargs["cos"],
                sin=kwargs["sin"],
                cos_ca=kwargs["cos_ca"],
                sin_ca=kwargs["sin_ca"],
                prev_rot_layer=kwargs["prev_rot_layer"],
                prev_v_layer=kwargs["prev_v_layer"],
                cu_q=kwargs["cu_q"],
                cu_kv=kwargs["cu_kv"],
                cu_rows=kwargs["cu_rows"],
                cu_src=kwargs["cu_src"],
                k_ca=kwargs["k_ca"],
                v_ca=kwargs["v_ca"],
            )
        if mode == "denoise_step":
            return self._forward_denoise_step(
                hidden,
                mod_triple=kwargs["mod_triple"],
                a_cos=kwargs["a_cos"],
                a_sin=kwargs["a_sin"],
                cos_ca=kwargs["cos_ca"],
                sin_ca=kwargs["sin_ca"],
                mem_k=kwargs["mem_k"],
                mem_v=kwargs["mem_v"],
                cu_a=kwargs["cu_a"],
                cu_kv=kwargs["cu_kv"],
                cu_src=kwargs["cu_src"],
                k_ca=kwargs["k_ca"],
                v_ca=kwargs["v_ca"],
            )
        raise ValueError(f"Unknown ActionExpertLayer forward mode: {mode!r}.")

    def _forward_train(
        self,
        hidden: Tensor,
        *,
        adarms_cond: Tensor,
        is_register: Tensor,
        sa_cos: Tensor,
        sa_sin: Tensor,
        reg_attn: _RegisterAttentionIndex,
        src: Tensor,
        cu_q_ca: Tensor,
        cu_src: Tensor,
        max_q_ca: int,
        max_src: int,
        a_cos: Tensor,
        a_sin: Tensor,
        s_cos: Tensor,
        s_sin: Tensor,
    ) -> Tensor:
        total_rows = hidden.shape[0]
        e_attn = self.self_attn
        head_dim = e_attn.head_dim

        e_norm, e_gate = cast(RegisterAdaRMSNorm, self.input_layernorm)(
            hidden, cond=adarms_cond, is_register=is_register
        )
        q_e = e_attn.q_norm(e_attn.q_proj(e_norm).view(total_rows, e_attn.n_q_heads, head_dim))
        k_e = e_attn.k_norm(e_attn.k_proj(e_norm).view(total_rows, e_attn.n_kv_heads, head_dim))
        v_e = e_attn.v_proj(e_norm).view(total_rows, e_attn.n_kv_heads, head_dim)
        q_e, k_e = apply_rotary_pos_emb(q_e, k_e, sa_cos, sa_sin, unsqueeze_dim=1)
        idx, cu_q, cu_kv, max_q_seg, max_kv = reg_attn
        y_sa = varlen_attention(q_e, k_e[idx], v_e[idx], cu_q, cu_kv, max_q_seg, max_kv)
        out_sa = e_attn.o_proj(y_sa.reshape(total_rows, -1))
        h = gated_residual(hidden, out_sa, e_gate)

        ca_norm, ca_gate = cast(RegisterAdaRMSNorm, self.cross_attn_layernorm)(
            h, cond=adarms_cond, is_register=is_register
        )
        c_attn = self.cross_attn
        q_ca = c_attn.q_norm(c_attn.q_proj(ca_norm).view(total_rows, c_attn.n_q_heads, head_dim))
        q_ca, _ = apply_rotary_pos_emb(q_ca, torch.empty_like(q_ca[:, :1]), a_cos, a_sin, unsqueeze_dim=1)
        src_rows = src.shape[0]
        k_ca = c_attn.k_norm(c_attn.k_proj(src).view(src_rows, c_attn.n_kv_heads, head_dim))
        _, k_ca = apply_rotary_pos_emb(torch.empty_like(k_ca[:, :1]), k_ca, s_cos, s_sin, unsqueeze_dim=1)
        v_ca = c_attn.v_proj(src).view(src_rows, c_attn.n_kv_heads, head_dim)
        y_ca = varlen_attention(q_ca, k_ca, v_ca, cu_q_ca, cu_src, max_q_ca, max_src).view(total_rows, -1)
        h = gated_residual(h, c_attn.o_proj(y_ca), ca_gate)

        h_norm2, gate2 = cast(RegisterAdaRMSNorm, self.post_attention_layernorm)(
            h, cond=adarms_cond, is_register=is_register
        )
        return gated_residual(h, self.mlp(h_norm2), gate2)

    def _forward_build_ca_kv(self, src: Tensor, s_cos: Tensor, s_sin: Tensor) -> tuple[Tensor, Tensor]:
        c_attn = self.cross_attn
        src_len = src.shape[0]
        head_dim = c_attn.head_dim
        k_ca = c_attn.k_norm(c_attn.k_proj(src).view(src_len, c_attn.n_kv_heads, head_dim))
        k_ca = _rope1(k_ca, s_cos, s_sin)
        v_ca = c_attn.v_proj(src).view(src_len, c_attn.n_kv_heads, head_dim)
        return k_ca, v_ca

    def _forward_modulations(self, cond: Tensor) -> Tensor:
        parts = [
            cast(RegisterAdaRMSNorm, norm).dense(cond)
            for norm in (self.input_layernorm, self.cross_attn_layernorm, self.post_attention_layernorm)
            if cast(RegisterAdaRMSNorm, norm).dense is not None
        ]
        return torch.cat(parts, dim=-1)

    def _forward_denoise_first(
        self,
        hidden: Tensor,
        *,
        mod_triple: tuple[Tensor, Tensor, Tensor],
        is_register: Tensor,
        n_reg: int,
        n_act: int,
        n_mem: int,
        cos: Tensor,
        sin: Tensor,
        cos_ca: Tensor,
        sin_ca: Tensor,
        prev_rot_layer: Tensor,
        prev_v_layer: Tensor,
        cu_q: Tensor,
        cu_kv: Tensor,
        cu_rows: Tensor,
        cu_src: Tensor,
        k_ca: Tensor,
        v_ca: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        n_rows = n_reg + n_act
        e_attn = self.self_attn
        head_dim = e_attn.head_dim
        mod_sa, mod_ca, mod_mlp = mod_triple
        e_norm, e_gate = modulated_norm(
            cast(PiGemmaRMSNorm, self.input_layernorm), hidden, mod_sa, is_register
        )
        q = e_attn.q_norm(e_attn.q_proj(e_norm).view(n_rows, e_attn.n_q_heads, head_dim))
        k = e_attn.k_norm(e_attn.k_proj(e_norm).view(n_rows, e_attn.n_kv_heads, head_dim))
        v = e_attn.v_proj(e_norm).view(n_rows, e_attn.n_kv_heads, head_dim)
        cur_k_i, cur_v_i = k[:n_reg], v[:n_reg]
        q, k_rot = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        mem_k = torch.cat([prev_rot_layer, k_rot[:n_reg]], dim=0)
        mem_v = torch.cat([prev_v_layer, v[:n_reg]], dim=0)

        y_sa = varlen_attention(
            q,
            torch.cat([mem_k, mem_k, k_rot[n_reg:]], dim=0),
            torch.cat([mem_v, mem_v, v[n_reg:]], dim=0),
            cu_q,
            cu_kv,
            max(n_reg, n_act),
            n_mem + n_act,
        ).view(n_rows, -1)
        h = gated_residual(hidden, e_attn.o_proj(y_sa), e_gate)

        ca_norm, ca_gate = modulated_norm(
            cast(PiGemmaRMSNorm, self.cross_attn_layernorm), h, mod_ca, is_register
        )
        out_ca = _cached_cross_attn(
            self.cross_attn, ca_norm, cos_ca, sin_ca, k_ca, v_ca, cu_rows, cu_src, head_dim, n_rows
        )
        h = gated_residual(h, out_ca, ca_gate)

        h_norm2, gate2 = modulated_norm(
            cast(PiGemmaRMSNorm, self.post_attention_layernorm), h, mod_mlp, is_register
        )
        next_hidden = gated_residual(h, self.mlp(h_norm2), gate2)
        return next_hidden, cur_k_i, cur_v_i, mem_k, mem_v

    def _forward_denoise_step(
        self,
        action_hidden: Tensor,
        *,
        mod_triple: tuple[Tensor, Tensor, Tensor],
        a_cos: Tensor,
        a_sin: Tensor,
        cos_ca: Tensor,
        sin_ca: Tensor,
        mem_k: Tensor,
        mem_v: Tensor,
        cu_a: Tensor,
        cu_kv: Tensor,
        cu_src: Tensor,
        k_ca: Tensor,
        v_ca: Tensor,
    ) -> Tensor:
        cs = action_hidden.shape[0]
        e_attn = self.self_attn
        head_dim = e_attn.head_dim
        mod_sa, mod_ca, mod_mlp = mod_triple
        a_norm, a_gate = modulated_norm(cast(PiGemmaRMSNorm, self.input_layernorm), action_hidden, mod_sa)
        qa = e_attn.q_norm(e_attn.q_proj(a_norm).view(cs, e_attn.n_q_heads, head_dim))
        ka = e_attn.k_norm(e_attn.k_proj(a_norm).view(cs, e_attn.n_kv_heads, head_dim))
        va = e_attn.v_proj(a_norm).view(cs, e_attn.n_kv_heads, head_dim)
        qa, ka = apply_rotary_pos_emb(qa, ka, a_cos, a_sin, unsqueeze_dim=1)

        y_sa = (
            varlen_attention(
                qa,
                torch.cat([mem_k, ka], dim=0),
                torch.cat([mem_v, va], dim=0),
                cu_a,
                cu_kv,
                cs,
                mem_k.shape[0] + cs,
            )
            .to(action_hidden.dtype)
            .view(cs, -1)
        )
        h = gated_residual(action_hidden, e_attn.o_proj(y_sa), a_gate)

        ca_norm, ca_gate = modulated_norm(cast(PiGemmaRMSNorm, self.cross_attn_layernorm), h, mod_ca)
        out_ca = _cached_cross_attn(
            self.cross_attn, ca_norm, cos_ca, sin_ca, k_ca, v_ca, cu_a, cu_src, head_dim, cs
        )
        h = gated_residual(h, out_ca, ca_gate)

        h_norm2, gate2 = modulated_norm(cast(PiGemmaRMSNorm, self.post_attention_layernorm), h, mod_mlp)
        return gated_residual(h, self.mlp(h_norm2), gate2)


class Qwen3_5ActionExpert(nn.Module):  # noqa: N801
    """Stack of `ActionExpertLayer` blocks with a learnable per-frame register bank."""

    def __init__(
        self,
        vlm_text_config: Any,
        expert_hidden: int,
        expert_intermediate: int,
        num_layers: int,
        num_heads: int,
        num_registers: int,
    ) -> None:
        super().__init__()
        if num_registers <= 0:
            raise ValueError(f"num_registers must be > 0, got {num_registers}.")
        self.registers = nn.Parameter(torch.empty(num_registers, expert_hidden))
        nn.init.trunc_normal_(self.registers, std=0.02)
        self.layers = nn.ModuleList(
            [
                ActionExpertLayer(vlm_text_config, expert_hidden, expert_intermediate, num_heads)
                for _ in range(num_layers)
            ]
        )
        self.norm: nn.Module = Qwen3_5RMSNorm(expert_hidden, eps=vlm_text_config.rms_norm_eps)


ExpertModulation = tuple[list[tuple[Tensor, Tensor, Tensor]], Tensor]


class CrossAttnCache:
    """Per-chunk conditioning stash holding the VLM final hidden states and precomputed CA K/V."""

    def __init__(self) -> None:
        self.expert_start: int | None = None
        self.vlm_out: Tensor | None = None
        self.vlm_position_ids: Tensor | None = None
        self.ca_src: Tensor | None = None
        self.ca_src_pos: Tensor | None = None
        self.ca_cu: Tensor | None = None
        self.ca_start: Tensor | None = None
        self.cross_attn_kv: list[tuple[Tensor, Tensor]] | None = None
        self.register_step: dict[str, Any] | None = None


class _CrossAttnIndex(NamedTuple):
    """Cached gather indices and MRoPE embeddings for training-time VLM cross-attention."""

    flat_idx: Tensor
    src_counts: Tensor
    cu_src: Tensor
    max_src: int
    src_pe: tuple[Tensor, Tensor]


@dataclass
class ExpertForwardState:
    """Per-forward transient state shared between `Qwen3_5VLMWithExpert` and `RekiFlowModel`."""

    position_ids: Tensor | None = None
    expert_starts: list[int] | None = None
    flow_draws: int = 1
    cs_per_sample: Tensor | None = None
    expert_is_register: Tensor | None = None
    expert_user_mask: Tensor | None = None
    expert_frame_pos: Tensor | None = None
    reg_kv_flat_idx: Tensor | None = None
    reg_kv_counts: Tensor | None = None
    register_attention: _RegisterAttentionIndex | None = None
    cross_attn: _CrossAttnIndex | None = None


def _host_copies(tensors: list[Tensor | None]) -> list[Tensor | None]:
    """Copy a list of small integer device tensors to CPU in a single host transfer."""
    present = [t for t in tensors if t is not None]
    if not present:
        return list(tensors)
    flat = torch.cat([t.reshape(-1).to(present[0].dtype) for t in present]).cpu()
    parts = iter(flat.split([t.numel() for t in present]))
    return [None if t is None else next(parts).view(t.shape).to(t.dtype) for t in tensors]


class Qwen3_5ExpertInference:  # noqa: N801
    """Inference mixin implementing cached VLM cross-attention and register-memory Euler steps."""

    if TYPE_CHECKING:
        vlm: PreTrainedModel
        action_expert: Qwen3_5ActionExpert
        num_registers: int

        @property
        def text_backbone(self) -> Any: ...

        def expert_layer(self, layer_idx: int) -> ActionExpertLayer: ...

    def _expert_pe_rows(self, start: Tensor, n_rows: int, ref: Tensor) -> tuple[Tensor, Tensor]:
        """Compute 1D MRoPE `(cos, sin)` `[n_rows, rotary_dim]` continuing from `start`."""
        positions = start + torch.arange(n_rows, device=ref.device, dtype=torch.long)
        mrope_positions = positions.view(1, -1).unsqueeze(0).expand(3, -1, -1)
        cos, sin = self.text_backbone.rotary_emb(ref, mrope_positions)
        return cos.squeeze(0), sin.squeeze(0)

    def _register_sa_pe_rows(self, frame_idx: Tensor, slot_idx: Tensor, ref: Tensor) -> tuple[Tensor, Tensor]:
        """Compute 2D `(frame, slot, slot)` MRoPE `(cos, sin)` for register-memory self-attention."""
        mrope = torch.stack([frame_idx, slot_idx, slot_idx], dim=0).unsqueeze(1).long()
        cos, sin = self.text_backbone.rotary_emb(ref, mrope)
        return cos.squeeze(0), sin.squeeze(0)

    def gather_cross_attn_source(self, past: CrossAttnCache, bucket: int) -> None:
        """Bucket-pad the VLM final hidden states on `past` for static-shape expert cross-attention."""
        vlm_out = past.vlm_out
        pos_ids = past.vlm_position_ids
        assert vlm_out is not None and pos_ids is not None and past.expert_start is not None
        vlm_flat = vlm_out.reshape(-1, vlm_out.shape[-1])
        src_len = vlm_flat.shape[0]
        idx = F.pad(torch.arange(src_len, device=vlm_flat.device), (0, -src_len % bucket))
        past.ca_src = vlm_flat[idx]
        past.ca_src_pos = pos_ids[:, idx].unsqueeze(1)
        past.ca_cu = cu_single(src_len, vlm_flat.device)
        past.ca_start = torch.full((1,), past.expert_start, dtype=torch.long, device=vlm_flat.device)

    def _build_cross_attn_kv(self, past: CrossAttnCache) -> list[tuple[Tensor, Tensor]]:
        """Project and rotate per-layer cross-attention keys and values once per chunk."""
        src, src_pos = past.ca_src, past.ca_src_pos
        assert src is not None and src_pos is not None
        s_cos, s_sin = self.text_backbone.rotary_emb(src, src_pos)
        s_cos, s_sin = s_cos.squeeze(0), s_sin.squeeze(0)
        src_kv: list[tuple[Tensor, Tensor]] = [
            self.expert_layer(layer_idx)(src, mode="build_ca_kv", s_cos=s_cos, s_sin=s_sin)
            for layer_idx in range(len(self.action_expert.layers))
        ]
        past.cross_attn_kv = src_kv
        return src_kv

    def register_prepare(self, past: CrossAttnCache, reg_cache: RegisterCache, n_act: int) -> None:
        """Precompute τ-invariant cross-attention K/V, RoPE tables, and `cu_seqlens` for one chunk."""
        past.cross_attn_kv = None
        past.register_step = None
        self._build_cross_attn_kv(past)
        n_reg = self.num_registers
        ref = self.action_expert.registers.to(dtype=self.vlm.dtype)
        device = ref.device
        n_valid = reg_cache.n_valid.to(device=device, dtype=torch.long)
        buf_rows = reg_cache.k.shape[1]
        n_rows = n_reg + n_act
        sa_cos, sa_sin = self._register_sa_pe_rows(
            n_valid.expand(n_rows), torch.arange(n_rows, device=device), ref
        )
        assert past.ca_start is not None and past.ca_cu is not None
        ca_cos, ca_sin = self._expert_pe_rows(past.ca_start, n_rows, ref)
        rows = torch.arange(buf_rows, device=device)
        prev_pe = self._register_sa_pe_rows(
            (rows // n_reg - (reg_cache.capacity - n_valid)).clamp_min(0), rows % n_reg, ref
        )
        n_mem_prev = (n_valid * n_reg).to(torch.int32)
        even = torch.arange(4, device=device) % 2 == 0
        cu_first_kv = cu_seqlens_from([buf_rows, n_reg, buf_rows, n_reg + n_act], device)[1:] - (
            even * n_mem_prev
        )
        past.register_step = {
            "first_sa_pe": (sa_cos, sa_sin),
            "first_ca_pe": (ca_cos, ca_sin),
            "prev_pe": prev_pe,
            "sa_pe": (sa_cos[n_reg:], sa_sin[n_reg:]),
            "ca_pe": (ca_cos[n_reg:], ca_sin[n_reg:]),
            "cu_first_q": cu_seqlens_from([n_reg, 0, n_act], device),
            "cu_first_kv": cu_first_kv,
            "cu_rows": cu_single(n_rows, device),
            "cu_act": cu_single(n_act, device),
            "cu_kv": cu_first_kv[2:] - (buf_rows + n_reg),
            "cu_src": past.ca_cu,
            "mem_kv": None,
        }

    def _modulation_norms(self) -> list[RegisterAdaRMSNorm]:
        """Return all expert `RegisterAdaRMSNorm` layers in deterministic modulation order."""
        norms: list[RegisterAdaRMSNorm] = [
            cast(RegisterAdaRMSNorm, norm)
            for layer in self.action_expert.layers
            for norm in (
                layer.input_layernorm,
                layer.cross_attn_layernorm,
                layer.post_attention_layernorm,
            )
        ]
        norms.append(cast(RegisterAdaRMSNorm, self.action_expert.norm))
        return norms

    def expert_modulations(self, cond: Tensor) -> Tensor:
        """Compute concatenated AdaRMS modulations `[num_steps, sum(3 * hidden)]` for all steps."""
        parts = [
            self.expert_layer(layer_idx)(cond, mode="modulations")
            for layer_idx in range(len(self.action_expert.layers))
        ]
        final_norm = cast(RegisterAdaRMSNorm, self.action_expert.norm)
        if final_norm.dense is not None:
            parts.append(final_norm.dense(cond))
        return torch.cat(parts, -1)

    def split_modulation(self, row: Tensor) -> ExpertModulation:
        """Split a single Euler step's modulation row into per-layer `(SA, CA, MLP)` + final norm."""
        widths = [norm.dense.out_features for norm in self._modulation_norms() if norm.dense is not None]
        parts = row.split(widths, -1)
        per_layer = [(parts[idx], parts[idx + 1], parts[idx + 2]) for idx in range(0, len(parts) - 1, 3)]
        return per_layer, parts[-1]

    def denoise_first_step_register(
        self,
        expert_hidden: Tensor,
        past: CrossAttnCache,
        mods: ExpertModulation,
        prev_k: Tensor,
        prev_v: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, list[tuple[Tensor, Tensor]]]:
        """Run Euler step 1 jointly over `[R registers || chunk_size actions]`, producing register K/V."""
        src_kv, step = past.cross_attn_kv, past.register_step
        assert src_kv is not None and step is not None
        n_reg = self.num_registers
        n_act = expert_hidden.shape[0]
        n_rows = n_reg + n_act
        hidden = torch.cat([self.action_expert.registers.to(expert_hidden.dtype), expert_hidden], dim=0)
        is_register = torch.arange(n_rows, device=hidden.device) < n_reg
        cos, sin = step["first_sa_pe"]
        cos_ca, sin_ca = step["first_ca_pe"]
        cu_q, cu_kv, cu_rows, cu_src = (
            step["cu_first_q"],
            step["cu_first_kv"],
            step["cu_rows"],
            step["cu_src"],
        )
        prev_rot = _rope1(prev_k, *step["prev_pe"]) if prev_k.shape[1] > 0 else prev_k
        n_mem = prev_k.shape[1] + n_reg

        cur_k: list[Tensor] = []
        cur_v: list[Tensor] = []
        mem_kv: list[tuple[Tensor, Tensor]] = []
        for layer_idx in range(len(self.action_expert.layers)):
            k_ca, v_ca = src_kv[layer_idx]
            hidden, cur_k_i, cur_v_i, mem_k, mem_v = self.expert_layer(layer_idx)(
                hidden,
                mode="denoise_first",
                mod_triple=mods[0][layer_idx],
                is_register=is_register,
                n_reg=n_reg,
                n_act=n_act,
                n_mem=n_mem,
                cos=cos,
                sin=sin,
                cos_ca=cos_ca,
                sin_ca=sin_ca,
                prev_rot_layer=prev_rot[layer_idx],
                prev_v_layer=prev_v[layer_idx],
                cu_q=cu_q,
                cu_kv=cu_kv,
                cu_rows=cu_rows,
                cu_src=cu_src,
                k_ca=k_ca,
                v_ca=v_ca,
            )
            cur_k.append(cur_k_i)
            cur_v.append(cur_v_i)
            mem_kv.append((mem_k, mem_v))

        final_norm = cast(PiGemmaRMSNorm, self.action_expert.norm)
        out, _ = modulated_norm(final_norm, hidden[n_reg:], mods[1])
        return out, torch.stack(cur_k), torch.stack(cur_v), mem_kv

    def denoise_forward_register(
        self, expert_hidden: Tensor, past: CrossAttnCache, mods: ExpertModulation
    ) -> Tensor:
        """Run Euler steps `2..N` on action rows attending cached register memory + own actions."""
        src_kv, step = past.cross_attn_kv, past.register_step
        assert src_kv is not None and step is not None
        a_cos, a_sin = step["sa_pe"]
        cos_ca, sin_ca = step["ca_pe"]
        cu_a, cu_kv, cu_src = step["cu_act"], step["cu_kv"], step["cu_src"]

        action_hidden = expert_hidden
        for layer_idx in range(len(self.action_expert.layers)):
            mem_k, mem_v = step["mem_kv"][layer_idx]
            k_ca, v_ca = src_kv[layer_idx]
            action_hidden = self.expert_layer(layer_idx)(
                action_hidden,
                mode="denoise_step",
                mod_triple=mods[0][layer_idx],
                a_cos=a_cos,
                a_sin=a_sin,
                cos_ca=cos_ca,
                sin_ca=sin_ca,
                mem_k=mem_k,
                mem_v=mem_v,
                cu_a=cu_a,
                cu_kv=cu_kv,
                cu_src=cu_src,
                k_ca=k_ca,
                v_ca=v_ca,
            )

        final_norm = cast(PiGemmaRMSNorm, self.action_expert.norm)
        return modulated_norm(final_norm, action_hidden, mods[1])[0]


class Qwen3_5VLMWithExpert(Qwen3_5ExpertInference, nn.Module):  # noqa: N801
    """Combined Qwen3.5 VLM, DiT action expert, and per-embodiment proprioceptive state MLPs."""

    def __init__(
        self,
        *,
        vlm: PreTrainedModel,
        action_expert: Qwen3_5ActionExpert,
        train_vision_blocks: int = -1,
        train_expert_only: bool = False,
        adarms_cond_dim: int,
        action_expert_num_registers: int,
    ) -> None:
        super().__init__()
        self.train_vision_blocks = train_vision_blocks
        self.train_expert_only = train_expert_only
        self.num_registers = action_expert_num_registers

        self.vlm = vlm
        install_packed_decoder_layers(self.text_backbone)
        self.action_expert = action_expert
        self.state_mlps: nn.ModuleDict | None = None

        self._replace_expert_norms(adarms_cond_dim)
        self._set_requires_grad()
        self.fwd = ExpertForwardState()
        self._gradient_checkpointing = False

    @property
    def gradient_checkpointing(self) -> bool:
        """Whether activation checkpointing is enabled on the VLM and expert blocks."""
        return self._gradient_checkpointing

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value: bool) -> None:
        self._gradient_checkpointing = value
        backbone: Any = self.text_backbone
        if value:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            backbone.gradient_checkpointing_disable()

    @classmethod
    def build(
        cls,
        *,
        model_id: str,
        vlm_revision: str | None = None,
        vlm_config_dict: dict[str, Any] | None = None,
        dtype: torch.dtype = torch.bfloat16,
        action_expert_hidden_size: int,
        action_expert_intermediate_size: int,
        action_expert_num_layers: int,
        action_expert_num_heads: int,
        train_vision_blocks: int = -1,
        train_expert_only: bool = False,
        adarms_cond_dim: int,
        action_expert_num_registers: int,
        load_vlm_weights: bool = True,
        skip_vlm_init: bool = False,
    ) -> Qwen3_5VLMWithExpert:
        """Instantiate the Qwen3.5 VLM (from pretrained weights or config) and fresh action expert."""
        require_package("transformers", extra="reki")
        attn_implementation = {"text_config": TEXT_VARLEN_ATTENTION, "vision_config": "sdpa"}

        if skip_vlm_init:
            hf_cfg = (
                Qwen3_5Config.from_dict(vlm_config_dict)
                if vlm_config_dict is not None
                else AutoConfig.from_pretrained(model_id, revision=vlm_revision)
            )
            with no_init_weights():
                vlm = AutoModelForImageTextToText.from_config(
                    hf_cfg, dtype=dtype, attn_implementation=attn_implementation
                )
            vlm.tie_weights()
            fold_patch_weights = False
        elif load_vlm_weights:
            vlm = AutoModelForImageTextToText.from_pretrained(
                model_id,
                revision=vlm_revision,
                dtype=dtype,
                attn_implementation=attn_implementation,
                use_kernels=False,
            )
            fold_patch_weights = True
        else:
            hf_cfg = (
                Qwen3_5Config.from_dict(vlm_config_dict)
                if vlm_config_dict is not None
                else AutoConfig.from_pretrained(model_id, revision=vlm_revision)
            )
            vlm = AutoModelForImageTextToText.from_config(
                hf_cfg, dtype=dtype, attn_implementation=attn_implementation
            )
            fold_patch_weights = True

        vlm = cast(PreTrainedModel, vlm)
        linearize_vision_patch_embed(vlm, fold_weights=fold_patch_weights)
        install_vision_varlen(vlm)

        tc = vlm.config.text_config
        rope_params = getattr(tc, "rope_parameters", None) or {}
        partial = rope_params.get("partial_rotary_factor") or getattr(tc, "partial_rotary_factor", None)
        rotary_dim = int(tc.head_dim * (partial if partial is not None else 1.0))
        expert_head_dim = action_expert_hidden_size // action_expert_num_heads
        if expert_head_dim < rotary_dim:
            raise ValueError(
                f"Action expert head_dim ({expert_head_dim}) is smaller than VLM rotary_dim ({rotary_dim})."
            )

        action_expert = Qwen3_5ActionExpert(
            tc,
            expert_hidden=action_expert_hidden_size,
            expert_intermediate=action_expert_intermediate_size,
            num_layers=action_expert_num_layers,
            num_heads=action_expert_num_heads,
            num_registers=action_expert_num_registers,
        ).to(device=vlm.device, dtype=dtype)

        return cls(
            vlm=vlm,
            action_expert=action_expert,
            train_vision_blocks=train_vision_blocks,
            train_expert_only=train_expert_only,
            adarms_cond_dim=adarms_cond_dim,
            action_expert_num_registers=action_expert_num_registers,
        )

    @property
    def image_encoder(self) -> Any:
        """Vision tower submodule (`vlm.model.visual`)."""
        return self.vlm.model.visual

    @property
    def text_backbone(self) -> Any:
        """Language decoder submodule (`vlm.model.language_model`)."""
        return self.vlm.model.language_model

    @property
    def mm_model(self) -> Any:
        """Multimodal wrapper (`vlm.model`)."""
        return self.vlm.model

    def expert_layer(self, layer_idx: int) -> ActionExpertLayer:
        """Return block `layer_idx` of the action expert."""
        return cast(ActionExpertLayer, self.action_expert.layers[layer_idx])

    def embed_language_tokens(self, tokens: Tensor) -> Tensor:
        """Embed token IDs through the VLM's input token embedding table."""
        return cast(Tensor, self.text_backbone.embed_tokens(tokens))

    def init_state_mlps(self, embodiments: dict[str, int], hidden: int) -> None:
        """Initialize the per-embodiment `Linear -> GELU` proprioceptive MLP banks."""
        self.state_mlps = nn.ModuleDict(
            {name: nn.Sequential(nn.Linear(dim, hidden), nn.GELU()) for name, dim in embodiments.items()}
        )
        ref = next(self.parameters())
        self.state_mlps.to(device=ref.device, dtype=ref.dtype)

    def _replace_expert_norms(self, adarms_cond_dim: int) -> None:
        """Swap plain RMSNorms on the expert blocks for zero-initialized `RegisterAdaRMSNorm`s."""
        first_layer = self.expert_layer(0)
        hidden = int(cast(Any, first_layer.input_layernorm).weight.shape[0])
        eps = self.vlm.config.text_config.rms_norm_eps
        ref_param = next(self.action_expert.parameters())
        device, dtype = ref_param.device, ref_param.dtype

        def _make_adarms() -> RegisterAdaRMSNorm:
            norm = RegisterAdaRMSNorm(hidden, eps=eps, cond_dim=adarms_cond_dim).to(
                device=device, dtype=dtype
            )
            assert norm.dense is not None
            nn.init.zeros_(norm.dense.bias)
            return norm

        for layer in self.action_expert.layers:
            e_layer = cast(ActionExpertLayer, layer)
            e_layer.input_layernorm = _make_adarms()
            e_layer.cross_attn_layernorm = _make_adarms()
            e_layer.post_attention_layernorm = _make_adarms()
        self.action_expert.norm = _make_adarms()

    def _set_requires_grad(self) -> None:
        """Configure trainable vs frozen parameters on the vision tower and VLM backbone."""
        if self.train_vision_blocks >= 0:
            for param in self.image_encoder.parameters():
                param.requires_grad = False
            n_blocks = self.train_vision_blocks
            if n_blocks > 0:
                blocks: nn.ModuleList = self.image_encoder.blocks
                merger: nn.Module = self.image_encoder.merger
                for mod in [*blocks[-n_blocks:], merger]:
                    for param in mod.parameters():
                        param.requires_grad = True
        if self.train_expert_only:
            for param in self.vlm.parameters():
                param.requires_grad = False

    def embed_vlm_inputs(
        self,
        input_ids: Tensor,
        vision_inputs: list[dict[str, Any]],
        seq_lens: Tensor | None = None,
    ) -> Tensor:
        """Embed text tokens, scatter vision features, and initialize `self.fwd` MRoPE positions."""
        lang_emb = self.embed_language_tokens(input_ids)
        device = lang_emb.device
        dtype = lang_emb.dtype

        if seq_lens is None:
            prefix = lang_emb.unsqueeze(0) if lang_emb.ndim == 2 else lang_emb
            ids_2d = input_ids if input_ids.ndim == 2 else input_ids.unsqueeze(0)
            self._embed_single_sample_state(ids_2d, prefix, vision_inputs, device, dtype)
            return prefix

        return self._embed_packed(input_ids, lang_emb.unsqueeze(0), vision_inputs, seq_lens, device, dtype)

    def _embed_packed(
        self,
        input_ids: Tensor,
        prefix: Tensor,
        vision_inputs: list[dict[str, Any]],
        seq_lens: Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Embed a packed `[total_L]` stream with a single batched vision-tower call."""
        n_segs = len(vision_inputs)
        lens = seq_lens.detach().cpu().tolist()
        ids_cpu = input_ids.detach().cpu()
        with_px = ["pixel_values" in v and v["pixel_values"].numel() > 0 for v in vision_inputs]
        grid_cpu = _host_copies([v.get("image_grid_thw") for v in vision_inputs])
        mm_cpu = _host_copies([v.get("mm_token_type_ids") for v in vision_inputs])

        if any(with_px):
            px = [v["pixel_values"] for v, has_p in zip(vision_inputs, with_px, strict=True) if has_p]
            gx = [
                cast(Tensor, g) for g, has_p in zip(grid_cpu, with_px, strict=True) if has_p and g is not None
            ]
            mm_any: Any = self.mm_model
            vision_out = mm_any.get_image_features(
                pixel_values=torch.cat(px, dim=0).to(device=device, dtype=dtype),
                image_grid_thw=torch.cat(gx, dim=0).to(device=device),
            )
            image_features = torch.cat(vision_out.pooler_output, dim=0)
            seg_has_px = torch.tensor(with_px).repeat_interleave(torch.tensor(lens))
            image_token_id = int(mm_any.config.image_token_id)
            img_tok = (ids_cpu == image_token_id) & seg_has_px
            mask = img_tok.to(device, non_blocking=True).view(1, -1, 1).expand_as(prefix)
            prefix = prefix.masked_scatter(mask, image_features.to(prefix.dtype))

        pos_parts: list[Tensor] = []
        expert_starts: list[int] = []
        offset = 0
        for idx in range(n_segs):
            seg_len = int(lens[idx])
            ids_i = ids_cpu[offset : offset + seg_len].unsqueeze(0)
            offset += seg_len
            mm_i = mm_cpu[idx]
            if mm_i is None:
                mm_i = torch.zeros_like(ids_i, dtype=torch.int32)
            elif mm_i.ndim == 1:
                mm_i = mm_i.unsqueeze(0)
            pos_i, start_i = self._mrope_positions(ids_i, mm_i, grid_cpu[idx])
            pos_parts.append(pos_i)
            expert_starts.append(start_i)

        self.fwd = ExpertForwardState(
            position_ids=torch.cat(pos_parts, dim=2).to(device, non_blocking=True),
            expert_starts=expert_starts,
        )
        return prefix

    def _embed_single_sample_state(
        self,
        input_ids_2d: Tensor,
        prefix: Tensor,
        vision_inputs: list[dict[str, Any]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Embed a single `[1, L]` sample in-place for inference."""
        sample_vision = vision_inputs[0]
        grid_thw = sample_vision.get("image_grid_thw")
        mm_ids = sample_vision.get("mm_token_type_ids")
        if mm_ids is None:
            mm_ids = torch.zeros_like(input_ids_2d, dtype=torch.int32)
        elif mm_ids.ndim == 1:
            mm_ids = mm_ids.unsqueeze(0)

        mm_any: Any = self.mm_model
        if "pixel_values" in sample_vision and sample_vision["pixel_values"].numel() > 0:
            assert grid_thw is not None
            vision_out = mm_any.get_image_features(
                pixel_values=sample_vision["pixel_values"].to(device=device, dtype=dtype),
                image_grid_thw=grid_thw.to(device=device),
            )
            image_features = torch.cat(vision_out.pooler_output, dim=0)
            image_mask, _ = mm_any.get_placeholder_mask(
                input_ids=input_ids_2d,
                inputs_embeds=prefix,
                image_features=image_features,
            )
            updated = prefix.masked_scatter(image_mask, image_features.to(prefix.dtype))
            prefix.copy_(updated)

        pos, start = self._mrope_positions(
            input_ids_2d.to(device),
            mm_ids.to(device),
            grid_thw.to(device) if grid_thw is not None else None,
        )
        self.fwd = ExpertForwardState(position_ids=pos, expert_starts=[start])

    def _mrope_positions(
        self,
        sample_ids_2d: Tensor,
        mm_ids: Tensor,
        grid_thw: Tensor | None,
    ) -> tuple[Tensor, int]:
        """Compute `(3, 1, L)` Qwen3.5 MRoPE position IDs and the next text position."""
        mm_any: Any = self.mm_model
        position_ids, mrope_deltas = mm_any.get_rope_index(
            input_ids=sample_ids_2d,
            mm_token_type_ids=mm_ids,
            image_grid_thw=grid_thw,
            attention_mask=None,
        )
        natural_next_pos = int(sample_ids_2d.shape[1] + mrope_deltas[0].item())
        return position_ids, natural_next_pos

    def _expert_position_embeddings(
        self,
        t_starts: list[int],
        cs_per_sample: Tensor,
        reference_hidden: Tensor,
        row_offsets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute 1D MRoPE `(cos, sin)` for packed cross-attention queries."""
        device = reference_hidden.device
        starts = torch.tensor(t_starts, device=device, dtype=torch.long)
        cs_long = cs_per_sample.long().to(device)
        if row_offsets is None:
            total_rows = int(cs_long.sum().item())
            cu_e = torch.zeros(cs_long.shape[0] + 1, dtype=torch.long, device=device)
            cu_e[1:] = cs_long.cumsum(0)
            row_offsets = torch.arange(total_rows, device=device, dtype=torch.long) - cu_e[
                :-1
            ].repeat_interleave(cs_long)
        positions = starts.repeat_interleave(cs_long) + row_offsets
        mrope_positions = positions.view(1, -1).unsqueeze(0).expand(3, -1, -1)
        return cast(tuple[Tensor, Tensor], self.text_backbone.rotary_emb(reference_hidden, mrope_positions))

    def _register_sa_position_embeddings(
        self,
        frame_pos: Tensor,
        cs_per_sample: Tensor,
        reference_hidden: Tensor,
        row_offsets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute 2D `(frame, slot, slot)` MRoPE `(cos, sin)` for packed self-attention."""
        device = reference_hidden.device
        cs_long = cs_per_sample.long().to(device)
        if row_offsets is None:
            total_rows = int(cs_long.sum().item())
            cu_e = torch.zeros(cs_long.shape[0] + 1, dtype=torch.long, device=device)
            cu_e[1:] = cs_long.cumsum(0)
            slot = torch.arange(total_rows, device=device) - cu_e[:-1].repeat_interleave(cs_long)
        else:
            slot = row_offsets
        frame = frame_pos.long().to(device).repeat_interleave(cs_long)
        mrope_positions = torch.stack([frame, slot, slot], dim=0).unsqueeze(1)
        return cast(tuple[Tensor, Tensor], self.text_backbone.rotary_emb(reference_hidden, mrope_positions))

    def _get_register_attention_index(self, dev: torch.device) -> _RegisterAttentionIndex:
        """Build and cache causal register-memory self-attention indices across packed blocks."""
        fw = self.fwd
        if fw.register_attention is None:
            assert fw.cs_per_sample is not None and fw.reg_kv_counts is not None
            assert fw.reg_kv_flat_idx is not None
            n_reg = self.num_registers
            cs_e = fw.cs_per_sample.long().to(dev)
            n_blocks = cs_e.shape[0]
            n_draws = fw.flow_draws
            cs_a = (cs_e - n_reg) // n_draws
            cu_e = torch.zeros(n_blocks + 1, dtype=torch.long, device=dev)
            cu_e[1:] = cs_e.cumsum(0)
            mem = fw.reg_kv_counts.long().to(dev)
            cu_mem = torch.zeros(n_blocks + 1, dtype=torch.long, device=dev)
            cu_mem[1:] = mem.cumsum(0)
            seg_draw = torch.arange(n_draws + 1, device=dev).repeat(n_blocks)
            seg_own = torch.arange(n_blocks, device=dev).repeat_interleave(n_draws + 1)
            q_len = torch.where(seg_draw == 0, n_reg, cs_a[seg_own])
            kv_len = mem[seg_own] + torch.where(seg_draw == 0, 0, cs_a[seg_own])
            max_q_seg = int(q_len.max().item())
            max_kv = int(kv_len.max().item())
            total = int(kv_len.sum().item())
            seg = torch.arange(seg_own.shape[0], device=dev).repeat_interleave(kv_len, output_size=total)
            cu_kv = torch.zeros(seg_own.shape[0] + 1, dtype=torch.long, device=dev)
            cu_kv[1:] = kv_len.cumsum(0)
            j = torch.arange(total, device=dev) - cu_kv[seg]
            own_idx, draw_idx = seg_own[seg], seg_draw[seg]
            reg_rows = fw.reg_kv_flat_idx[(cu_mem[own_idx] + j).clamp(max=cu_mem[-1] - 1)]
            act_rows = (
                cu_e[own_idx] + n_reg + (draw_idx - 1).clamp(min=0) * cs_a[own_idx] + (j - mem[own_idx])
            )
            fw.register_attention = _RegisterAttentionIndex(
                kv_idx=torch.where(j < mem[own_idx], reg_rows, act_rows),
                cu_q=cu_seqlens(q_len),
                cu_kv=cu_kv.to(torch.int32),
                max_q=max_q_seg,
                max_kv=max_kv,
            )
        return fw.register_attention

    def _cross_attn_source(
        self,
        vlm_out: Tensor,
        seq_lens: Tensor,
        robot_indices: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, int, Tensor, Tensor]:
        """Gather VLM final-layer user-turn hidden states and MRoPE cos/sin for cross-attention."""
        fw = self.fwd
        device = vlm_out.device
        vlm_flat = vlm_out.reshape(-1, vlm_out.shape[-1])
        if fw.cross_attn is None:
            sample_idx = torch.repeat_interleave(
                torch.arange(seq_lens.shape[0], device=device), seq_lens.to(device).long()
            )
            own = sample_idx.unsqueeze(0) == robot_indices.to(device).unsqueeze(1)
            if fw.expert_user_mask is not None:
                own = own & fw.expert_user_mask.to(device)
            src_counts = own.sum(dim=1).to(torch.int32)
            flat_idx = own.nonzero(as_tuple=False)[:, 1]
            assert fw.position_ids is not None
            src_pos = fw.position_ids[:, 0, :][:, flat_idx].unsqueeze(1)
            s_cos, s_sin = self.text_backbone.rotary_emb(vlm_out, src_pos)
            fw.cross_attn = _CrossAttnIndex(
                flat_idx=flat_idx,
                src_counts=src_counts,
                cu_src=cu_seqlens(src_counts),
                max_src=int(src_counts.max().item()),
                src_pe=(s_cos.squeeze(0), s_sin.squeeze(0)),
            )
        ca = fw.cross_attn
        return vlm_flat[ca.flat_idx], ca.cu_src, ca.src_counts, ca.max_src, ca.src_pe[0], ca.src_pe[1]

    def _action_expert_stack(
        self,
        vlm_out: Tensor,
        action_hidden: Tensor,
        seq_lens: Tensor,
        robot_indices: Tensor,
        action_pe: tuple[Tensor, Tensor],
        sa_pe: tuple[Tensor, Tensor],
        adarms_cond: Tensor,
    ) -> Tensor:
        """Run all training-time blocks of the DiT action expert over packed rows."""
        assert self.fwd.cs_per_sample is not None and self.fwd.expert_is_register is not None
        cs_per_sample = self.fwd.cs_per_sample.to(action_hidden.device)
        n_owners = robot_indices.shape[0]
        n_draws_q = cs_per_sample.shape[0] // n_owners
        is_register = self.fwd.expert_is_register

        src, cu_src, _, max_src, s_cos, s_sin = self._cross_attn_source(vlm_out, seq_lens, robot_indices)
        a_cos, a_sin = action_pe[0].squeeze(0), action_pe[1].squeeze(0)
        sa_cos, sa_sin = sa_pe[0].squeeze(0), sa_pe[1].squeeze(0)
        reg_attn = self._get_register_attention_index(action_hidden.device)

        cu_q_ca = cu_seqlens(cs_per_sample.to(torch.int32))
        max_q_ca = int(cs_per_sample.max().item())
        if n_draws_q > 1:
            per_owner_q = cs_per_sample.to(torch.int32).view(n_owners, n_draws_q).sum(dim=1)
            cu_q_ca = cu_seqlens(per_owner_q)
            max_q_ca = int(per_owner_q.max().item())

        use_ckpt = self.gradient_checkpointing and self.training
        layer_kwargs: dict[str, Any] = {
            "adarms_cond": adarms_cond,
            "is_register": is_register,
            "sa_cos": sa_cos,
            "sa_sin": sa_sin,
            "reg_attn": reg_attn,
            "src": src,
            "cu_q_ca": cu_q_ca,
            "cu_src": cu_src,
            "max_q_ca": max_q_ca,
            "max_src": max_src,
            "a_cos": a_cos,
            "a_sin": a_sin,
            "s_cos": s_cos,
            "s_sin": s_sin,
        }

        for layer_idx in range(len(self.action_expert.layers)):
            e_layer = self.expert_layer(layer_idx)
            if use_ckpt:
                action_hidden = cast(
                    Tensor,
                    torch.utils.checkpoint.checkpoint(
                        e_layer, action_hidden, use_reentrant=False, **layer_kwargs
                    ),
                )
            else:
                action_hidden = e_layer(action_hidden, **layer_kwargs)
        return action_hidden

    def forward(
        self,
        inputs_embeds: tuple[Tensor, Tensor | None],
        seq_lens: Tensor | None = None,
        prefill_only: bool = False,
        adarms_cond: Tensor | None = None,
        robot_indices: Tensor | None = None,
    ) -> tuple[tuple[Tensor, Tensor | None], CrossAttnCache | None]:
        """Run the packed Qwen3.5 VLM forward pass and optional DiT action expert."""
        vlm_hidden, expert_hidden = inputs_embeds
        text_model = self.text_backbone
        fw = self.fwd

        _, total_len, _ = vlm_hidden.shape
        if seq_lens is None:
            seq_lens = torch.tensor([total_len], device=vlm_hidden.device, dtype=torch.int32)
        cu_vlm = cu_seqlens(seq_lens.to(device=vlm_hidden.device, dtype=torch.int32))
        max_vlm = int(seq_lens.max().item())

        expert_starts_all = fw.expert_starts
        n_draws = fw.flow_draws
        expert_pe: tuple[Tensor, Tensor] | None = None
        sa_pe: tuple[Tensor, Tensor] | None = None
        if expert_hidden is not None and robot_indices is not None:
            assert expert_starts_all is not None and fw.cs_per_sample is not None
            assert fw.expert_frame_pos is not None
            row_off = (
                register_shared_row_offsets(fw.cs_per_sample, self.num_registers, n_draws)
                if n_draws > 1
                else None
            )
            expert_pe = self._expert_position_embeddings(
                [expert_starts_all[ri] for ri in robot_indices.tolist()],
                fw.cs_per_sample,
                vlm_hidden,
                row_offsets=row_off,
            )
            sa_pe = self._register_sa_position_embeddings(
                fw.expert_frame_pos, fw.cs_per_sample, vlm_hidden, row_offsets=row_off
            )

        with fla_inference_configs() if prefill_only else contextlib.nullcontext():
            out = text_model(
                inputs_embeds=vlm_hidden,
                position_ids=fw.position_ids,
                use_cache=False,
                cu_seq_lens_q=cu_vlm,
                cu_seq_lens_k=cu_vlm,
                max_length_q=max_vlm,
                max_length_k=max_vlm,
                gdn_cu_seqlens=cu_vlm.to(torch.long),
            )
        vlm_out: Tensor = out.last_hidden_state

        cache: CrossAttnCache | None = None
        if prefill_only:
            assert expert_starts_all is not None
            cache = CrossAttnCache()
            cache.expert_start = int(expert_starts_all[0])

        if expert_hidden is not None:
            assert robot_indices is not None and expert_pe is not None and sa_pe is not None
            assert adarms_cond is not None and fw.expert_is_register is not None
            action_out = self._action_expert_stack(
                vlm_out, expert_hidden, seq_lens, robot_indices, expert_pe, sa_pe, adarms_cond
            )
            final_norm = cast(RegisterAdaRMSNorm, self.action_expert.norm)
            normed_out, _ = final_norm(action_out, cond=adarms_cond, is_register=fw.expert_is_register)
            return (vlm_out, normed_out), cache
        return (vlm_out, None), cache
