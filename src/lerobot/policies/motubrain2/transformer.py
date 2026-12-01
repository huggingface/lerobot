# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motubrain 2.0 video/action diffusion transformer, using dense batches and PyTorch SDPA.

Module names and head-major QKV packing are part of the pretrained checkpoint format.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from .configuration_motubrain2 import architecture_type
from .reference import operators
from .swiglu import inference_swiglu, reference_swiglu


@dataclass
class _Architecture:
    hidden_size: int
    ffn_hidden_size: int
    num_layers: int
    num_attention_heads: int
    ffn_activation: str = "swiglu"
    zero_condition_time: bool = False
    hidden_size_per_attention_head: int = 128
    patch_size: int = 1
    v_in_channels: int = 48
    text_dim: int = 3584
    caption_length: int = 4096
    p_uncond: float = 0.1
    action_dim: int = 55
    action_mask_concat: bool = False
    bridge_layer_range: tuple[int, int] | None = None
    v2a: bool = False
    multiview_rope_mode: str = "hw_offset"
    rope_interpolate_factor: float = 50 / 6
    video_rope_axes: list[dict] | None = None
    audio_rope_axes: list[dict] | None = None
    action_conditions: dict = field(default_factory=dict)
    view_embed_names: list[str] | None = None
    view_embed_mode: str | None = None

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        model_type = architecture_type(values.pop("type", "motubrain2"))
        if model_type != "motubrain2":
            raise ValueError(f"Unsupported Motubrain 2.0 architecture {model_type!r}")
        if values.pop("adaln_hidden_size", None) not in (None, values.get("hidden_size")):
            raise ValueError("Motubrain 2.0 requires the same AdaLN and transformer hidden size")
        values.pop("action_loss_weight", None)
        values.pop("frames", None)
        return cls(**values)

    def __post_init__(self):
        if self.ffn_activation not in ("swiglu", "reglu"):
            raise ValueError("ffn_activation must be swiglu or reglu")
        if type(self.zero_condition_time) is not bool:
            raise ValueError("zero_condition_time must be a boolean")
        d = self.hidden_size_per_attention_head
        if self.hidden_size != self.num_attention_heads * d:
            raise ValueError("hidden_size must equal num_attention_heads * hidden_size_per_attention_head")
        if self.num_layers < 1 or not 0 <= self.p_uncond <= 1:
            raise ValueError("Expected positive num_layers and 0 <= p_uncond <= 1")
        if self.bridge_layer_range is None:
            self.bridge_layer_range = (0, self.num_layers)
        start, end = self.bridge_layer_range
        if not 0 <= start < end <= self.num_layers:
            raise ValueError("bridge_layer_range must be a nonempty zero-based half-open layer range")
        if self.multiview_rope_mode not in ("hw_offset", "per_view"):
            raise ValueError(f"Unsupported multiview_rope_mode {self.multiview_rope_mode!r}")
        if self.view_embed_mode is None:
            self.view_embed_mode = "additive" if self.view_embed_names else "none"
        if self.view_embed_mode not in ("none", "additive"):
            raise ValueError(f"Unsupported view_embed_mode {self.view_embed_mode!r}")
        if self.view_embed_mode == "additive" and (
            not self.view_embed_names or len(set(self.view_embed_names)) != len(self.view_embed_names)
        ):
            raise ValueError("Additive view embeddings require unique view_embed_names")
        if self.action_conditions and not self.v2a:
            raise ValueError("External action conditioning requires v2a=True")
        for spec in self.action_conditions.values():
            layers = spec["layers"]
            if (
                not layers
                or len(set(layers)) != len(layers)
                or not set(layers) <= set(range(1, self.num_layers + 1))
            ):
                raise ValueError("Action condition layers must be unique one-based layer numbers")
        if self.video_rope_axes is None:
            b = d // 8
            self.video_rope_axes = [
                {"dim_range": (lo, hi), "base": 256.0}
                for lo, hi in ((0, 2 * b), (2 * b, 5 * b), (5 * b, 8 * b))
            ]
        if self.audio_rope_axes is None:
            self.audio_rope_axes = [
                {"dim_range": (0, 32), "base": 256.0, "interpolate_factor": self.rope_interpolate_factor}
            ]
        for axes, count in ((self.video_rope_axes, 3), (self.audio_rope_axes, 1)):
            if len(axes) != count:
                raise ValueError(f"Expected {count} rotary axes")
            occupied = set()
            for axis in axes:
                lo, hi = axis["dim_range"]
                if (
                    set(axis) - {"dim_range", "base", "interpolate_factor"}
                    or not 0 <= lo < hi <= d
                    or (hi - lo) % 2
                    or occupied.intersection(range(lo, hi))
                    or axis["base"] <= 0
                    or axis.get("interpolate_factor", 1.0) <= 0
                ):
                    raise ValueError(f"Unsupported rotary axis {axis}")
                occupied.update(range(lo, hi))


def _rope(positions, axes, head_dim):
    """Build split-half rotary pairs independently inside each configured axis."""
    device = positions[0].device
    positions = torch.broadcast_tensors(*positions)
    cosine = torch.ones((*positions[0].shape, head_dim), device=device, dtype=torch.float32)
    sine = torch.zeros_like(cosine)
    partner = torch.arange(head_dim, device=device)
    for position, axis in zip(positions, axes, strict=True):
        lo, hi = axis["dim_range"]
        mid = (lo + hi) // 2
        i = torch.arange(mid - lo, device=device, dtype=torch.float32)
        inv_freq = torch.exp(-2 * i / (hi - lo) * math.log(axis["base"]))
        angle = position.float().unsqueeze(-1) / axis.get("interpolate_factor", 1.0) * inv_freq
        cosine[..., lo:mid] = cosine[..., mid:hi] = angle.cos()
        sine[..., lo:mid], sine[..., mid:hi] = -angle.sin(), angle.sin()
        partner[lo:mid] += mid - lo
        partner[mid:hi] -= mid - lo
    return (
        cosine.reshape(cosine.shape[0], 1, -1, head_dim),
        sine.reshape(sine.shape[0], 1, -1, head_dim),
        partner,
    )


def _rotate(x, rotary):
    cos, sin, partner = rotary
    return (x.float() * cos + x.index_select(-1, partner).float() * sin).to(x.dtype)


class _InputRMSNorm(nn.RMSNorm):
    def forward(self, x):
        # Training uses fused low-precision RMSNorm. Deployment keeps the
        # PyTorch autocast result as the initial video/action residual.
        normalized = super().forward(x)
        return normalized.to(x.dtype) if self.training else normalized


class _ActionCondition(nn.Module):
    def __init__(self, cfg: _Architecture, width: int):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.input = nn.Linear(width, cfg.hidden_size, bias=False)
        self.kv = nn.Linear(cfg.hidden_size, 2 * cfg.hidden_size, bias=False)
        self.key_norm = nn.RMSNorm(cfg.hidden_size_per_attention_head, eps=1e-6)

    def forward(self, features: Tensor, trained_rtc=False) -> tuple[Tensor, Tensor]:
        dtype = torch.bfloat16 if hasattr(self.input, "qweight") else self.input.weight.dtype
        kv = self.kv(self.input(features.to(dtype)))
        key, value = kv.unflatten(-1, (self.num_heads, -1)).transpose(1, 2).chunk(2, dim=-1)
        if trained_rtc:
            key = operators.affine_rms(
                key.transpose(1, 2), self.key_norm.weight, self.key_norm.eps
            ).transpose(1, 2)
            return key, value
        return self.key_norm(key).to(value.dtype), value


def _rtc_qk(x, norm, rotary):
    tokens = x.transpose(1, 2)
    if rotary is None:
        return operators.affine_rms(tokens, norm.weight, norm.eps).transpose(1, 2)
    if not torch.is_grad_enabled() and operators.use_triton_rms(tokens):
        from .reference.rms import scaled_rms_forward

        cos, sin, partner = rotary
        return scaled_rms_forward(tokens, norm.weight, 0, cos, sin, partner.int()).transpose(1, 2)
    normalized = F.rms_norm(tokens.float(), norm.normalized_shape, norm.weight.float(), norm.eps)
    return _rotate(normalized.transpose(1, 2), rotary).to(x.dtype)


class _Stream(nn.Module):
    def __init__(self, cfg: _Architecture, *, output: bool, reference_inference: bool):
        super().__init__()
        self.ffn_activation = cfg.ffn_activation
        self._inference_swiglu = reference_swiglu if reference_inference else inference_swiglu
        self.num_heads = cfg.num_attention_heads
        self.qkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.query_norm = nn.RMSNorm(cfg.hidden_size_per_attention_head, eps=1e-6)
        self.key_norm = nn.RMSNorm(cfg.hidden_size_per_attention_head, eps=1e-6)
        self.projection = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False) if output else None

    def project(self, x: Tensor, rotary=None, trained_rtc=False) -> tuple[Tensor, Tensor, Tensor]:
        qkv = self.qkv(x).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        if trained_rtc:
            q = _rtc_qk(q, self.query_norm, rotary)
            k = _rtc_qk(k, self.key_norm, rotary)
            return q, k, v
        q, k = self.query_norm(q), self.key_norm(k)
        if rotary is not None:
            if self.training:
                q, k = q.to(v.dtype), k.to(v.dtype)
            q, k = _rotate(q, rotary), _rotate(k, rotary)
        return q.to(v.dtype), k.to(v.dtype), v

    def mlp(self, x: Tensor) -> Tensor:
        packed = self.up(x)
        if self.ffn_activation == "reglu":
            gate, content = packed.chunk(2, dim=-1)
            return self.down(torch.where(gate > 0, gate.float() * content.float(), 0.0).to(packed.dtype))
        if not self.training and packed.dtype in (torch.float16, torch.bfloat16):
            return self.down(self._inference_swiglu(packed))
        gate, content = packed.chunk(2, dim=-1)
        return self.down(F.silu(gate) * content)


def _attend(queries, keys, values, caption_mask, caption_start, trained_rtc=False):
    q, k, v = (torch.cat(parts, dim=2) if len(parts) > 1 else parts[0] for parts in (queries, keys, values))
    mask = None
    if caption_mask is not None:
        trailing = k.shape[2] - caption_start - caption_mask.shape[1]
        mask = F.pad(caption_mask, (caption_start, trailing), value=True)[:, None, None, :]
    valid = mask[:, 0, 0] if mask is not None else None
    return operators.attention(q, k, v, valid, packed=trained_rtc).transpose(1, 2).flatten(2)


def _modulate(x, scale, offset=1, trained_rtc=False):
    if trained_rtc:
        return operators.scaled_rms(x, scale, offset, packed=True)
    return (F.rms_norm(x, (x.shape[-1],), eps=1e-6) * (offset + scale)).to(x.dtype)


def _residual(x, attended, modulation, mlp, trained_rtc=False):
    _, attention_gate, mlp_scale, mlp_gate = modulation
    x = x + _modulate(attended, attention_gate.tanh(), offset=0, trained_rtc=trained_rtc)
    return x + _modulate(
        mlp(_modulate(x, mlp_scale, trained_rtc=trained_rtc)),
        mlp_gate.tanh(),
        offset=0,
        trained_rtc=trained_rtc,
    )


def _video_time_projection(layer, time, frame_ids):
    values = layer(time)
    return values if frame_ids is None else values[:, frame_ids]


class _Block(nn.Module):
    def __init__(self, cfg: _Architecture, index: int, *, reference_inference: bool):
        super().__init__()
        self.layer_number = index + 1
        self.last = self.layer_number == cfg.num_layers
        assert cfg.bridge_layer_range is not None  # Resolved by _Architecture.__post_init__.
        start, end = cfg.bridge_layer_range
        self.bridge = start <= index < end
        self.joint = self.bridge and not cfg.v2a
        self.streams = nn.ModuleList(
            _Stream(cfg, output=output, reference_inference=reference_inference)
            for output in (True, True, not self.last)
        )
        proxies = {
            name: _ActionCondition(cfg, spec["feature_dim"])
            for name, spec in sorted(cfg.action_conditions.items())
            if self.layer_number in spec["layers"]
        }
        self.feature_name = next(iter(proxies)) if len(proxies) == 1 else None
        self.features = proxies.pop(self.feature_name) if self.feature_name is not None else None
        self.extra_features = nn.ModuleDict(proxies)
        # Keep the initialization order used by existing LeRobot training runs.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
        for stream in self.streams:
            stream.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden_size, 4 * cfg.hidden_size))
            nn.init.zeros_(stream.modulation[1].weight)
            nn.init.zeros_(stream.modulation[1].bias)
        for stream in self.streams:
            if stream.projection is not None:
                stream.up = nn.Linear(cfg.hidden_size, 2 * cfg.ffn_hidden_size, bias=False)
                stream.down = nn.Linear(cfg.ffn_hidden_size, cfg.hidden_size, bias=False)
                nn.init.xavier_normal_(stream.up.weight)
                nn.init.xavier_normal_(stream.down.weight)

    def optim_parameters(self) -> Iterator[nn.Parameter]:
        for stream in self.streams:
            for module in (stream.qkv, stream.query_norm, stream.key_norm, stream.projection):
                if module is not None:
                    yield from module.parameters()
        if self.features is not None:
            yield from self.features.parameters()
        yield from self.extra_features.parameters()
        for stream in self.streams:
            yield from stream.modulation.parameters()
        for stream in self.streams:
            if stream.projection is not None:
                yield from stream.up.parameters()
                yield from stream.down.parameters()

    def _attention(self, x, a, c, video_rope, action_rope, caption_mask, conditions, trained_rtc=False):
        video, action, text = self.streams
        xq, xk, xv = video.project(x, video_rope, trained_rtc)
        aq, ak, av = action.project(a, action_rope, trained_rtc)
        cq, ck, cv = text.project(c, trained_rtc=trained_rtc)
        if self.joint:
            out = _attend(
                (xq, aq, cq), (xk, ak, ck), (xv, av, cv), caption_mask, x.shape[1] + a.shape[1], trained_rtc
            )
            dx, da, dc = out.split((x.shape[1], a.shape[1], c.shape[1]), dim=1)
        else:
            vc = _attend((xq, cq), (xk, ck), (xv, cv), caption_mask, x.shape[1], trained_rtc)
            dx, dc = vc.split((x.shape[1], c.shape[1]), dim=1)
            keys, values = ([xk, ak, ck], [xv, av, cv]) if self.bridge else ([ak], [av])
            proxies = (
                ((self.feature_name, self.features),)
                if self.features is not None
                else self.extra_features.items()
            )
            for name, proxy in proxies:
                key, value = proxy(conditions[name][self.layer_number], trained_rtc)
                keys.append(key)
                values.append(value)
            caption_start = x.shape[1] + a.shape[1]
            da = _attend(
                (aq,), keys, values, caption_mask if self.bridge else None, caption_start, trained_rtc
            )
        return video.projection(dx), action.projection(da), dc if self.last else text.projection(dc)

    def forward(
        self,
        x,
        a,
        c,
        tv,
        ta,
        tc,
        frame_ids,
        video_rope,
        action_rope,
        caption_mask,
        conditions,
        trained_rtc=False,
    ):
        video, action, text = self.streams
        xm = _video_time_projection(video.modulation, tv, frame_ids).chunk(4, dim=-1)
        am = action.modulation(ta).chunk(4, dim=-1)
        cm = text.modulation(tc).chunk(4, dim=-1)
        dx, da, dc = self._attention(
            _modulate(x, xm[0], trained_rtc=trained_rtc),
            _modulate(a, am[0], trained_rtc=trained_rtc),
            _modulate(c, cm[0], trained_rtc=trained_rtc),
            video_rope,
            action_rope,
            caption_mask,
            conditions,
            trained_rtc,
        )
        if not self.last:
            c = _residual(c, dc, cm, text.mlp, trained_rtc)
        return _residual(x, dx, xm, video.mlp, trained_rtc), _residual(a, da, am, action.mlp, trained_rtc), c


class _OutputHead(nn.Module):
    def __init__(self, scale: nn.Sequential, output: nn.Linear):
        super().__init__()
        self.scale = scale
        self.output = output
        for linear in (self.scale[1], self.output):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, x: Tensor, time: Tensor, trained_rtc=False, frame_ids=None) -> Tensor:
        scale = _video_time_projection(self.scale, time, frame_ids)
        return self.output(_modulate(x, scale, trained_rtc=trained_rtc))


class Motubrain2Transformer(nn.Module):
    """Predict joint video and action velocities from patchified camera latents and text."""

    def __init__(self, architecture: dict, *, reference_inference: bool = False):
        super().__init__()
        self.config = cfg = _Architecture.from_dict(architecture)
        video_width = cfg.v_in_channels * cfg.patch_size**2
        action_width = cfg.action_dim * (2 if cfg.action_mask_concat else 1)
        self.video_input = nn.Sequential(
            nn.Linear(video_width, cfg.hidden_size), _InputRMSNorm(cfg.hidden_size, eps=1e-6)
        )
        self.action_input = nn.Sequential(
            nn.Linear(action_width, cfg.hidden_size), _InputRMSNorm(cfg.hidden_size, eps=1e-6)
        )
        for embedding in (self.video_input, self.action_input):
            nn.init.xavier_normal_(embedding[0].weight)
            nn.init.zeros_(embedding[0].bias)
        self.register_buffer(
            "null_text", torch.randn(cfg.caption_length, cfg.text_dim) / math.sqrt(cfg.text_dim)
        )
        self.text_input = nn.Linear(cfg.text_dim, cfg.hidden_size)
        nn.init.normal_(self.text_input.weight, std=0.02)
        nn.init.zeros_(self.text_input.bias)
        self.time_mlp = nn.Sequential(
            nn.Linear(256, cfg.hidden_size), nn.SiLU(), nn.Linear(cfg.hidden_size, cfg.hidden_size)
        )
        for linear in (self.time_mlp[0], self.time_mlp[2]):
            nn.init.normal_(linear.weight, std=0.02)
            nn.init.zeros_(linear.bias)
        self.blocks = nn.ModuleList(
            _Block(cfg, index, reference_inference=reference_inference) for index in range(cfg.num_layers)
        )
        video_scale = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden_size, cfg.hidden_size))
        action_scale = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden_size, cfg.hidden_size))
        self.video_output = _OutputHead(video_scale, nn.Linear(cfg.hidden_size, video_width))
        self.action_output = _OutputHead(action_scale, nn.Linear(cfg.hidden_size, cfg.action_dim))
        self.views = None
        if cfg.view_embed_mode == "additive":
            self.views = nn.Embedding(len(cfg.view_embed_names), cfg.hidden_size)
            nn.init.zeros_(self.views.weight)

    def optim_parameters(self) -> Iterator[nn.Parameter]:
        """Keep Adam state IDs stable across the Motubrain 2.0 parameter rename."""
        for module in (self.video_input, self.action_input, self.text_input, self.time_mlp):
            yield from module.parameters()
        for block in self.blocks:
            yield from block.optim_parameters()
        for module in (
            self.video_output.scale,
            self.action_output.scale,
            self.video_output.output,
            self.action_output.output,
        ):
            yield from module.parameters()
        if self.views is not None:
            yield from self.views.parameters()

    def _embed_time(self, time: Tensor) -> Tensor:
        # The pretrained sinusoidal frequencies use BF16 time indices, including the 1000x scaling.
        time = time.to(torch.bfloat16)
        frequencies = torch.arange(128, device=time.device, dtype=torch.float32)
        phase = (time * 1000).float().unsqueeze(-1) * torch.exp(-math.log(10000) * frequencies / 128)
        embedding = torch.cat((phase.cos(), phase.sin()), dim=-1).to(time.dtype)
        return self.time_mlp(embedding.to(self.time_mlp[0].weight.dtype))

    def _embed_caption(self, caption: Tensor, force_drop_ids: bool | Tensor | None) -> Tensor:
        if caption.shape[1] > self.null_text.shape[0]:
            raise ValueError("Caption exceeds the configured caption_length")
        if force_drop_ids is None and self.training and self.config.p_uncond:
            force_drop_ids = torch.rand(caption.shape[0], device=caption.device) < self.config.p_uncond
        if force_drop_ids is not None:
            drop = torch.as_tensor(force_drop_ids, device=caption.device, dtype=torch.bool).reshape(-1, 1, 1)
            caption = torch.where(drop, self.null_text[: caption.shape[1]], caption)
        return self.text_input(caption.to(self.text_input.weight.dtype))

    def _video_rope(self, video, frame_positions):
        batch, views, frames, height, width, _ = video.shape
        view, time, row, col = torch.meshgrid(
            *(torch.arange(n, device=video.device) for n in (views, frames, height, width)), indexing="ij"
        )
        time = time.unsqueeze(0)
        if frame_positions is not None:
            if frame_positions.shape not in ((frames,), (batch, views, frames)):
                raise ValueError("video_frame_positions must be [T] or [B,V,T]")
            time = (
                frame_positions.to(video.device)[..., None, None]
                if frame_positions.ndim == 3
                else frame_positions.to(video.device)[None, None, :, None, None]
            )
        if self.config.multiview_rope_mode == "hw_offset":
            row, col = row + view * height, col + view * width
        return _rope(
            (time, row.unsqueeze(0), col.unsqueeze(0)),
            self.config.video_rope_axes,
            self.config.hidden_size_per_attention_head,
        )

    def forward(
        self,
        video: Tensor,
        action: Tensor,
        caption: Tensor,
        video_time: Tensor,
        action_time: Tensor,
        *,
        caption_mask: Tensor | None = None,
        action_conditions: dict[str, dict[int, Tensor]] | None = None,
        view_ids: Tensor | None = None,
        force_drop_ids: bool | Tensor | None = None,
        video_frame_positions: Tensor | None = None,
        video_positions: Tensor | None = None,
        video_frame_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Use [B,V,T,H,W,P²C] video, [B,A,Din] actions, and [B,L,E] captions.

        Packed inference uses [B,N,P²C] tokens with explicit [N,3] positions and token-level view IDs.
        Times are in [0,1]. With zero_condition_time, video uses one time per camera frame
        and text uses time zero. Otherwise video and text share a per-example time. Action times
        may also be [B,A] for checkpoints trained with clean RTC prefixes. Boolean
        caption masks mark valid tokens; geometry features are keyed by one-based layer.
        """
        if video.ndim != (6 if video_positions is None else 3) or action.ndim != 3 or caption.ndim != 3:
            raise ValueError("Expected video [B,V,T,H,W,P²C], action [B,A,Din], caption [B,L,E]")
        batch, views = video.shape[:2]
        if self.config.zero_condition_time:
            if video_time.ndim != 2 or video_time.shape[0] != batch or video_frame_ids is None:
                raise ValueError("Frame conditioning requires video_time [B,F] and video_frame_ids [N]")
        elif video_time.shape != (batch,) or video_frame_ids is not None:
            raise ValueError("Sample conditioning requires one video time per example")
        if caption.shape[0] != batch or action.shape[0] != batch:
            raise ValueError("Video, action, caption and video_time must have the same batch size")
        if action_time.shape not in ((batch,), action.shape[:2]):
            raise ValueError("action_time must be [B] or [B,A]")
        if caption_mask is not None and (
            caption_mask.shape != caption.shape[:2] or caption_mask.dtype != torch.bool
        ):
            raise ValueError("caption_mask must be boolean [B,L]")
        conditions = action_conditions or {}
        if conditions.keys() != self.config.action_conditions.keys() or any(
            set(conditions[name]) != set(spec["layers"])
            for name, spec in self.config.action_conditions.items()
        ):
            raise ValueError("Provide every configured external action condition and its one-based layers")
        if video_positions is None:
            video_rope = self._video_rope(video, video_frame_positions)
        else:
            if video_positions.shape != (video.shape[1], 3):
                raise ValueError("Packed video needs one (time, row, column) position per token")
            video_rope = _rope(
                video_positions.unsqueeze(0).unbind(-1),
                self.config.video_rope_axes,
                self.config.hidden_size_per_attention_head,
            )
        action_positions = torch.arange(action.shape[1], device=action.device).unsqueeze(0)
        action_rope = _rope(
            (action_positions,), self.config.audio_rope_axes, self.config.hidden_size_per_attention_head
        )
        trained_rtc = not self.training and (
            self.config.zero_condition_time or (video_positions is not None and action_time.ndim == 2)
        )

        def embed(layer, values):
            values = values.to(layer[0].weight.dtype)
            if trained_rtc:
                return operators.affine_rms(layer[0](values), layer[1].weight, layer[1].eps)
            return layer(values)

        x = embed(self.video_input, video)
        if self.views is not None:
            if view_ids is None or view_ids.shape not in ((views,), (batch, views)):
                raise ValueError("Additive view embeddings require view_ids [V] or [B,V]")
            embedding = self.views(view_ids.to(device=x.device, dtype=torch.long))
            x = x + embedding.reshape(-1, views, *([1] * (x.ndim - 3)), x.shape[-1])
        x = x.reshape(batch, -1, x.shape[-1])
        a = embed(self.action_input, action)
        c = self._embed_caption(caption, force_drop_ids)
        if video_frame_ids is not None:
            if video_frame_ids.shape != (x.shape[1],) or video_frame_ids.dtype != torch.long:
                raise ValueError("video_frame_ids must contain one int64 frame index per video token")
            tv = self._embed_time(video_time.flatten()).reshape(batch, video_time.shape[1], -1)
            tc = self._embed_time(video_time.new_zeros(batch)).unsqueeze(1)
            if action_time.ndim == 1:
                action_time = action_time[:, None].expand(-1, action.shape[1])
            ta = self._embed_time(action_time.reshape(-1)).reshape(batch, action.shape[1], -1)
        elif action_time.ndim == 1:
            times = torch.stack((video_time, action_time), dim=1)
            embeddings = self._embed_time(times.flatten()).unflatten(0, (batch, 2))
            tv, ta = embeddings.split(1, dim=1)
            tc = tv
        else:
            tv = self._embed_time(video_time[:, None])
            ta = self._embed_time(action_time)
            tc = tv
        for block in self.blocks:
            x, a, c = block(
                x,
                a,
                c,
                tv,
                ta,
                tc,
                video_frame_ids,
                video_rope,
                action_rope,
                caption_mask,
                conditions,
                trained_rtc,
            )
        x, a = self.video_output(x, tv, trained_rtc, video_frame_ids), self.action_output(a, ta, trained_rtc)
        return x.reshape(video.shape).float(), a.float()
