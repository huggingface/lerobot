"""DA3-Large patch features for Motubrain 2.0, using PyTorch and the official backbone weights.

The architecture and saddle-balanced reference-view rule follow ByteDance-Seed/Depth-Anything-3,
revision 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 (Apache-2.0).
"""

import json
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from safetensors import safe_open
from torch import Tensor, nn


def _rotary_phases(positions: Tensor, head_dim: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    axis_dim = head_dim // 2
    powers = torch.arange(0, axis_dim, 2, device=positions.device).float() / axis_dim
    angles = (positions[..., None] * (1 / (100.0**powers))).to(dtype).repeat(1, 1, 2).flatten(1)
    return angles.cos(), angles.sin()


def _rotate(x: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
    y1, y2, x1, x2 = x.chunk(4, dim=-1)
    cos, sin = phases
    return x * cos + torch.cat((-y2, y1, -x2, x1), dim=-1) * sin


class DA3Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, phases: tuple[Tensor, Tensor] | None) -> Tensor:
        batch, tokens, dim = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if phases is not None:
            q, k = _rotate(q, phases), _rotate(k, phases)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class DA3Block(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = DA3Attention(dim, heads, qk_norm)
        self.mlp = nn.Sequential(
            OrderedDict(fc1=nn.Linear(dim, 4 * dim), act=nn.GELU(), fc2=nn.Linear(4 * dim, dim))
        )
        self.attention_gain = nn.Parameter(torch.ones(dim))
        self.mlp_gain = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor, phases: tuple[Tensor, Tensor] | None) -> Tensor:
        x = x + self.attention_gain * self.attn(self.norm1(x), phases)
        return x + self.mlp_gain * self.mlp(self.norm2(x))


def _reference_order(tokens: Tensor) -> Tensor:
    """Place the saddle-balanced reference first, preserving the order of the other cameras."""
    views = tokens.shape[1]
    norms = tokens.norm(dim=-1)
    features = tokens / norms.unsqueeze(-1)
    similarity = (features @ features.transpose(1, 2)) - torch.eye(views, device=tokens.device)
    metrics = (similarity.sum(-1) / (views - 1), norms, features.var(-1))
    score = torch.zeros_like(metrics[0])
    for metric in metrics:
        low, high = metric.amin(1, keepdim=True), metric.amax(1, keepdim=True)
        score = score + ((metric - low) / (high - low + 1e-8) - 0.5).abs()
    ref = score.argmin(dim=1, keepdim=True)
    positions = torch.arange(views, device=tokens.device)
    return torch.where(positions == 0, ref, torch.where(positions <= ref, positions - 1, positions))


class DA3Backbone(nn.Module):
    """Alternating local and global ViT attention. Return one-based layers in observation camera order."""

    def __init__(
        self,
        layers: tuple[int, ...],
        *,
        dim: int = 1024,
        heads: int = 16,
        depth: int = 24,
        alt_start: int = 8,
        qknorm_start: int = 8,
        rope_start: int = 8,
    ):
        super().__init__()
        if (
            alt_start < 0
            or not layers
            or tuple(sorted(set(layers))) != layers
            or not all(alt_start < layer <= depth and layer % 2 == 0 for layer in layers)
        ):
            raise ValueError(
                f"DA3 layers must be sorted, unique global blocks after {alt_start}, through {depth}"
            )
        self.layers = layers
        self.alt_start = alt_start
        self.rope_start = rope_start
        self.head_dim = dim // heads
        self.patch_embed = nn.Conv2d(3, dim, 14, stride=14)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.camera_token = nn.Parameter(torch.zeros(1, 2, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 37**2 + 1, dim))
        self.blocks = nn.ModuleList(DA3Block(dim, heads, 0 <= qknorm_start <= i) for i in range(depth))
        self.norm = nn.LayerNorm(dim)

    @classmethod
    def from_assets(cls, directory: Path, layers: tuple[int, ...]):
        config = json.loads((directory / "da3_large_config.json").read_text())["config"]["net"]
        if config["name"] != "vitl":
            raise ValueError("Motubrain 2.0 requires the pretrained DA3-Large (vitl) backbone")
        with torch.device("meta"):
            model = cls(layers, **{k: config[k] for k in ("alt_start", "qknorm_start", "rope_start")})
        prefix = "model.backbone.pretrained."
        with safe_open(directory / "da3_large.safetensors", framework="pt", device="cpu") as weights:
            state = {}
            for key in weights.keys():  # noqa: SIM118 (safetensors.safe_open is not iterable)
                if key.startswith(prefix):
                    name = key.removeprefix(prefix).replace("patch_embed.proj.", "patch_embed.")
                    name = name.replace(".ls1.gamma", ".attention_gain").replace(".ls2.gamma", ".mlp_gain")
                    state[name] = weights.get_tensor(key)
        model.load_state_dict(state, strict=True, assign=True)
        return model

    def forward(self, images: Tensor) -> dict[int, Tensor]:
        batch, views, _, height, width = images.shape
        if height % 14 or width % 14:
            raise ValueError("DA3 image dimensions must be multiples of its 14-pixel patch size")
        patches = self.patch_embed(images.flatten(0, 1))
        h, w = patches.shape[-2:]
        pos = self.pos_embed
        if (h, w) != (37, 37):
            grid = pos[:, 1:].float().reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
            grid = F.interpolate(
                grid, scale_factor=((h + 0.1) / 37, (w + 0.1) / 37), mode="bicubic", align_corners=False
            )
            pos = torch.cat((pos[:, :1].float(), grid.flatten(2).transpose(1, 2)), dim=1).to(patches.dtype)
        x = torch.cat((self.cls_token.expand(batch * views, -1, -1), patches.flatten(2).transpose(1, 2)), 1)
        x = (x + pos).unflatten(0, (batch, views))
        y, z = torch.meshgrid(
            torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
        )
        positions = F.pad(torch.stack((y, z), -1).reshape(-1, 2) + 1, (0, 0, 1, 0))
        local_phases = _rotary_phases(positions, self.head_dim, x.dtype)
        global_phases = _rotary_phases(positions.clamp(max=1).repeat(views, 1), self.head_dim, x.dtype)
        batch_indices = torch.arange(batch, device=x.device)[:, None]
        order = None
        features = {}
        for i, block in enumerate(self.blocks[: self.layers[-1]]):
            if i == self.alt_start - 1 and views >= 3:
                order = _reference_order(x[:, :, 0])
                x = x[batch_indices, order]
            if i == self.alt_start:
                cameras = torch.cat(
                    (self.camera_token[:, :1], self.camera_token[:, 1:].expand(-1, views - 1, -1)), 1
                )
                x = torch.cat((cameras.expand(batch, -1, -1).unsqueeze(2), x[:, :, 1:]), 2)
            if i >= self.alt_start and i % 2:
                x = block(x.flatten(1, 2), global_phases if 0 <= self.rope_start <= i else None).reshape_as(x)
            else:
                x = block(x.flatten(0, 1), local_phases if 0 <= self.rope_start <= i else None).reshape_as(x)
            if i + 1 in self.layers:
                ordered = x if order is None else x[batch_indices, order.argsort(dim=1)]
                features[i + 1] = self.norm(ordered)[:, :, 1:].flatten(1, 2)
        return features
