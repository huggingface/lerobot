# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen image-space objectives on generated Motubrain 2.0 video frames."""

from contextlib import nullcontext
from pathlib import Path
from typing import Self

import torch
from einops import rearrange
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from lerobot.utils.import_utils import require_package


def _load_aggregator(weights: Path) -> nn.Module:
    if weights.is_dir():
        candidates = (weights / key for key in ("model.safetensors", "model.pt", "pytorch_model.bin"))
        weights = next((path for path in candidates if path.is_file()), weights / "model.safetensors")
    if not weights.is_file():
        raise FileNotFoundError(f"Local VGGT weights were not found: {weights}")

    try:
        from vggt.models.aggregator import Aggregator
    except ModuleNotFoundError as exc:
        if exc.name != "vggt":
            raise
        raise ImportError(
            "Install VGGT from https://github.com/facebookresearch/vggt for the optional perceptual loss."
        ) from exc

    if weights.suffix == ".safetensors":
        state = load_file(weights)
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state.get("model", state))
    # The full checkpoint also carries camera, depth, and tracking heads.
    trunk = {
        key.removeprefix("aggregator."): value
        for key, value in state.items()
        if key.startswith("aggregator.")
    }
    aggregator = Aggregator()
    aggregator.load_state_dict(trunk or state, strict=True, assign=True)
    return aggregator


class VideoPerceptualLoss(nn.Module):
    """Score selected future frames per sample using a shared Wan decoder and frozen feature networks."""

    def __init__(
        self,
        vae: nn.Module,
        lpips_metric: nn.Module | None,
        aggregator: nn.Module | None,
        *,
        weights: dict[str, float],
        patch_size: int,
        stats_dtype: torch.dtype,
        frame_ratio: float,
    ):
        super().__init__()
        self.vae = vae
        self.lpips_metric = lpips_metric
        self.aggregator = aggregator
        self.weights = weights
        self.patch_size = patch_size
        self.frame_ratio = frame_ratio
        for name in ("latents_mean", "latents_std"):
            values = torch.as_tensor(getattr(vae.config, name), dtype=stats_dtype).view(1, -1, 1, 1, 1)
            self.register_buffer(name, values, persistent=False)
        self.eval().requires_grad_(False)

    @classmethod
    def from_assets(
        cls,
        vae: nn.Module,
        *,
        weights: dict[str, float],
        patch_size: int,
        stats_dtype: torch.dtype,
        vggt_weights: str | Path | None,
        frame_ratio: float,
    ) -> Self:
        device = next(vae.parameters()).device
        lpips_metric = None
        if "lpips" in weights:
            require_package("lpips", extra="motubrain2-perceptual")
            from lpips import LPIPS

            cached_vgg = Path(torch.hub.get_dir()) / "checkpoints" / "vgg16-397923af.pth"
            if not cached_vgg.is_file():
                raise FileNotFoundError(f"Place the torchvision VGG16 weights in {cached_vgg} for LPIPS")
            lpips_metric = LPIPS(net="vgg", verbose=False)
        aggregator = None
        if "vggt" in weights or "dino_patch" in weights:
            if vggt_weights is None:
                raise ValueError("VGGT and DINO patch losses require local vggt_weights")
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            aggregator = _load_aggregator(Path(vggt_weights)).to(device=device, dtype=dtype)
        return cls(
            vae,
            lpips_metric,
            aggregator,
            weights=weights,
            patch_size=patch_size,
            stats_dtype=stats_dtype,
            frame_ratio=frame_ratio,
        ).to(device)

    def _decode(self, patches: Tensor) -> Tensor:
        # Each selected latent time starts a fresh causal VAE sequence.
        p = self.patch_size
        z = rearrange(patches, "t h w (p q c) -> t c 1 (h p) (w q)", p=p, q=p)
        z = z.float() / self.latents_std.float().reciprocal() + self.latents_mean
        frames = [self.vae.decode(frame.to(self.vae.dtype), return_dict=False)[0] for frame in z.split(1)]
        return rearrange(torch.cat(frames), "n c t h w -> (n t) c h w").float().clamp(-1, 1)

    def _geometry_features(self, frames: Tensor) -> dict[str, Tensor]:
        # VGGT jointly attends to all selected times of one sample and camera.
        assert self.aggregator is not None
        height, width = frames.shape[-2:]
        scale = 518 / max(height, width)
        size = tuple(14 * max(1, round(side * scale / 14)) for side in (height, width))
        rgb = ((frames.float() + 1) / 2).clamp(0, 1)
        if rgb.shape[-2:] != size:
            rgb = F.interpolate(rgb, size=size, mode="bicubic", align_corners=False).clamp(0, 1)
        sequence = rgb.unsqueeze(0).to(next(self.aggregator.parameters()).dtype)

        def patch_tokens(output) -> Tensor:
            return (output["x_norm_patchtokens"] if isinstance(output, dict) else output).float()

        if "vggt" not in self.weights:
            # Same normalization and time flattening used by Aggregator.forward before its DINOv2 trunk.
            images = (sequence - self.aggregator._resnet_mean) / self.aggregator._resnet_std
            return {"dino_patch": patch_tokens(self.aggregator.patch_embed(images.flatten(0, 1)))}
        features: dict[str, Tensor] = {}

        def collect_patches(_module, _inputs, output):
            features["dino_patch"] = patch_tokens(output)

        hook = (
            self.aggregator.patch_embed.register_forward_hook(collect_patches)
            if "dino_patch" in self.weights
            else nullcontext()
        )
        with hook:
            layers, first_patch = self.aggregator(sequence)
        last = next(layer for layer in reversed(layers) if layer is not None)
        features["vggt"] = last[:, :, first_patch:].float()
        return features

    def _view_scores(self, prediction: Tensor, target: Tensor) -> dict[str, Tensor]:
        with torch.autocast(prediction.device.type, dtype=torch.bfloat16, enabled=prediction.is_cuda):
            pixels = self._decode(prediction)
            with torch.no_grad():
                reference = self._decode(target)
            scores = {}
            if self.lpips_metric is not None:
                scores["lpips"] = self.lpips_metric(pixels, reference).float().mean()
            if self.aggregator is not None:
                predicted = self._geometry_features(pixels)
                with torch.no_grad():
                    expected = self._geometry_features(reference)
                for name, value in predicted.items():
                    scores[name] = 1 - F.cosine_similarity(value, expected[name], dim=-1).mean()
        return scores

    def forward(self, prediction: Tensor, target: Tensor, frame_mask: Tensor) -> dict[str, Tensor]:
        """Return weighted [B] losses on valid future times of dense [B,V,T,H,W,C] video grids."""
        if frame_mask.ndim == 2:
            frame_mask = frame_mask[:, None]
        masks = frame_mask.expand(prediction.shape[:3])
        target = target.detach()
        batch_scores: dict[str, list[Tensor]] = {name: [] for name in self.weights}
        for pred_views, target_views, mask in zip(prediction, target, masks, strict=True):
            times = mask.any(0).nonzero().flatten()
            keep = max(1, round(self.frame_ratio * len(times)))
            if keep < len(times):
                selected = torch.randperm(len(times), device=times.device)[:keep].sort().values
                times = times[selected]
            # Every dense camera grid has equal area. Keep the temporal selection aligned across views.
            by_view = []
            for pred, ref, valid in zip(pred_views, target_views, mask, strict=True):
                valid_times = times[valid[times]]
                if len(valid_times):
                    by_view.append(self._view_scores(pred[valid_times], ref[valid_times]))
            for name, weight in self.weights.items():
                value = (
                    torch.stack([scores[name] for scores in by_view]).mean()
                    if by_view
                    else pred_views.reshape(-1)[:0].sum()
                )
                batch_scores[name].append(weight * value)
        return {name: torch.stack(values) for name, values in batch_scores.items()}
