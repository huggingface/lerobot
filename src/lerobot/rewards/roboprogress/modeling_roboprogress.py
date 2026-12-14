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

"""RoboProgress: Dense Reward Prediction with Spatio-Temporal Reasoning.

Paper:         https://arxiv.org/abs/2612.10013
Project:       https://www.di.ens.fr/willow/research/roboprogress/
Original code: https://github.com/paulpacaud/roboprogress
Model:         https://huggingface.co/paulpacaud/RoboProgress-Qwen3VL-4B-lerobot

RoboProgress is a video-language robotic reward model built on
``Qwen/Qwen3-VL-4B-Instruct``. For each frame of an episode clip, it performs
coarse-to-fine visual grounding before predicting task progress and completion:

1. **Object grounding**: predicts a normalized ``xyxy`` bounding box of the
   manipulated object from ``<|obj|>``.
2. **Multi-scale zoom-in**: crops the predicted object box and a 2.5x context
   box, re-encodes them with the frozen vision tower, pools each to a 3x3 grid
   (18 tokens total), adds region-type and box-coordinate embeddings, and writes
   them into the ``<|region|>`` token positions.
3. **Subtask grounding**: projects ``<|subtask|>`` into the space of 9 closed-
   vocabulary manipulation primitives (whose frozen ``all-MiniLM-L6-v2``
   embeddings are stored in the checkpoint buffer ``primitive_embeddings``).
4. **Progress and success prediction**: reads ``<|prog_token|>`` to predict a
   categorical distribution over ``progress_discrete_bins`` uniformly-spaced
   centers in ``[0, 1]`` and a binary task-completion logit.

This LeRobot port is **inference-only**: :meth:`forward` is inherited from
:class:`PreTrainedRewardModel` and raises ``NotImplementedError``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.utils.constants import OBS_PREFIX
from lerobot.utils.hub import split_hub_reference
from lerobot.utils.import_utils import _transformers_available, require_package

from ..prediction import ProgressOutput
from ..pretrained import PreTrainedRewardModel
from .configuration_roboprogress import ROBOPROGRESS_SUBTASK_PRIMITIVES, RoboProgressConfig

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoModelForImageTextToText
else:
    AutoModelForImageTextToText = None  # type: ignore[assignment]

IMAGE_CHANNELS = 3

# Namespace for RoboProgress's pre-encoded Qwen3-VL observation tensors.
ROBOPROGRESS_FEATURE_PREFIX = f"{OBS_PREFIX}roboprogress."
ROBOPROGRESS_QWEN_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "pixel_values",
    "image_grid_thw",
    "mm_token_type_ids",
)
ROBOPROGRESS_METADATA_KEYS = (
    "prog_token_id",
    "obj_token_id",
    "subtask_token_id",
    "region_token_id",
    "image_merge_size",
    "image_patch_size",
    "image_temporal_patch_size",
)
ROBOPROGRESS_INPUT_KEYS = ROBOPROGRESS_QWEN_INPUT_KEYS + ROBOPROGRESS_METADATA_KEYS


def convert_bins_to_continuous(bin_logits: Tensor) -> Tensor:
    """Collapse per-bin logits into expected task progress in ``[0, 1]``."""
    bin_probs = torch.softmax(bin_logits.float(), dim=-1)
    num_bins = bin_logits.shape[-1]
    bin_centers = torch.linspace(0.0, 1.0, num_bins, device=bin_logits.device, dtype=bin_probs.dtype)
    return (bin_probs * bin_centers).sum(dim=-1).clamp(0.0, 1.0)


def _torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if isinstance(dtype, torch.dtype):
        return dtype
    raise ValueError(f"Unknown torch dtype: {name!r}")


def sort_corners(boxes: Tensor) -> Tensor:
    """Return ``[..., 4]`` xyxy boxes with ``x1 <= x2`` and ``y1 <= y2``."""
    x1 = torch.minimum(boxes[..., 0], boxes[..., 2])
    x2 = torch.maximum(boxes[..., 0], boxes[..., 2])
    y1 = torch.minimum(boxes[..., 1], boxes[..., 3])
    y2 = torch.maximum(boxes[..., 1], boxes[..., 3])
    return torch.stack([x1, y1, x2, y2], dim=-1)


def region_boxes(
    boxes: Tensor,
    min_w: Tensor,
    min_h: Tensor,
    *,
    context_scale: float = 2.5,
) -> Tensor:
    """Build ``[M, 2, 4]`` object + context boxes from ``[M, 4]`` predicted object boxes."""
    x1, y1, x2, y2 = sort_corners(torch.nan_to_num(boxes.float(), nan=0.5).clamp(0.0, 1.0)).unbind(-1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = torch.maximum(x2 - x1, min_w.float().clamp(max=1.0))
    h = torch.maximum(y2 - y1, min_h.float().clamp(max=1.0))
    cx = torch.minimum(torch.maximum(cx, w / 2), 1.0 - w / 2)
    cy = torch.minimum(torch.maximum(cy, h / 2), 1.0 - h / 2)
    obj = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
    cw, ch = w * context_scale, h * context_scale
    ctx = torch.stack([cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2], dim=-1).clamp(0.0, 1.0)
    return torch.stack([obj, ctx], dim=-2)


def _patches_to_grid(x: Tensor, h: int, w: int, merge: int) -> Tensor:
    """Convert ``[h * w, D]`` Qwen-VL patch rows to ``[h, w, D]`` spatial grid."""
    x = x.reshape(h // merge, w // merge, merge, merge, -1).permute(0, 2, 1, 3, 4)
    return x.reshape(h, w, -1)


def unpatchify_image(rows: Tensor, h: int, w: int, merge: int, patch: int, temporal: int) -> Tensor:
    """Reconstruct normalized image ``[C, h * patch, w * patch]`` from Qwen-VL patch rows."""
    x = rows.reshape(h * w, IMAGE_CHANNELS, temporal, patch, patch)[:, :, 0]
    grid = _patches_to_grid(x.reshape(h * w, -1), h, w, merge)
    grid = grid.reshape(h, w, IMAGE_CHANNELS, patch, patch).permute(2, 0, 3, 1, 4)
    return grid.reshape(IMAGE_CHANNELS, h * patch, w * patch)


def crop_regions(image: Tensor, boxes: Tensor, size: int) -> Tensor:
    """Bilinear crops of ``image [C, H, W]`` inside ``boxes [R, 4]`` (normalized xyxy) resized to ``size``."""
    num_regions = boxes.shape[0]
    boxes = boxes.float()
    steps = (torch.arange(size, device=boxes.device, dtype=torch.float32) + 0.5) / size
    xs = boxes[:, 0:1] + steps[None, :] * (boxes[:, 2:3] - boxes[:, 0:1])
    ys = boxes[:, 1:2] + steps[None, :] * (boxes[:, 3:4] - boxes[:, 1:2])
    grid = torch.stack(
        [
            (xs * 2 - 1)[:, None, :].expand(num_regions, size, size),
            (ys * 2 - 1)[:, :, None].expand(num_regions, size, size),
        ],
        dim=-1,
    )
    img = image.float().unsqueeze(0).expand(num_regions, -1, -1, -1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def patchify_crops(crops: Tensor, merge: int, patch: int, temporal: int) -> Tensor:
    """Convert ``[R, C, H, W]`` crops to Qwen-VL processor rows."""
    num_crops, channels, height, width = crops.shape
    gh, gw = height // patch, width // patch
    x = crops.reshape(num_crops, channels, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.permute(0, 2, 5, 3, 6, 1, 4, 7)
    x = x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)
    return x.reshape(num_crops * gh * gw, channels * temporal * patch * patch)


def encode_zoom_regions(
    visual: nn.Module,
    pixel_values: Tensor,
    image_grid_thw: Tensor,
    regions: Tensor,
    *,
    merge: int,
    patch: int,
    temporal: int,
    zoom_tokens: int = 6,
    region_grid: int = 3,
) -> Tensor:
    """Encode zoomed object + context crops through the vision tower and pool to ``region_grid x region_grid``.

    Returns tensor of shape ``[M, num_regions, region_grid**2, D]``.
    """
    size = zoom_tokens * merge * patch
    crops: list[Tensor] = []
    offset = 0
    for idx, (t_dim, h_dim, w_dim) in enumerate(image_grid_thw.tolist()):
        image = unpatchify_image(
            pixel_values[offset : offset + h_dim * w_dim],
            h_dim,
            w_dim,
            merge,
            patch,
            temporal,
        )
        crops.append(crop_regions(image, regions[idx], size))
        offset += t_dim * h_dim * w_dim

    dtype = next(visual.parameters()).dtype
    rows = patchify_crops(torch.cat(crops, dim=0), merge, patch, temporal).to(dtype)
    num_crops = rows.shape[0] // (zoom_tokens * merge) ** 2
    grid_thw = torch.tensor(
        [[1, zoom_tokens * merge, zoom_tokens * merge]] * num_crops,
        dtype=torch.long,
        device=pixel_values.device,
    )
    out = visual(rows, grid_thw=grid_thw)
    embeds = out[0] if isinstance(out, (tuple, list)) else getattr(out, "pooler_output", out)
    embeds = embeds.reshape(num_crops, zoom_tokens, zoom_tokens, -1).permute(0, 3, 1, 2).float()
    pooled = F.adaptive_avg_pool2d(embeds, region_grid)
    num_regions = regions.shape[1]
    return pooled.permute(0, 2, 3, 1).reshape(len(regions), num_regions, region_grid**2, -1)


class SortCorners(nn.Module):
    """Ensure ``xyxy`` boxes satisfy ``x1 <= x2`` and ``y1 <= y2``."""

    def forward(self, boxes: Tensor) -> Tensor:
        return sort_corners(boxes)


class RoboProgressPredictionHead(nn.Sequential):
    """Two-layer MLP head used for RoboProgress's progress, success, object-box, and subtask outputs."""

    def __init__(self, hidden_dim: int, output_size: int, *, dropout: float, with_sigmoid: bool) -> None:
        layers: list[nn.Module] = [
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_size),
        ]
        if with_sigmoid:
            layers.append(nn.Sigmoid())
        super().__init__(*layers)


class RegionTokens(nn.Module):
    """Region-type embedding + projection of normalized ``xyxy`` box coordinates."""

    def __init__(self, hidden_dim: int, *, num_regions: int = 2, coord_mlp_dim: int = 256) -> None:
        super().__init__()
        self.type_embed = nn.Embedding(num_regions, hidden_dim)
        self.coord_proj = nn.Sequential(
            nn.Linear(4, coord_mlp_dim),
            nn.GELU(),
            nn.Linear(coord_mlp_dim, hidden_dim),
        )

    def extras(self, boxes: Tensor) -> Tensor:
        """Compute ``[M, num_regions, hidden_dim]`` additive embeddings from ``[M, num_regions, 4]`` boxes."""
        return self.type_embed.weight.unsqueeze(0) + self.coord_proj(boxes.to(self.type_embed.weight.dtype))


@dataclass(frozen=True)
class RoboProgressOutput(ProgressOutput):
    """Per-frame predictions from RoboProgress, shaped ``(batch, time, ...)``."""

    success_probability: Tensor
    object_box: Tensor
    subtask_scores: Tensor
    subtask_indices: Tensor


class RoboProgressRewardModel(PreTrainedRewardModel):
    """RoboProgress reward model — inference-only LeRobot port.

    Wraps a Qwen3-VL backbone (default: ``Qwen/Qwen3-VL-4B-Instruct``) with
    object-box, multi-scale region-token, subtask, progress, and success heads.
    """

    config: RoboProgressConfig
    name = "roboprogress"
    config_class = RoboProgressConfig
    primitive_embeddings: Tensor

    def __init__(self, config: RoboProgressConfig, *, dropout: float = 0.1) -> None:
        require_package("transformers", extra="roboprogress")
        super().__init__(config)
        self.config = config

        torch_dtype = _torch_dtype(config.torch_dtype)
        backbone_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "trust_remote_code": self.config.trust_remote_code,
        }
        if config.attn_implementation is not None:
            backbone_kwargs["attn_implementation"] = config.attn_implementation

        if config.pretrained_path is None:
            repo_id, revision = split_hub_reference(config.base_model_id)
            full_model = AutoModelForImageTextToText.from_pretrained(
                repo_id,
                revision=revision,
                code_revision=revision,
                **backbone_kwargs,
            )
            target_vocab = config.vlm_config["text_config"]["vocab_size"]
            full_model.resize_token_embeddings(target_vocab)
        else:
            full_model = AutoModelForImageTextToText.from_config(
                config.vlm_backbone_config,
                **backbone_kwargs,
            )

        # Keep the inner Qwen3VLModel (`visual` + `language_model`, no `lm_head`).
        self.model = full_model.model if hasattr(full_model, "model") else full_model

        backbone_config = self.model.config
        text_config = getattr(backbone_config, "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None) if text_config is not None else None
        if hidden_size is None:
            hidden_size = getattr(backbone_config, "hidden_size", None)
        if hidden_size is None:
            raise AttributeError(
                f"Could not infer hidden_size from backbone config of {config.base_model_id}"
            )
        hidden_dim = int(hidden_size)

        self.progress_head = RoboProgressPredictionHead(
            hidden_dim, config.progress_discrete_bins, dropout=dropout, with_sigmoid=False
        )
        self.success_head = RoboProgressPredictionHead(hidden_dim, 1, dropout=dropout, with_sigmoid=False)
        self.object_box_head = nn.Sequential(
            *RoboProgressPredictionHead(hidden_dim, 4, dropout=dropout, with_sigmoid=True),
            SortCorners(),
        )
        self.subtask_head = RoboProgressPredictionHead(
            hidden_dim, config.subtask_dim, dropout=dropout, with_sigmoid=False
        )
        self.region_tokens = RegionTokens(
            hidden_dim,
            num_regions=config.num_regions,
            coord_mlp_dim=config.coord_mlp_dim,
        )

        # Cast only the added heads/region modules to the backbone parameter dtype;
        # leave the backbone and primitive_embeddings untouched so float32 rotary
        # `inv_freq` buffers and float32 primitive embeddings are preserved.
        model_dtype = next(self.model.parameters()).dtype
        self.progress_head.to(dtype=model_dtype)
        self.success_head.to(dtype=model_dtype)
        self.object_box_head.to(dtype=model_dtype)
        self.subtask_head.to(dtype=model_dtype)
        self.region_tokens.to(dtype=model_dtype)

        # Closed-vocabulary primitive embeddings (frozen all-MiniLM-L6-v2 text embeddings,
        # serialized inside `model.safetensors` in float32).
        self.primitives: tuple[str, ...] = ROBOPROGRESS_SUBTASK_PRIMITIVES
        self.register_buffer(
            "primitive_embeddings",
            torch.zeros((len(self.primitives), config.subtask_dim), dtype=torch.float32),
            persistent=True,
        )

    def predict_progress(self, batch: Mapping[str, Any]) -> RoboProgressOutput:
        """Predict per-frame progress, success probability, object box, and subtask.

        Args:
            batch (`Mapping[str, Any]`):
                Output of the RoboProgress preprocessor, with tensors already on the model's device.

        Returns:
            `RoboProgressOutput`: Per-frame predictions of shape ``(batch, time, ...)``.
        """
        inputs = {
            key: batch[f"{ROBOPROGRESS_FEATURE_PREFIX}{key}"]
            for key in ROBOPROGRESS_INPUT_KEYS
            if f"{ROBOPROGRESS_FEATURE_PREFIX}{key}" in batch
        }
        if "input_ids" not in inputs:
            raise KeyError(
                f"RoboProgress batch missing pre-encoded inputs (expected "
                f"`{ROBOPROGRESS_FEATURE_PREFIX}input_ids`). Make sure "
                "RoboProgressEncoderProcessorStep ran before `predict_progress`."
            )

        prog_token_id = inputs.pop("prog_token_id", None)
        obj_token_id = inputs.pop("obj_token_id", None)
        subtask_token_id = inputs.pop("subtask_token_id", None)
        region_token_id = inputs.pop("region_token_id", None)
        merge_size = int(inputs.pop("image_merge_size", 2))
        patch_size = int(inputs.pop("image_patch_size", 16))
        temporal_patch_size = int(inputs.pop("image_temporal_patch_size", 2))

        missing_meta = [
            name
            for name, val in (
                ("prog_token_id", prog_token_id),
                ("obj_token_id", obj_token_id),
                ("subtask_token_id", subtask_token_id),
                ("region_token_id", region_token_id),
            )
            if val is None
        ]
        if missing_meta:
            raise KeyError(
                f"RoboProgress batch missing token metadata {missing_meta} "
                "(run RoboProgressEncoderProcessorStep first)."
            )

        input_ids = inputs["input_ids"]

        # Pass 1: predict object boxes from full-frame visual context.
        hidden = self._run_backbone(inputs)
        first_pass_boxes = self._per_sample(
            self.object_box_head, self._extract_token_states(hidden, input_ids, int(obj_token_id))
        )

        # Zoom-in: re-encode object + context crops with the vision tower.
        region_values = self._compute_region_values(
            inputs,
            first_pass_boxes,
            merge=merge_size,
            patch=patch_size,
            temporal=temporal_patch_size,
        )

        # Pass 2: inject zoomed region embeddings at `<|region|>` positions and read all heads.
        hidden = self._run_backbone(
            inputs,
            region_token_id=int(region_token_id),
            region_values=region_values,
        )

        prog_states = self._extract_token_states(hidden, input_ids, int(prog_token_id))
        obj_states = self._extract_token_states(hidden, input_ids, int(obj_token_id))
        subtask_states = self._extract_token_states(hidden, input_ids, int(subtask_token_id))

        progress_logits = self._per_sample(self.progress_head, prog_states).float()
        success_logits = self._per_sample(self.success_head, prog_states).float().squeeze(-1)
        object_box = self._per_sample(self.object_box_head, obj_states).float()
        subtask_embedding = self._per_sample(
            lambda h: F.normalize(self.subtask_head(h), dim=-1), subtask_states
        ).float()

        progress = convert_bins_to_continuous(progress_logits)
        head_dtype = self.success_head[0].weight.dtype
        success_probability = torch.sigmoid(success_logits.to(head_dtype)).float()

        prim_embeds = self.primitive_embeddings.to(device=subtask_embedding.device, dtype=torch.float32)
        subtask_scores = subtask_embedding @ prim_embeds.T
        subtask_indices = subtask_scores.argmax(dim=-1)

        return RoboProgressOutput(
            progress=progress,
            success_probability=success_probability,
            object_box=object_box,
            subtask_scores=subtask_scores,
            subtask_indices=subtask_indices,
        )

    def _run_backbone(
        self,
        inputs: dict[str, Any],
        *,
        region_token_id: int | None = None,
        region_values: Tensor | None = None,
    ) -> Tensor:
        hook = None
        if region_values is not None:
            if region_token_id is None:
                raise ValueError("region_token_id must be provided when region_values is set")
            positions = inputs["input_ids"] == region_token_id

            def fill(_module: nn.Module, _args: Any, output: Tensor) -> Tensor:
                patched = output.clone()
                patched[positions] = region_values.to(patched.dtype)
                return patched

            hook = self.model.get_input_embeddings().register_forward_hook(fill)
        try:
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        finally:
            if hook is not None:
                hook.remove()
        return (
            outputs.hidden_states[-1]
            if getattr(outputs, "hidden_states", None)
            else outputs.last_hidden_state
        )

    def _compute_region_values(
        self,
        inputs: dict[str, Any],
        boxes: Tensor,
        *,
        merge: int,
        patch: int,
        temporal: int,
    ) -> Tensor:
        grid = inputs["image_grid_thw"]
        flat_boxes = boxes.reshape(-1, 4).float()
        min_w = 1.0 / (grid[:, 2] // merge).float()
        min_h = 1.0 / (grid[:, 1] // merge).float()
        regions = region_boxes(
            flat_boxes,
            min_w.to(flat_boxes.device),
            min_h.to(flat_boxes.device),
            context_scale=self.config.region_context_scale,
        )
        feats = encode_zoom_regions(
            self.model.visual,
            inputs["pixel_values"],
            grid,
            regions,
            merge=merge,
            patch=patch,
            temporal=temporal,
            zoom_tokens=self.config.region_zoom_tokens,
            region_grid=self.config.region_grid,
        )
        dtype = self.model.get_input_embeddings().weight.dtype
        values = feats.to(dtype) + self.region_tokens.extras(regions).unsqueeze(2)
        return values.reshape(-1, values.shape[-1])

    @staticmethod
    def _extract_token_states(hidden: Tensor, input_ids: Tensor, token_id: int) -> Tensor:
        """Extract ``[B, T, H]`` hidden states at all occurrences of ``token_id`` in each sequence."""
        mask = input_ids == token_id
        counts = mask.sum(dim=-1)
        if (counts == 0).any():
            raise ValueError(f"Expected token id {token_id} in every sequence")
        if not torch.all(counts == counts[0]):
            raise ValueError(f"Expected equal token counts across batch for token id {token_id}")
        return hidden[mask].reshape(input_ids.shape[0], int(counts[0].item()), hidden.shape[-1])

    @staticmethod
    def _per_sample(head: Any, states: Tensor) -> Tensor:
        """Apply ``head`` per sample to match bf16 rounding of upstream training/evaluation."""
        return torch.stack([head(sample) for sample in states])
