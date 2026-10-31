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

"""Shared pieces for running transformers Qwen-VL models under `torch.export` on a fixed image grid.

A Qwen-VL vision tower turns the image grid (`image_grid_thw`) into Python ints on every call, which `torch.export`
cannot trace. A robot's cameras keep their sizes, so what the tower derives from the grid can be computed once, in
eager mode. `FixedImageGrid` holds it. With `torch.compile`, it needs `torch.no_grad()`, not `torch.inference_mode()`.

`batch` is what the policy's preprocessor returns, and `noise` has the shape `(batch_size, chunk_size, max_action_dim)`:

```python
import torch
from torch import nn

from lerobot.policies.common.qwen_vision import FixedImageGrid


class Predict(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = policy

    def forward(self, noise, tensors):
        return self.policy.predict_action_chunk({**batch, **tensors}, noise=noise, vision_grid=grid)


# EO-1 has a `vlm_backbone`. For a LoRA policy, look in `policy.get_base_model()`.
visual = getattr(policy.model, "vlm_backbone", policy).model.visual
grid = FixedImageGrid.build(visual, batch["image_grid_thw"])
# All that these policies read. Any other tensor of `batch`, such as `action`, would become an input of the program.
prompt = ["input_ids", "attention_mask", "mm_token_type_ids", "moe_token_types"]
others = ["pixel_values", "image_grid_thw", "observation.state"]
others += ["proprioception", "agent_pos_mask", "dof_mask"]  # WALL-X and Wall-OSS 0.5
tensors = {name: batch[name] for name in prompt + others if name in batch}
# Later prompts can be up to 64 tokens longer. Wall-OSS 0.5 needs that, because its prompt holds the state as text.
length = {1: torch.export.Dim.AUTO(max=batch["input_ids"].shape[1] + 64)}
shapes = {name: length if name in prompt else None for name in tensors}
with torch.no_grad():  # or `run_decompositions` fails for WALL-X before PyTorch 2.16
    program = torch.export.export(Predict(), (noise, tensors), dynamic_shapes=(None, shapes), strict=False)
program = program.run_decompositions({})  # or `torch.export.save` fails for WALL-X
program.example_inputs = None  # or a saved program holds the tensors of `batch`; AOTInductor needs them
```

The program is for images of this grid. Run it under `torch.no_grad()` too, or it tracks gradients. WALL-X takes other
prompt lengths from PyTorch 2.10 on.

The program checks its inputs, as the policy does. ExecuTorch 1.7 lowers a saved program in an environment with PyTorch
2.16, and drops the checks. Such a program can return actions for a wrong batch, so check each batch first: the image
grid is `grid.grid_thw`, and each prompt has as many image, state and action tokens as at the export. EO-1 and Wall-OSS
0.5 also need the action tokens in one block, as far from the end of the prompt as at the export, so pad on the left.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import torch
from torch import Tensor, nn

from lerobot.utils.import_utils import _transformers_available

if TYPE_CHECKING or _transformers_available:
    from transformers import PretrainedConfig
    from transformers.exporters.utils import precompute_export_inputs
    from transformers.utils import torch_compilable_check
else:
    PretrainedConfig = None
    precompute_export_inputs = None
    torch_compilable_check = None


def check_batch(condition: Tensor | bool, message: str | Callable[[], str]) -> None:
    """Raise a ValueError unless `condition` holds.

    `torch.export` with `strict=False` keeps the check, unless `TRANSFORMERS_DISABLE_TORCH_CHECK=1` is set.
    """
    # Before PyTorch 2.12, `is_exporting` is also true under `torch.compile`.
    if torch.compiler.is_exporting() and not torch.compiler.is_dynamo_compiling():
        # An int, because PyTorch before 2.12 cannot save a program that reads a bool from a tensor.
        torch_compilable_check((~torch.as_tensor(condition)).sum().item() == 0, message)
    elif not torch.as_tensor(condition).all():
        raise ValueError(message() if callable(message) else message)


@dataclass
class FixedImageGrid:
    """An image grid, and what a vision tower derives from it: `visual(pixel_values, None, **grid.tower_inputs)`."""

    grid_thw: list[list[int]]
    tower_inputs: dict[str, Any]

    @classmethod
    def build(cls, visual: nn.Module, grid_thw: Tensor) -> Self:
        """Compute what `visual` derives from `grid_thw`; this reads the grid on the host."""
        inputs: dict[str, Any] = {"grid_thw": grid_thw}
        precompute_export_inputs(visual, inputs)
        if inputs["max_seqlen"] is not None:
            raise ValueError("A fixed image grid needs SDPA or eager attention, not flash attention.")
        # Attention reads its chunk lengths as Python ints, which export can trace for an array, not for a tensor.
        tower_inputs = {
            name: value.cpu().numpy() if name.endswith("seqlens") else value.to(visual.device)
            for name, value in inputs.items()
            if name != "grid_thw" and value is not None
        }
        return cls(grid_thw.tolist(), tower_inputs)

    def check(self, image_grid_thw: Tensor) -> None:
        """Refuse a batch whose images have other sizes than this grid."""
        grid_thw = torch.tensor(self.grid_thw, device=image_grid_thw.device)
        check_batch(
            image_grid_thw.shape == grid_thw.shape and (image_grid_thw == grid_thw).all(),
            lambda: f"The vision grid is for images of {self.grid_thw}, but the batch has {image_grid_thw.tolist()}.",
        )


def qwen_image_rope_positions(
    input_ids: Tensor,
    attention_mask: Tensor | None,
    image_grid_thw: list[list[int]],
    config: PretrainedConfig,
) -> Tensor:
    """The 3D rope positions of Qwen-VL `get_rope_index` for still images, with tensor ops only.

    Text tokens count up by one. An image's tokens get `(start, start + row, start + col)` and move the next start by
    `max(rows, cols)`. Padding, which no token attends to, gets 0. `image_grid_thw` lists the (t, h, w) grid of every
    image in `input_ids` as Python ints, also of one that `attention_mask` hides. The positions equal `get_rope_index`
    on the grids of the visible images, if each of them follows its own visible vision start token.
    """
    if not image_grid_thw or any(frames != 1 for frames, _, _ in image_grid_thw):
        raise ValueError(f"An image needs a grid of one frame, (1, height, width), but got {image_grid_thw}.")
    spatial_merge_size = config.vision_config.spatial_merge_size
    device = input_ids.device
    valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    is_image = input_ids == config.image_token_id

    # Per image token: its (t, h, w) offset, and on the last token of an image how far it moves the next start.
    offsets, advances = [], []
    for _, h, w in image_grid_thw:
        h, w = h // spatial_merge_size, w // spatial_merge_size
        rows = torch.arange(h, device=device).repeat_interleave(w)
        cols = torch.arange(w, device=device).repeat(h)
        offsets.append(torch.stack([torch.zeros_like(rows), rows, cols]))
        advance = torch.zeros(h * w, dtype=torch.long, device=device)
        advance[-1] = max(h, w)
        advances.append(advance)

    steps = torch.ones_like(input_ids).masked_scatter(is_image, torch.cat(advances)) * valid
    start = steps.cumsum(dim=1) - steps
    image_offsets = start.new_zeros(3, *start.shape).masked_scatter(is_image, torch.cat(offsets, dim=1))
    return (start + image_offsets).masked_fill(~valid, 0)
