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

"""Shared pieces for running transformers Qwen-VL models under `torch.export` on a fixed image grid."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from lerobot.utils.import_utils import _transformers_available

if TYPE_CHECKING or _transformers_available:
    from transformers import PretrainedConfig
else:
    PretrainedConfig = None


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
    position_ids = torch.stack([start, start, start])
    image_offsets = torch.zeros_like(position_ids).masked_scatter(
        is_image.expand_as(position_ids), torch.cat(offsets, dim=1)
    )
    return (position_ids + image_offsets).masked_fill(~valid, 0)
