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

"""What the policies run on a fixed image grid must match the stock transformers code."""

import pytest
import torch

pytest.importorskip("transformers")

from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig  # noqa: E402
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (  # noqa: E402
    Qwen2_5_VLModel,
)

from lerobot.policies.common.qwen_vision import qwen_image_rope_positions  # noqa: E402
from tests.policies.common.fixed_grid_checks import data_dependent_nodes  # noqa: E402

IMAGE_TOKEN_ID = 99
VISION_START_ID, VISION_END_ID = 97, 98


def _tiny_config() -> Qwen2_5_VLConfig:
    config = Qwen2_5_VLConfig(
        vision_config={
            "depth": 4,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 48,
            "fullatt_block_indexes": [1, 3],
            "window_size": 112,
        },
        text_config={"hidden_size": 48, "num_hidden_layers": 1, "num_attention_heads": 2, "vocab_size": 128},
        image_token_id=IMAGE_TOKEN_ID,
        vision_start_token_id=VISION_START_ID,
        vision_end_token_id=VISION_END_ID,
    )
    config.vision_config._attn_implementation = "sdpa"
    return config


# A boolean-mask read also gets an unbacked shape; a write keeps its shape, so only the mask check sees it.
def test_data_dependent_nodes_finds_a_boolean_mask_write():
    class MaskedWrite(torch.nn.Module):
        def forward(self, x):
            return x.index_put((x > 0,), x.new_zeros(()))

    program = torch.export.export(MaskedWrite(), (torch.randn(4),), strict=False)
    assert data_dependent_nodes(program) == ["aten.index_put.default with a boolean mask"]


@pytest.mark.parametrize("hidden_images", [0, 1])
def test_image_rope_positions_match_stock(hidden_images):
    model = Qwen2_5_VLModel._from_config(_tiny_config())
    grids = [[1, 4, 6], [1, 4, 4], [1, 6, 2]]
    text = lambda n: list(range(1, n + 1))  # noqa: E731
    image = lambda t, h, w: [VISION_START_ID, *[IMAGE_TOKEN_ID] * (t * h * w // 4), VISION_END_ID]  # noqa: E731
    rows = [
        text(3) + image(*grids[0]) + text(2) + image(*grids[1]) + text(4),
        text(1) + image(*grids[2]) + text(2),
    ]
    length = max(map(len, rows)) + 1
    input_ids = torch.zeros(len(rows), length, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, row in enumerate(rows):  # right padding for the first prompt, left padding for the second
        span = slice(0, len(row)) if i == 0 else slice(length - len(row), length)
        input_ids[i, span] = torch.tensor(row)
        attention_mask[i, span] = 1
    # The image after a hidden one still gets its own grid.
    attention_mask[0, 3 : 3 + hidden_images * len(image(*grids[0]))] = 0

    expected, _ = model.get_rope_index(
        input_ids,
        (input_ids == IMAGE_TOKEN_ID).int(),
        image_grid_thw=torch.tensor(grids[hidden_images:]),
        attention_mask=attention_mask,
    )
    position_ids = qwen_image_rope_positions(input_ids, attention_mask, grids, _tiny_config())
    assert torch.equal(position_ids, expected)
    everything = qwen_image_rope_positions(input_ids, torch.ones_like(input_ids), grids, _tiny_config())
    assert torch.equal(qwen_image_rope_positions(input_ids, None, grids, _tiny_config()), everything)
