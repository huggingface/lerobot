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

"""The two pieces of the pi0.5 adapter's `text_step` that need no weights.

Both are pure tensor plumbing, and both are the kind of thing a real forward pass would accept
without complaint while quietly producing the wrong answer: a mask that lets text attend to a
padded camera, or a cache assembled in the wrong order. Asserted exactly here, where the expected
tensor can be written out by hand. The forward pass itself is in
`tests/policies/pi0_pi05/test_pi05_unified_cache.py`.
"""

import torch

from lerobot.inference.unified_cache.adapters.pi05 import PI05UnifiedCacheAdapter

_att_2d = PI05UnifiedCacheAdapter._text_att_2d
_joined = PI05UnifiedCacheAdapter._joined_layer


def test_the_mask_spans_the_prefix_the_past_text_and_the_new_tokens():
    mask = _att_2d(torch.ones(2, 6, dtype=torch.bool), new_len=3, past_text=4)

    assert mask.shape == (2, 3, 6 + 4 + 3)
    assert mask.dtype == torch.bool


def test_the_first_tokens_of_a_request_attend_over_the_prefix_and_themselves():
    mask = _att_2d(torch.ones(1, 2, dtype=torch.bool), new_len=3, past_text=0)

    expected = torch.tensor(
        [
            # prefix | causal within the block being fed
            [True, True, True, False, False],
            [True, True, True, True, False],
            [True, True, True, True, True],
        ]
    )
    assert torch.equal(mask[0], expected)


def test_a_later_token_attends_over_everything_the_request_already_said():
    mask = _att_2d(torch.ones(1, 2, dtype=torch.bool), new_len=1, past_text=3)

    # prefix | this request's own cached tokens | itself
    assert torch.equal(mask[0], torch.tensor([[True, True, True, True, True, True]]))


def test_padded_prefix_positions_stay_masked():
    # A checkpoint with a configured-but-absent camera pads the prefix. Attending over those
    # positions would mix a zero image into every answer, which reads as a plausible answer about
    # a camera that was never there.
    pad_masks = torch.tensor([[True, True, False, False]])

    mask = _att_2d(pad_masks, new_len=2, past_text=1)

    assert torch.equal(mask[0, :, :4], pad_masks.expand(2, 4))
    assert mask[:, :, 4].all()  # the request's own cached token is always visible


def test_each_batch_element_keeps_its_own_padding():
    pad_masks = torch.tensor([[True, True, True], [True, False, False]])

    mask = _att_2d(pad_masks, new_len=1, past_text=0)

    assert torch.equal(mask[0, 0, :3], pad_masks[0])
    assert torch.equal(mask[1, 0, :3], pad_masks[1])


def test_the_first_step_hands_over_the_prefix_layer_untouched():
    keys, values = torch.zeros(1, 2, 5, 4), torch.ones(1, 2, 5, 4)
    sliding = torch.tensor(7)

    joined = _joined((keys, values, sliding), None, 0)

    assert joined[0] is keys and joined[1] is values and joined[2] is sliding


def test_a_later_step_appends_the_requests_block_after_the_prefix():
    # Order matters and is unchecked downstream: the mask and the position ids are both written
    # against prefix-then-text, so a swap here silently decodes against a shuffled context.
    prefix_keys, prefix_values = torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4)
    text_keys, text_values = torch.ones(1, 2, 3, 4), torch.full((1, 2, 3, 4), 2.0)

    keys, values, sliding = _joined(
        (prefix_keys, prefix_values, torch.tensor(7)), [(text_keys, text_values)], 0
    )

    assert keys.shape == (1, 2, 8, 4)
    assert torch.equal(keys[:, :, :5], prefix_keys) and torch.equal(keys[:, :, 5:], text_keys)
    assert torch.equal(values[:, :, 5:], text_values)
    assert sliding.item() == 7  # whatever the layer declared about its window survives the join


def test_each_layer_is_joined_with_its_own_block():
    prefix = [(torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 4), None) for _ in range(3)]
    text_kv = [(torch.full((1, 1, 1, 4), float(index)), torch.zeros(1, 1, 1, 4)) for index in range(3)]

    for index, layer in enumerate(prefix):
        keys, _values, _sliding = _joined(layer, text_kv, index)
        assert keys[:, :, 2:].flatten()[0].item() == float(index)
