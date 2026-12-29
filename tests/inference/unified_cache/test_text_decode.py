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

import pytest
import torch

from lerobot.inference.unified_cache.text_decode import TextRequest, decode_one
from tests.inference.unified_cache.fakes import FakeAdapter, FakePolicy, prompt


def _adapter():
    return FakeAdapter(FakePolicy())


def test_a_request_with_no_budget_is_refused():
    # It would be submitted, never scheduled, and report itself finished, so the caller would wait
    # on an answer that was never going to come.
    with pytest.raises(ValueError, match="max_new_tokens must be positive"):
        TextRequest(prompt_ids=prompt(1), max_new_tokens=0)


def test_pending_counts_down_as_tokens_arrive():
    adapter = _adapter()
    request = TextRequest(prompt_ids=prompt(1, 2), max_new_tokens=3)
    prefix = torch.tensor([4.0])

    assert request.pending == 3
    decode_one(adapter, prefix, request)

    assert request.pending == 2
    assert len(request.tokens) == 1


def test_the_prompt_is_fed_once_and_then_one_token_per_step():
    adapter = _adapter()
    request = TextRequest(prompt_ids=prompt(5, 6, 7), max_new_tokens=3)
    prefix = torch.tensor([2.0])

    for _ in range(3):
        decode_one(adapter, prefix, request)

    assert adapter.fed[0] == [5, 6, 7]
    assert adapter.fed[1] == [request.tokens[0]]
    assert adapter.fed[2] == [request.tokens[1]]


def test_decode_one_returns_the_token_it_appended():
    adapter = _adapter()
    request = TextRequest(prompt_ids=prompt(1), max_new_tokens=2)

    token = decode_one(adapter, torch.tensor([3.0]), request)

    assert request.tokens == [token]


def test_the_shared_prefix_is_not_modified():
    # The property that makes sharing safe at all: the action head reads this same object on this
    # frame, and other requests may be decoding against it at the same time.
    adapter = _adapter()
    request = TextRequest(prompt_ids=prompt(1, 2), max_new_tokens=4)
    prefix = torch.tensor([9.0])

    for _ in range(4):
        decode_one(adapter, prefix, request)

    assert torch.equal(prefix, torch.tensor([9.0]))


def test_a_shared_prefix_decodes_the_same_tokens_as_a_private_one():
    # This is the claim the whole feature rests on: sharing changes the schedule, not the answer.
    shared = torch.tensor([7.0])
    private = torch.tensor([7.0])

    over_shared = TextRequest(prompt_ids=prompt(3, 1), max_new_tokens=5)
    over_private = TextRequest(prompt_ids=prompt(3, 1), max_new_tokens=5)
    for _ in range(5):
        decode_one(_adapter(), shared, over_shared)
    for _ in range(5):
        decode_one(_adapter(), private, over_private)

    assert over_shared.tokens == over_private.tokens


def test_a_different_frames_prefix_decodes_differently():
    # The negative control for the test above: if the decode did not actually depend on the
    # prefix, every sharing bug in this suite would pass.
    first = TextRequest(prompt_ids=prompt(3, 1), max_new_tokens=4)
    second = TextRequest(prompt_ids=prompt(3, 1), max_new_tokens=4)
    for _ in range(4):
        decode_one(_adapter(), torch.tensor([7.0]), first)
    for _ in range(4):
        decode_one(_adapter(), torch.tensor([8.0]), second)

    assert first.tokens != second.tokens


def test_the_requests_own_kv_block_accumulates():
    adapter = _adapter()
    request = TextRequest(prompt_ids=prompt(1, 1), max_new_tokens=3)

    for _ in range(3):
        decode_one(adapter, torch.tensor([1.0]), request)

    assert request.text_kv == [1, 1, *request.tokens[:-1]]
