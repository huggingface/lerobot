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

from collections import Counter

import pytest
import torch

pytest.importorskip("transformers")

from transformers import DynamicCache  # noqa: E402
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer  # noqa: E402

from lerobot.policies.ora.action_runtime_ora import ReplayCache  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@torch.inference_mode()
def test_replay_uses_live_inputs_and_state_across_eviction_and_resize():
    def cache():
        c = DynamicCache()
        c.layers = [DynamicLayer(), LinearAttentionLayer()]
        c.layers[1].update_recurrent_state(torch.zeros(1, device="cuda"))
        return c

    def decode(x, mask, padding, pos, cache):
        tokens = (x + pos).unsqueeze(1)
        keys, values = cache.layers[0].update(tokens, 2 * tokens)
        state = cache.layers[1].recurrent_states[0]
        state.add_(x.mean())
        return (keys + values).masked_fill(~mask[..., -1:, :].transpose(-2, -1), 0).mean() + state

    candidate, reference = cache(), cache()
    replay, stats = ReplayCache(candidate, [0]), Counter()

    def step(n, value, keep, eligible):
        seen = reference.layers[0].get_seq_length()
        x = torch.full((1, n, 1), value, device="cuda", dtype=torch.float32)
        pos = torch.full_like(x, value + 1)
        mask = torch.ones((1, 1, n, seen + n), device="cuda", dtype=torch.bool)
        mask[..., -1] = value % 2 == 0
        expected = decode(x, mask, None, pos, reference)
        actual = replay.run(decode, x, mask, pos, candidate, eligible, stats)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if not keep:
            for c in (candidate, reference):
                c.layers[0].crop(-n)

    step(3, 1, True, False)  # kept opening context
    for value in (2, 3, 4):
        step(1, value, False, True)
    assert stats["captures"] == 1 and stats["replays"] == 2
    step(2047, 5, False, False)  # cross the initial KV allocation, then evict back to the old length
    assert not replay.graphs
    for value in (6, 7, 8):
        step(1, value, False, True)
    assert stats["captures"] == 2 and stats["replays"] == 4
