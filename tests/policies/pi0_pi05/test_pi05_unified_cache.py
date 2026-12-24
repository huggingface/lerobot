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

"""A shared pi0.5 prefix against a real forward pass.

The scheduling and the bookkeeping are covered on CPU in `tests/unified_cache/`. What needs weights
is the pair of claims the adapter's `text_step` makes, and both are properties of the wiring rather
than of the numbers:

- Decoding against a prefix the action head built gives the *same tokens* as decoding against a
  prefix built privately for the request. That is what makes removing the duplicate prefill a
  scheduling change rather than an accuracy change.
- Decoding does not disturb the prefix, so the next action call on the same frame is unaffected.
  A `DynamicCache` handed to a transformer is appended to in place, so this is one line away from
  being false, and it would be false *silently*.

Both are asserted bit-exactly. Closeness would hide exactly the kind of transcription error this
file exists to catch. Random weights and a 28-pixel image for the same reason as
`test_pi05_kv_reuse.py`: the properties are structural.
"""

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.kv_reuse import KVReuseConfig, KVReusePolicy, ReuseLevel
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.unified_cache import UnifiedCachePolicy
from lerobot.policies.unified_cache.text_decode import TextRequest, decode_one
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from lerobot.utils.random_utils import set_seed
from tests.utils import DEVICE

TOP = "observation.images.top"
WRIST = "observation.images.wrist"
RESOLUTION = (28, 28)  # SigLIP's patch is 14, so 2 x 2 = 4 tokens per camera
CHUNK_SIZE = 4
ACTION_DIM = 7
STATE_DIM = 14
PROMPT_LENGTH = 5
MAX_NEW_TOKENS = 4


@pytest.fixture(scope="module", autouse=True)
def deterministic_kernels():
    """Hold each op to one kernel choice for the length of this module.

    Two builds of the same prefix differ by ~3e-7 on this backend if it is free to pick a
    different reduction order, and a greedy argmax can turn that into a different token. The
    exactness claimed here is about the computation, so the backend has to be pinned for it to be
    testable at all.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture(scope="module")
def policy():
    set_seed(42)
    config = PI05Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        image_resolution=RESOLUTION,
        chunk_size=CHUNK_SIZE,
        n_action_steps=2,
        num_inference_steps=2,
        max_action_dim=ACTION_DIM,
        max_state_dim=STATE_DIM,
        input_features={
            TOP: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *RESOLUTION)),
            WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *RESOLUTION)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    )
    with torch.device(DEVICE):  # initialising this many weights on the CPU takes ~30s
        return PI05Policy(config).eval()


def _image(camera_seed: int, shift: float) -> torch.Tensor:
    """A deterministic image, so two calls can be byte-identical by construction."""
    pixels = torch.linspace(0, 1, 3 * RESOLUTION[0] * RESOLUTION[1])
    image = (pixels + 0.37 * camera_seed).remainder(1.0).reshape(1, 3, *RESOLUTION)
    return (image + shift).clamp(0.0, 1.0).to(DEVICE)


def _batch(*, top_shift=0.0, wrist_shift=0.0, prompt_token=11, task="lift the block"):
    return {
        TOP: _image(0, top_shift),
        WRIST: _image(1, wrist_shift),
        OBS_STATE: torch.zeros(1, STATE_DIM, device=DEVICE),
        OBS_LANGUAGE_TOKENS: torch.tensor([[2, prompt_token, 12, 13, 1]], device=DEVICE),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, PROMPT_LENGTH, dtype=torch.bool, device=DEVICE),
        "task": [f"Task: {task}, State: {prompt_token} 4 7;\nAction: "],
    }


def _noise() -> torch.Tensor:
    # Fixed, so a comparison against the reference path measures the prefix and not the sampler.
    return torch.linspace(-1, 1, CHUNK_SIZE * ACTION_DIM).reshape(1, CHUNK_SIZE, ACTION_DIM).to(DEVICE)


def _prompt() -> torch.Tensor:
    return torch.tensor([[2, 105, 2004]], device=DEVICE)


def _decode_over(adapter, prefix, *, tokens=MAX_NEW_TOKENS) -> list[int]:
    """Greedily decode a fixed prompt over one prefix, returning the token ids."""
    request = TextRequest(prompt_ids=_prompt(), max_new_tokens=tokens)
    for _ in range(tokens):
        decode_one(adapter, prefix, request)
    return request.tokens


def _build_prefix(adapter, batch):
    """Build a prefix privately for a caller, the way an unshared text request would have to."""
    observation = adapter.to_obs(batch)
    return adapter.build_prefix(adapter.embed_views(observation), observation)


def test_a_shared_prefix_decodes_what_a_private_one_would(policy):
    # The claim behind the saving: dropping the second prefill does not change the answer.
    wrapped = UnifiedCachePolicy(policy)
    batch = _batch()
    wrapped.predict_action_chunk(batch, noise=_noise())

    request = wrapped.submit_text(_prompt(), MAX_NEW_TOKENS)
    wrapped.worker.drain_text()

    assert request.tokens == _decode_over(wrapped.adapter, _build_prefix(wrapped.adapter, batch))
    assert len(request.tokens) == MAX_NEW_TOKENS


def test_a_different_frames_prefix_decodes_differently(policy):
    # The negative control. Without it, a decode that ignored the prefix entirely would pass every
    # sharing test in this file.
    adapter = UnifiedCachePolicy(policy).adapter

    first = _decode_over(adapter, _build_prefix(adapter, _batch()))
    second = _decode_over(adapter, _build_prefix(adapter, _batch(top_shift=0.4, prompt_token=21)))

    assert first != second


def test_decoding_text_does_not_disturb_the_prefix(policy):
    # The prefix is read by the action head on this same frame. A decode that let the attention
    # layers append into it would make the next action attend over this request's text.
    wrapped = UnifiedCachePolicy(policy)
    batch = _batch()
    noise = _noise()
    before = wrapped.predict_action_chunk(batch, noise=noise)
    prefix = wrapped.store.latest().kv

    wrapped.submit_text(_prompt(), MAX_NEW_TOKENS)
    wrapped.worker.drain_text()
    after = wrapped.adapter.run_action(prefix, wrapped.adapter.to_obs(batch), noise)

    torch.testing.assert_close(after, before, rtol=0, atol=0)


def test_text_decoded_twice_over_one_prefix_is_reproducible(policy):
    # Two requests on the same frame must not see each other: each owns its KV block, and the only
    # shared object is read-only.
    adapter = UnifiedCachePolicy(policy).adapter
    prefix = _build_prefix(adapter, _batch())

    assert _decode_over(adapter, prefix) == _decode_over(adapter, prefix)


def test_the_logits_cover_the_checkpoints_own_vocabulary(policy):
    adapter = UnifiedCachePolicy(policy).adapter
    prefix = _build_prefix(adapter, _batch())

    logits, text_kv = adapter.text_step(prefix, None, _prompt())

    vocab_size = policy.model.paligemma_with_expert.paligemma.lm_head.weight.shape[0]
    assert logits.shape == (1, vocab_size)
    # The request's own block carries its own tokens only -- not the prefix's, which it would
    # otherwise pin a full copy of for its lifetime.
    assert text_kv[0][0].shape[2] == _prompt().shape[1]


def test_actions_are_bit_identical_to_the_unwrapped_policy(policy):
    wrapped = UnifiedCachePolicy(policy)
    batch = _batch()
    noise = _noise()
    expected = policy.predict_action_chunk(batch, noise=noise)

    actual = wrapped.predict_action_chunk(batch, noise=noise)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_one_prefix_serves_every_consumer_of_a_frame(policy):
    # The saving itself: three consumers, one prefill. Run as separate calls this would be three
    # vision-tower passes and three prefix forwards over identical bytes.
    wrapped = UnifiedCachePolicy(policy)
    wrapped.predict_action_chunk(_batch(), noise=_noise())

    first = wrapped.submit_text(_prompt(), MAX_NEW_TOKENS)
    second = wrapped.submit_text(_prompt(), MAX_NEW_TOKENS)
    wrapped.worker.drain_text()

    assert wrapped.prefills == 1
    assert first.tokens == second.tokens  # same prefix, same prompt, same answer
    assert wrapped.store.live_versions() == 1  # both references released


def test_a_request_keeps_reading_the_frame_it_was_submitted_on(policy):
    # A question asked on frame N is about frame N, even if a new frame arrives mid-answer.
    wrapped = UnifiedCachePolicy(policy, text_token_budget=1)
    first = _batch()
    wrapped.predict_action_chunk(first, noise=_noise())
    request = wrapped.submit_text(_prompt(), MAX_NEW_TOKENS)
    wrapped.tick()

    wrapped.predict_action_chunk(_batch(top_shift=0.4, prompt_token=21), noise=_noise())
    wrapped.worker.drain_text()

    assert wrapped.prefills == 2
    assert request.tokens == _decode_over(wrapped.adapter, _build_prefix(wrapped.adapter, first))


def test_select_action_serves_the_chunk_the_policy_would_have_produced(policy):
    wrapped = UnifiedCachePolicy(policy)
    batch = _batch()
    noise = _noise()
    expected = policy.predict_action_chunk(batch, noise=noise)

    served = torch.stack([wrapped.select_action(batch, noise=noise) for _ in range(2)], dim=1)

    assert wrapped.count_queued_actions() == 0  # n_action_steps=2, both served
    assert wrapped.prefills == 1
    torch.testing.assert_close(served, expected[:, :2], rtol=0, atol=0)


def test_stacking_on_inter_frame_reuse_shares_the_replayed_prefix(policy):
    # The two optimisations compose: inter-frame reuse decides what to rebuild, and whatever
    # prefix the decision ended up using is the one text reads. A replay is not a new prefill.
    reuse = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    wrapped = UnifiedCachePolicy(reuse)
    batch = _batch()
    noise = _noise()
    expected = policy.predict_action_chunk(batch, noise=noise)

    first = wrapped.predict_action_chunk(batch, noise=noise)
    second = wrapped.predict_action_chunk(batch, noise=noise)
    request = wrapped.submit_text(_prompt(), MAX_NEW_TOKENS)
    wrapped.worker.drain_text()

    assert reuse.last_level is ReuseLevel.L0
    assert wrapped.prefills == 1
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    assert request.tokens == _decode_over(wrapped.adapter, _build_prefix(wrapped.adapter, batch))
