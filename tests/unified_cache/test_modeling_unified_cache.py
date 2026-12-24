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

from conftest import CHUNK, N_ACTION_STEPS, FakeAdapter, FakePolicy, make_batch, prompt
from lerobot.policies.kv_reuse import KVReuseConfig, KVReusePolicy
from lerobot.policies.unified_cache import UnifiedCachePolicy
from lerobot.policies.unified_cache.text_decode import TextRequest, decode_one


def _noise():
    return torch.full((1, CHUNK, 2), 0.25)


def test_actions_match_the_unwrapped_policy(make_wrapped):
    # Sharing a prefix changes the schedule, not the arithmetic. If this drifts, every latency
    # number is measuring a different model.
    wrapped = make_wrapped()
    batch = make_batch(shift=1.0, state=0.5)
    noise = _noise()

    actions = wrapped.predict_action_chunk(batch, noise=noise)

    assert torch.equal(actions, FakePolicy().predict_action_chunk(batch, noise=noise))


def test_one_decision_publishes_one_prefix(make_wrapped):
    wrapped = make_wrapped()

    for step in range(3):
        wrapped.predict_action_chunk(make_batch(shift=float(step)))

    assert wrapped.prefills == 3
    assert wrapped.adapter.build_prefix_calls == 3


def test_text_consumers_do_not_add_prefills(make_wrapped):
    # The saving, in one assertion: three consumers of one frame, one prefix built. Run as
    # separate calls this would be three.
    wrapped = make_wrapped()
    wrapped.predict_action_chunk(make_batch(shift=1.0))

    wrapped.submit_text(prompt(1, 2), 4)
    wrapped.submit_text(prompt(3, 4), 4)
    wrapped.worker.drain_text()

    assert wrapped.prefills == 1
    assert wrapped.adapter.build_prefix_calls == 1
    assert wrapped.adapter.embed_views_calls == 1


def test_text_reads_the_same_prefix_the_action_head_used(make_wrapped):
    # The correctness property behind the saving: the shared prefix answers exactly what a prefix
    # built privately for this request would have answered.
    wrapped = make_wrapped()
    batch = make_batch(shift=2.0, state=0.5)
    wrapped.predict_action_chunk(batch)

    request = wrapped.submit_text(prompt(5, 6), 4)
    wrapped.worker.drain_text()

    private = FakeAdapter(FakePolicy())
    observation = private.to_obs(batch)
    prefix = private.build_prefix(private.embed_views(observation), observation)
    reference = TextRequest(prompt_ids=prompt(5, 6), max_new_tokens=4)
    for _ in range(4):
        decode_one(private, prefix, reference)
    assert request.tokens == reference.tokens


def test_text_does_not_disturb_the_next_decision(make_wrapped):
    wrapped = make_wrapped()
    batch = make_batch(shift=1.0, state=0.5)
    noise = _noise()
    before = wrapped.predict_action_chunk(batch, noise=noise)

    wrapped.submit_text(prompt(1, 2), 6)
    wrapped.tick()
    after = wrapped.predict_action_chunk(batch, noise=noise)

    assert torch.equal(before, after)


def test_text_before_any_decision_is_refused(make_wrapped):
    wrapped = make_wrapped()

    with pytest.raises(RuntimeError, match="before any prefix was published"):
        wrapped.submit_text(prompt(1), 4)


def test_select_action_serves_a_chunk_from_one_decision(make_wrapped):
    wrapped = make_wrapped()
    batch = make_batch(shift=1.0)

    for _ in range(N_ACTION_STEPS):
        wrapped.select_action(batch)

    assert wrapped.prefills == 1
    assert wrapped.count_queued_actions() == 0

    wrapped.select_action(batch)
    assert wrapped.prefills == 2


def test_select_action_matches_the_chunk_it_came_from(make_wrapped):
    wrapped = make_wrapped()
    batch = make_batch(shift=1.0, state=0.5)
    noise = _noise()
    chunk = FakePolicy().predict_action_chunk(batch, noise=noise)

    action = wrapped.select_action(batch, noise=noise)

    assert torch.equal(action, chunk[:, 0])


def test_reset_abandons_text_and_drops_every_prefix(make_wrapped):
    wrapped = make_wrapped(text_token_budget=2)
    wrapped.predict_action_chunk(make_batch(shift=1.0))
    request = wrapped.submit_text(prompt(1), 8)

    wrapped.reset()

    assert request.done and request.pending > 0
    assert wrapped.store.latest() is None
    assert wrapped.store.live_versions() == 0
    assert wrapped.policy.resets == 1


def test_reset_clears_the_action_queue(make_wrapped):
    wrapped = make_wrapped()
    wrapped.select_action(make_batch(shift=1.0))
    assert wrapped.count_queued_actions() > 0

    wrapped.reset()

    assert wrapped.count_queued_actions() == 0


def test_dropping_queued_actions_forwards_to_the_policy(make_wrapped):
    wrapped = make_wrapped()
    wrapped.select_action(make_batch(shift=1.0))

    wrapped.drop_queued_actions()

    assert wrapped.count_queued_actions() == 0
    assert wrapped.policy.drops == 1


def test_a_text_request_survives_the_next_decision(make_wrapped):
    # Mid-answer, a new frame arrives. The request keeps reading the frame it was asked about,
    # and the new frame is what the action head gets.
    wrapped = make_wrapped(text_token_budget=2)
    first = make_batch(shift=1.0)
    wrapped.predict_action_chunk(first)
    request = wrapped.submit_text(prompt(1, 2), 4)
    wrapped.tick()

    wrapped.predict_action_chunk(make_batch(shift=5.0))
    wrapped.worker.drain_text()

    private = FakeAdapter(FakePolicy())
    observation = private.to_obs(first)
    prefix = private.build_prefix(private.embed_views(observation), observation)
    reference = TextRequest(prompt_ids=prompt(1, 2), max_new_tokens=4)
    for _ in range(4):
        decode_one(private, prefix, reference)
    assert request.tokens == reference.tokens


def test_unknown_attributes_fall_through_to_the_policy(make_wrapped):
    wrapped = make_wrapped()

    assert wrapped.greeting == "hello"
    with pytest.raises(AttributeError):
        _ = wrapped.not_a_thing


def test_to_eval_and_train_return_the_wrapper(make_wrapped):
    # `policy = policy.to(device)` is how LeRobot's rollout path prepares a policy; returning the
    # inner one would silently turn sharing off.
    wrapped = make_wrapped()

    assert wrapped.to("cpu") is wrapped
    assert wrapped.eval() is wrapped
    assert wrapped.train() is wrapped
    assert wrapped.policy.training is True


def test_an_adapter_that_cannot_decode_text_is_refused():
    # A policy with an inter-frame reuse adapter but no `text_step` is a supported policy missing
    # one method, and saying so is more useful than an AttributeError at the first token.
    class ActionOnlyAdapter:
        """Whatever else it implements, it cannot decode text."""

    with pytest.raises(NotImplementedError, match="has no text_step"):
        UnifiedCachePolicy(FakePolicy(), adapter=ActionOnlyAdapter())


def test_the_threaded_wrapper_runs_text_between_decisions(make_wrapped):
    import time

    wrapped = make_wrapped(text_token_budget=2)
    wrapped.predict_action_chunk(make_batch(shift=1.0))

    with wrapped:
        request = wrapped.submit_text(prompt(1, 2), 4)
        deadline = time.perf_counter() + 5.0
        while not request.done and time.perf_counter() < deadline:
            wrapped.predict_action_chunk(make_batch(shift=1.0))

    assert request.done
    assert len(request.tokens) == 4


def test_repr_names_the_policy_and_the_budget(make_wrapped):
    assert repr(make_wrapped()) == "UnifiedCachePolicy(FakePolicy, text_token_budget=8)"


# -- composition with inter-frame reuse ---------------------------------------------------------


def _stacked(**kwargs):
    """Build a unified-cache wrapper over an inter-frame reuse wrapper over the fake policy."""
    policy = FakePolicy()
    adapter = FakeAdapter(policy)
    reuse = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0), adapter=adapter)
    return UnifiedCachePolicy(reuse, **kwargs), adapter


def test_stacking_on_inter_frame_reuse_shares_one_adapter():
    wrapped, adapter = _stacked()

    assert wrapped.adapter is adapter


def test_a_replayed_prefix_is_not_counted_as_a_new_prefill():
    # Inter-frame reuse replays one prefix across identical frames. Publishing it again must not
    # mint a version or report a prefill that did not happen.
    wrapped, _adapter = _stacked()
    batch = make_batch(shift=1.0, state=0.5)

    for _ in range(4):
        wrapped.predict_action_chunk(batch)

    assert wrapped.prefills == 1
    assert wrapped.store.live_versions() == 1


def test_a_changed_frame_publishes_a_new_prefix_when_stacked():
    wrapped, _adapter = _stacked()

    wrapped.predict_action_chunk(make_batch(shift=1.0))
    wrapped.predict_action_chunk(make_batch(shift=2.0))

    assert wrapped.prefills == 2


def test_text_reads_the_replayed_prefix_when_stacked():
    wrapped, _adapter = _stacked()
    batch = make_batch(shift=3.0, state=0.5)
    wrapped.predict_action_chunk(batch)
    wrapped.predict_action_chunk(batch)

    request = wrapped.submit_text(prompt(7), 3)
    wrapped.worker.drain_text()

    private = FakeAdapter(FakePolicy())
    observation = private.to_obs(batch)
    prefix = private.build_prefix(private.embed_views(observation), observation)
    reference = TextRequest(prompt_ids=prompt(7), max_new_tokens=3)
    for _ in range(3):
        decode_one(private, prefix, reference)
    assert request.tokens == reference.tokens


def test_stacked_actions_still_match_the_unwrapped_policy():
    wrapped, _adapter = _stacked()
    batch = make_batch(shift=1.0, state=0.5)
    noise = _noise()

    first = wrapped.predict_action_chunk(batch, noise=noise)
    second = wrapped.predict_action_chunk(batch, noise=noise)

    reference = FakePolicy().predict_action_chunk(batch, noise=noise)
    assert torch.equal(first, reference)
    assert torch.equal(second, reference)


def test_reset_reaches_through_both_wrappers():
    wrapped, _adapter = _stacked()
    wrapped.predict_action_chunk(make_batch(shift=1.0))

    wrapped.reset()

    assert wrapped.store.latest() is None
    assert wrapped.policy.cache.prefix() is None
    assert wrapped.policy.policy.resets == 1
