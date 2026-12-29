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

from lerobot.inference.unified_cache import UnifiedCachePolicy
from lerobot.inference.unified_cache.text_decode import TextRequest, decode_one
from tests.inference.unified_cache.fakes import (
    CHUNK,
    N_ACTION_STEPS,
    FakeAdapter,
    FakePolicy,
    make_batch,
    prompt,
)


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
    assert wrapped.adapter.prefill_calls == 3


def test_text_consumers_do_not_add_prefills(make_wrapped):
    # The saving, in one assertion: three consumers of one frame, one prefix built. Run as
    # separate calls this would be three.
    wrapped = make_wrapped()
    wrapped.predict_action_chunk(make_batch(shift=1.0))

    wrapped.submit_text(prompt(1, 2), 4)
    wrapped.submit_text(prompt(3, 4), 4)
    wrapped.worker.drain_text()

    assert wrapped.prefills == 1
    assert wrapped.adapter.prefill_calls == 1


def test_text_reads_the_same_prefix_the_action_head_used(make_wrapped):
    # The correctness property behind the saving: the shared prefix answers exactly what a prefix
    # built privately for this request would have answered.
    wrapped = make_wrapped()
    batch = make_batch(shift=2.0, state=0.5)
    wrapped.predict_action_chunk(batch)

    request = wrapped.submit_text(prompt(5, 6), 4)
    wrapped.worker.drain_text()

    private = FakeAdapter(FakePolicy())
    prefix = private.prefill(batch)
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
    prefix = private.prefill(first)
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
    # An adapter without `text_step` is a supported policy missing one method, and saying so at
    # construction is more useful than an AttributeError at the first token.
    class ActionOnlyAdapter:
        """Builds the prefix and runs the action head, but cannot decode text."""

        def prefill(self, batch):
            return batch

        def run_action(self, prefix, batch, noise):
            return prefix

    with pytest.raises(TypeError, match="missing text_step"):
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


def test_the_staged_path_runs_in_eval_mode_even_when_handed_a_training_mode_policy(make_wrapped):
    # The policy's own `predict_action_chunk` begins with `self.eval()`; the staged path bypasses
    # it, so a policy built from its config rather than `from_pretrained` would run the prefix in
    # training mode and publish a prefix the action head never saw.
    wrapped = make_wrapped()
    assert wrapped.policy.training is True

    wrapped.predict_action_chunk(make_batch(shift=1.0))

    assert wrapped.policy.training is False


def test_moving_the_policy_drops_the_published_prefixes_and_the_queues(make_wrapped):
    # The prefix KV and the queued actions were built on the old device and in the old dtype. A
    # request still holding a prefix would decode against tensors that no longer live where the
    # model does, so pending text is abandoned too. Stats are kept: a move is not an episode.
    wrapped = make_wrapped()
    wrapped.select_action(make_batch(shift=1.0))
    request = wrapped.submit_text(prompt(1), 4)
    assert wrapped.count_queued_actions() > 0

    assert wrapped.to("cpu") is wrapped

    assert wrapped.store.latest() is None
    assert wrapped.store.live_versions() == 0
    assert wrapped.count_queued_actions() == 0
    assert request.done and request.pending > 0
    assert wrapped.policy.moved == [("cpu",)]
    assert wrapped.policy.resets == 0
    assert wrapped.stats.actions == 1


# -- interruptions in threaded mode ---------------------------------------------------------------


def _wait_until(predicate, *, timeout=5.0):
    import time

    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return False


def test_reset_during_an_in_flight_token_abandons_that_request(make_wrapped):
    # An episode boundary can land while a token is being decoded. The request being decoded is
    # in neither queue at that moment; it must still be abandoned, and the worker must not trip
    # over its prefix afterwards.
    wrapped = make_wrapped()
    wrapped.predict_action_chunk(make_batch(shift=1.0))
    request = wrapped.submit_text(prompt(1, 2), 4)

    wrapped.adapter._on_text_step = lambda step: wrapped.reset()
    wrapped.tick()
    wrapped.adapter._on_text_step = None
    wrapped.worker.drain_text()

    assert request.done
    assert request.pending == 3
    assert wrapped.store.latest() is None
    assert wrapped.policy.resets == 1

    # and the wrapper is still serviceable
    wrapped.predict_action_chunk(make_batch(shift=2.0))
    later = wrapped.submit_text(prompt(3), 2)
    wrapped.worker.drain_text()
    assert later.done
    assert later.error is None


def test_a_failing_text_request_does_not_stall_the_threaded_wrapper(make_wrapped):
    def explode(step):
        raise RuntimeError("the model fell over")

    wrapped = make_wrapped(on_text_step=explode)
    wrapped.predict_action_chunk(make_batch(shift=1.0))

    with wrapped:
        request = wrapped.submit_text(prompt(1, 2), 4)
        assert _wait_until(lambda: request.done)
        actions = wrapped.predict_action_chunk(make_batch(shift=1.0))

    assert isinstance(request.error, RuntimeError)
    assert torch.equal(actions, FakePolicy().predict_action_chunk(make_batch(shift=1.0)))


def test_moving_the_policy_waits_for_the_token_in_flight(make_wrapped):
    # `to()` moves the parameters a forward may be using right now. In threaded mode the move
    # has to be serialised with the worker: it runs between tokens, never during one.
    import threading

    entered = threading.Event()
    release = threading.Event()

    def hold(step):
        entered.set()
        release.wait(timeout=5.0)

    wrapped = make_wrapped(on_text_step=hold)
    wrapped.predict_action_chunk(make_batch(shift=1.0))

    with wrapped:
        request = wrapped.submit_text(prompt(1, 2), 4)
        assert entered.wait(timeout=5.0)

        mover = threading.Thread(target=lambda: wrapped.to("cpu"))
        mover.start()
        mover.join(timeout=0.2)
        assert mover.is_alive(), "to() returned while a token was in flight"
        assert wrapped.policy.moved == []

        release.set()
        mover.join(timeout=5.0)

    assert wrapped.policy.moved == [("cpu",)]
    assert request.done and request.pending > 0  # dropped with the prefixes it read
    assert wrapped.store.latest() is None


def test_the_threaded_decision_keeps_the_callers_autocast_state(make_wrapped):
    # Autocast is thread-local. A caller that enables it for `use_amp` and then switches the
    # wrapper to threaded mode would otherwise silently change the precision of every decision.
    wrapped = make_wrapped()
    adapter = wrapped.adapter

    with wrapped:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            wrapped.predict_action_chunk(make_batch(shift=1.0))
            request = wrapped.submit_text(prompt(1, 2), 2)
        assert _wait_until(lambda: request.done)
        wrapped.predict_action_chunk(make_batch(shift=2.0))

    actions = [enabled for stage, enabled in adapter.autocast_seen if stage == "action"]
    texts = [enabled for stage, enabled in adapter.autocast_seen if stage == "text"]
    assert actions == [True, False]
    # text decodes under the state of the decision that published the prefix it reads
    assert texts == [True, True]
