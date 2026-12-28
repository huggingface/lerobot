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

import time
from concurrent.futures import Future

import pytest
import torch

from lerobot.inference.unified_cache.text_decode import TextRequest, decode_one
from tests.inference.unified_cache.fakes import FakeAdapter, FakePolicy, prompt


def _kv(value):
    return torch.tensor([float(value)])


def _wait_until(predicate, *, timeout=5.0):
    """Poll until ``predicate`` holds, so a threaded test fails fast instead of hanging."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return False


def test_a_nonsense_budget_is_refused(make_worker):
    with pytest.raises(ValueError, match="text_token_budget must be positive"):
        make_worker(text_token_budget=0)
    with pytest.raises(ValueError, match="wait_history must be positive"):
        make_worker(wait_history=0)


def test_text_before_any_prefix_was_published_is_refused(make_worker):
    # This wrapper shares the prefix the action path built; there is nothing to share yet, and
    # silently prefilling here would be the duplicate prefill the feature exists to remove.
    worker, _store, _adapter = make_worker()

    with pytest.raises(RuntimeError, match="before any prefix was published"):
        worker.submit_text(prompt(1), 4)


def test_an_idle_tick_does_nothing(make_worker):
    worker, _store, _adapter = make_worker()

    assert worker.tick().idle


def test_actions_run_before_any_queued_text(make_worker):
    worker, store, _adapter = make_worker()
    store.publish(_kv(3))
    order = []
    worker.submit_text(prompt(1), 4)
    worker.submit_action(lambda: order.append("action"))

    result = worker.tick()

    assert order == ["action"]
    assert (result.actions, result.tokens) == (1, 4)


def test_an_action_arriving_mid_token_preempts_the_rest_of_the_text(make_worker):
    # Token-granular preemption: the action queue is re-checked after every token, so an action
    # submitted during token 1 runs before token 2 rather than after the whole budget.
    order = []
    worker = None

    def on_text_step(step):
        order.append(f"text{step}")
        if step == 1:
            worker.submit_action(lambda: order.append("action"))

    worker, store, _adapter = make_worker(text_token_budget=8, on_text_step=on_text_step)
    store.publish(_kv(3))
    worker.submit_text(prompt(1), 8)

    worker.tick()

    assert order[:3] == ["text1", "action", "text2"]
    assert worker.stats.preemptions == 1


def test_an_action_arriving_at_a_tick_boundary_is_not_counted_as_a_preemption(make_worker):
    worker, store, _adapter = make_worker()
    store.publish(_kv(3))
    worker.submit_action(lambda: None)

    worker.tick()

    assert worker.stats.actions == 1
    assert worker.stats.preemptions == 0


def test_the_token_budget_bounds_one_tick(make_worker):
    worker, store, _adapter = make_worker(text_token_budget=2)
    store.publish(_kv(3))
    request = worker.submit_text(prompt(1), 5)

    assert worker.tick().tokens == 2
    assert request.pending == 3


def test_two_requests_share_the_budget_round_robin(make_worker):
    # Oldest-first draining would let one long summary starve a short reply; this splits the
    # budget instead.
    worker, store, _adapter = make_worker(text_token_budget=4)
    store.publish(_kv(3))
    first = worker.submit_text(prompt(1), 3)
    second = worker.submit_text(prompt(2), 3)

    worker.tick()

    assert (len(first.tokens), len(second.tokens)) == (2, 2)


def test_a_finished_request_stops_consuming_the_budget(make_worker):
    worker, store, _adapter = make_worker(text_token_budget=4)
    store.publish(_kv(3))
    short = worker.submit_text(prompt(1), 1)
    long = worker.submit_text(prompt(2), 5)

    worker.tick()

    assert short.done and short.pending == 0
    assert len(long.tokens) == 3
    assert worker.pending_text == 1


def test_a_request_reads_the_frame_it_was_submitted_on(make_worker):
    # A question asked on frame N is a question about frame N. Binding at the first token instead
    # would answer about a later frame, which is a wrong answer rather than an error.
    worker, store, _adapter = make_worker()
    store.publish(_kv(5))
    request = worker.submit_text(prompt(1, 2), 4)
    store.publish(_kv(9))

    worker.drain_text()

    reference = TextRequest(prompt_ids=prompt(1, 2), max_new_tokens=4)
    adapter = FakeAdapter(FakePolicy())
    for _ in range(4):
        decode_one(adapter, _kv(5), reference)
    assert request.tokens == reference.tokens


def test_a_pinned_version_is_released_when_the_request_finishes(make_worker):
    worker, store, _adapter = make_worker()
    store.publish(_kv(5))
    worker.submit_text(prompt(1), 2)
    store.publish(_kv(9))
    assert store.live_versions() == 2

    worker.drain_text()

    assert store.live_versions() == 1


def test_drain_text_finishes_everything_queued(make_worker):
    worker, store, _adapter = make_worker(text_token_budget=2)
    store.publish(_kv(3))
    requests = [worker.submit_text(prompt(index), 5) for index in range(3)]

    tokens = worker.drain_text()

    assert tokens == 15
    assert all(request.done and request.pending == 0 for request in requests)
    assert worker.pending_text == 0


def test_dropped_text_is_distinguishable_from_answered_text(make_worker):
    worker, store, _adapter = make_worker(text_token_budget=2)
    store.publish(_kv(3))
    request = worker.submit_text(prompt(1), 8)
    worker.tick()

    assert worker.drop_text() == 1

    assert request.done and request.pending > 0
    assert request.prefix is None
    assert store.live_versions() == 1
    assert worker.pending_text == 0


def test_waiting_inline_runs_the_action_on_the_callers_thread(make_worker):
    worker, _store, _adapter = make_worker()

    future = worker.submit_action(lambda: "chunk")

    assert worker.wait(future) == "chunk"


def test_an_action_that_raises_reaches_whoever_waited(make_worker):
    worker, _store, _adapter = make_worker()

    def boom():
        raise ValueError("denoise failed")

    future = worker.submit_action(boom)

    with pytest.raises(ValueError, match="denoise failed"):
        worker.wait(future)


def test_waiting_on_an_action_does_not_advance_text(make_worker):
    # The wrapper times this as its action stage. Running the text budget here would fold text
    # throughput into action latency at the one stage sharing is supposed to leave alone.
    worker, store, _adapter = make_worker()
    store.publish(_kv(3))
    request = worker.submit_text(prompt(1), 4)

    worker.wait(worker.submit_action(lambda: None))

    assert request.tokens == []


def test_waiting_inline_on_an_action_nobody_will_run_is_refused(make_worker):
    worker, _store, _adapter = make_worker()

    with pytest.raises(RuntimeError, match="idle and the action future is unresolved"):
        worker.wait(Future())


def test_stats_report_the_waits_they_recorded(make_worker):
    worker, _store, _adapter = make_worker()
    assert worker.stats.summary()["action_wait_ms_p95"] is None

    for _ in range(4):
        worker.wait(worker.submit_action(lambda: None))

    summary = worker.stats.summary()
    assert summary["actions"] == 4
    assert summary["action_wait_ms_p50"] >= 0.0
    assert summary["action_wait_ms_p95"] >= 0.0


def test_the_wait_history_is_bounded(make_worker):
    # A robot loop runs for hours; an unbounded list of every action's wait is a leak, and the
    # statistic wanted from it is a percentile, which a recent window answers.
    worker, _store, _adapter = make_worker(wait_history=2)

    for _ in range(5):
        worker.wait(worker.submit_action(lambda: None))

    assert len(worker.stats.action_wait_ms) == 2


def test_resetting_stats_keeps_the_queues(make_worker):
    worker, store, _adapter = make_worker()
    store.publish(_kv(3))
    worker.submit_text(prompt(1), 4)
    worker.wait(worker.submit_action(lambda: None))

    worker.reset_stats()

    assert worker.stats.actions == 0
    assert not worker.stats.action_wait_ms
    assert worker.pending_text == 1


def test_a_second_start_is_refused(make_worker):
    worker, _store, _adapter = make_worker()
    with worker, pytest.raises(RuntimeError, match="already started"):
        worker.start()


def test_stopping_a_worker_that_never_started_is_a_no_op(make_worker):
    worker, _store, _adapter = make_worker()
    worker.stop()


def test_the_threaded_worker_advances_text_by_itself(make_worker):
    worker, store, _adapter = make_worker()
    store.publish(_kv(3))

    with worker:
        request = worker.submit_text(prompt(1), 4)
        assert _wait_until(lambda: request.done), "worker thread did not finish the request"

    assert len(request.tokens) == 4


def test_the_threaded_worker_still_runs_actions(make_worker):
    worker, _store, _adapter = make_worker()

    with worker:
        assert worker.wait(worker.submit_action(lambda: "chunk"), timeout=5.0) == "chunk"


def test_ticking_from_another_thread_while_the_worker_runs_is_refused(make_worker):
    # Two threads on one device queue is the interleaving this schedule exists to prevent.
    worker, _store, _adapter = make_worker()

    with worker, pytest.raises(RuntimeError, match="two threads on one device queue"):
        worker.tick()


def test_waiting_from_the_worker_thread_is_refused(make_worker):
    worker, _store, _adapter = make_worker()

    with worker:
        future = worker.submit_action(lambda: worker.wait(Future()))
        with pytest.raises(RuntimeError, match="would deadlock"):
            future.result(timeout=5.0)


def test_submitting_text_pins_the_prefix_in_the_same_step_that_reads_it(make_worker):
    # In threaded mode the worker publishes the next frame while a caller is submitting text. Read
    # the latest version in one step and pin it in another, and a publish in between frees it:
    # the submission then fails with a KeyError about a version that was latest a moment ago.
    worker, store, _adapter = make_worker()
    store.publish(_kv(1))
    read_latest = store.latest

    def publish_between(*args, **kwargs):
        store.latest = read_latest  # one interleaving is enough
        entry = read_latest(*args, **kwargs)
        store.publish(_kv(2))  # the worker thread publishes frame N+1 right after the read
        return entry

    store.latest = publish_between

    request = worker.submit_text(prompt(1), 2)

    assert not request.done
    assert request.prefix is not None
    assert request.prefix.version == request.prefix_version
    assert request.prefix.refs == 1


# -- failures and interruptions mid-token --------------------------------------------------------


def test_a_rejected_request_does_not_pin_the_prefix(make_worker):
    # The prefix is pinned so that the request can read it. A request that is refused never
    # reads anything, so leaving the pin would keep that frame's KV alive for as long as the
    # worker lives, with nothing to ever release it.
    worker, store, _adapter = make_worker()
    store.publish(_kv(1))

    with pytest.raises(ValueError, match="max_new_tokens must be positive"):
        worker.submit_text(prompt(1), 0)

    assert store.latest().refs == 0
    assert worker.pending_text == 0


def test_a_failing_decode_finishes_the_request_with_its_error(make_worker):
    # One request's failure is that request's problem: it ends with the error attached and its
    # prefix released, and the schedule keeps serving everything else.
    boom = RuntimeError("the model fell over")

    def explode(step):
        if step == 1:  # the first token decoded is the failing request's
            raise boom

    worker, store, _adapter = make_worker(on_text_step=explode)
    store.publish(_kv(1))
    failing = worker.submit_text(prompt(1), 4)
    healthy = worker.submit_text(prompt(2), 4)

    worker.drain_text()

    assert failing.done
    assert failing.error is boom
    assert failing.pending == 4
    assert healthy.done
    assert healthy.error is None
    assert len(healthy.tokens) == 4
    assert store.latest().refs == 0


def test_a_failing_decode_does_not_kill_the_worker_thread(make_worker):
    def explode(step):
        raise RuntimeError("the model fell over")

    worker, store, _adapter = make_worker(on_text_step=explode)
    store.publish(_kv(1))

    with worker:
        request = worker.submit_text(prompt(1), 4)
        assert _wait_until(lambda: request.done)
        future = worker.submit_action(lambda: "still here")
        assert worker.wait(future, timeout=5.0) == "still here"

    assert isinstance(request.error, RuntimeError)


def test_dropping_text_mid_token_also_drops_the_request_being_decoded(make_worker):
    # While a token is in flight its request is in neither queue — it has been popped and not
    # yet requeued. A drop that only looked at the queue would miss it, and when the token
    # finished the request would carry on against a prefix the caller thought was gone.
    worker, store, _adapter = make_worker()
    store.publish(_kv(1))

    def drop_everything(step):
        worker.drop_text()
        store.clear()

    worker.adapter._on_text_step = drop_everything
    request = worker.submit_text(prompt(1), 4)

    worker.tick()  # the token in flight is the one the drop lands on
    worker.adapter._on_text_step = None
    worker.drain_text()

    assert request.done
    assert request.pending == 3  # abandoned, not answered
    assert store.live_versions() == 0
    assert worker.pending_text == 0
