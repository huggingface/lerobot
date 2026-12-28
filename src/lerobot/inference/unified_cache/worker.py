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

"""One device worker shared by the action head and every text request, actions first.

[`UnifiedCacheWorker.tick`] *is* the schedule: run every pending action, then at most
``text_token_budget`` text tokens round-robin, re-checking the action queue after every single
token. It is a plain function call, so the policy is deterministic and testable without a thread.

[`UnifiedCacheWorker.start`] runs [`UnifiedCacheWorker.tick`] on a worker thread, which is
the only way to reach the state the feature is about: an action arriving while a text token is
already in flight. A single-threaded driver cannot produce it, so it cannot measure the wait
either.

One worker rather than two streams, because two threads submitting to one accelerator queue is the
interleaving that makes an action wait behind whatever text already went in — which is the problem
being solved, not a way to solve it. Priority needs a single point of admission.

Why the wait is recorded rather than asserted: ``action_wait_ms`` is submit → start, so "text does
not delay actions" becomes a number. Under this schedule that interval holds at most the remainder
of one text token; with each consumer prefilling for itself it holds every task queued ahead.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from torch import Tensor

from .prefix_store import PrefixStore
from .text_decode import TextRequest, decode_one

logger = logging.getLogger(__name__)


class TickResult(NamedTuple):
    """What one tick did.

    Args:
        actions (`int`):
            Action jobs run.
        tokens (`int`):
            Text tokens emitted.
    """

    actions: int
    tokens: int

    @property
    def idle(self) -> bool:
        """Whether the tick found nothing to do."""
        return self.actions == 0 and self.tokens == 0


@dataclass
class _ActionJob:
    """One queued action call and the future its submitter is holding."""

    fn: Callable[[], Any]
    future: Future
    t_submit: float
    record: bool = True


@dataclass
class UnifiedCacheStats:
    """Counters the worker keeps. The worker is the only writer.

    Args:
        actions (`int`, *optional*, defaults to 0):
            Action jobs run.
        tokens (`int`, *optional*, defaults to 0):
            Text tokens emitted.
        preemptions (`int`, *optional*, defaults to 0):
            Times an action was found pending *between* two text tokens. This is the
            feature's signature: it counts token-granular preemption actually firing, rather than
            an action arriving at a tick boundary where any scheduler would have run it next.
        action_wait_ms (`deque[float]`, *optional*):
            Submit → start, per action, most recent first and bounded by
            ``wait_history``. Bounded because a robot loop runs for hours and an unbounded list of
            every action's wait is a leak; the statistic wanted from it is a percentile, which a
            recent window answers.
    """

    actions: int = 0
    tokens: int = 0
    preemptions: int = 0
    action_wait_ms: deque[float] = field(default_factory=deque)

    def summary(self) -> dict[str, Any]:
        """Return the counters plus the wait percentiles, for logging.

        Returns:
            ``actions``, ``tokens``, ``preemptions``, ``action_wait_ms_p50`` and
            ``action_wait_ms_p95``. The percentiles are ``None`` before the first action.
        """
        waits = sorted(self.action_wait_ms)
        return {
            "actions": self.actions,
            "tokens": self.tokens,
            "preemptions": self.preemptions,
            "action_wait_ms_p50": _percentile(waits, 0.50),
            "action_wait_ms_p95": _percentile(waits, 0.95),
        }


def _percentile(sorted_waits: list[float], q: float) -> float | None:
    """Return the ``q``-quantile of an already sorted list, or ``None`` if it is empty.

    Args:
        sorted_waits (`list[float]`):
            Waits in ascending order.
        q (`float`):
            Quantile in ``[0, 1]``.

    Returns:
        `float | None`: The nearest-rank quantile, or ``None``.
    """
    if not sorted_waits:
        return None
    index = min(len(sorted_waits) - 1, int(q * len(sorted_waits)))
    return sorted_waits[index]


class UnifiedCacheWorker:
    """Schedules action jobs and text decodes over one shared prefix store."""

    def __init__(
        self,
        adapter: Any,
        store: PrefixStore,
        *,
        text_token_budget: int = 8,
        wait_history: int = 1024,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Build a worker.

        Args:
            adapter (`Any`):
                A [`~lerobot.inference.unified_cache.adapter.UnifiedCacheAdapter`].
            store (`PrefixStore`):
                The prefix store the action path publishes into.
            text_token_budget (`int`, *optional*, defaults to 8):
                Text tokens per tick. The knob trading text throughput against how
                long a frame's text work occupies the device; the action queue is re-checked after
                every token regardless, so it bounds throughput, not action latency.
            wait_history (`int`, *optional*, defaults to 1024):
                How many recent action waits to keep.
            clock (`Callable[[], float]`, *optional*, defaults to `time.perf_counter`):
                Monotonic seconds, injectable so tests can measure ordering without timing.

        Raises:
            ValueError: If ``text_token_budget`` is not positive or ``wait_history`` is not
                positive.
        """
        if text_token_budget <= 0:
            raise ValueError(f"text_token_budget must be positive, got {text_token_budget}")
        if wait_history <= 0:
            raise ValueError(f"wait_history must be positive, got {wait_history}")

        self.adapter = adapter
        self.store = store
        self.text_token_budget = text_token_budget
        self.stats = UnifiedCacheStats(action_wait_ms=deque(maxlen=wait_history))

        self._wait_history = wait_history
        self._clock = clock
        self._lock = threading.Lock()
        self._actions: deque[_ActionJob] = deque()
        self._texts: deque[TextRequest] = deque()
        self._active: TextRequest | None = None  # popped for a token, not yet requeued or finished
        self._next_id = 1
        self.text_context: Callable[[], AbstractContextManager[Any]] = contextlib.nullcontext
        """Entered around every text decode step.

        Thread-local state such as autocast does not follow a request onto the worker thread. The
        wrapper sets this to replay the state of the decision that published the prefix, so text
        decodes in the precision the prefix was built in.
        """
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()

    # -- submission ----------------------------------------------------------------------------

    def submit_action(self, fn: Callable[[], Any], *, record: bool = True) -> Future:
        """Queue a job at top priority.

        ``fn`` is opaque and runs whole: in threaded mode only the worker thread touches the
        device, so the caller submits the entire decision — frame check, prefix build, denoise —
        rather than the parts of it that are not text. The same queue serialises anything else
        that must not overlap a forward pass, such as moving the policy.

        Args:
            fn (`Callable[[], Any]`):
                The call to run on the worker.
            record (`bool`, *optional*, defaults to `True`):
                Whether to count the job as a decision in [`UnifiedCacheStats`]. ``False`` for
                housekeeping that borrows the queue for its ordering.

        Returns:
            `Future`: Its future, resolved with ``fn``'s return value or its exception.
        """
        job = _ActionJob(fn=fn, future=Future(), t_submit=self._clock(), record=record)
        with self._lock:
            self._actions.append(job)
        self._wake.set()
        return job.future

    def submit_text(self, prompt_ids: Tensor, max_new_tokens: int) -> TextRequest:
        """Queue a text request against the prefix that is current *now*.

        Binding at submission rather than at the first token is the point: a question asked on
        frame N is a question about frame N's observation, even if it does not get a token until
        frame N+3. Binding late would answer about a later frame — a wrong answer, not an error,
        so nothing downstream would notice.

        Args:
            prompt_ids (`Tensor`):
                Prompt token ids.
            max_new_tokens (`int`):
                How many tokens to emit.

        Returns:
            `TextRequest`: The queued request.

        Raises:
            RuntimeError: If no prefix has been published yet. The shared prefix is the one the
                action path built, so a decision has to have run first.
        """
        # Validated before anything is pinned: a refused request never reads the prefix, and a
        # reference nobody holds would keep that frame's KV alive for the life of the worker.
        request = TextRequest(prompt_ids=prompt_ids, max_new_tokens=max_new_tokens)
        # Looked up and pinned as one step: in threaded mode the worker may publish the next frame
        # between the two, which would free the version just read.
        entry = self.store.acquire_latest()
        if entry is None:
            raise RuntimeError(
                "submit_text() before any prefix was published. This wrapper shares the prefix "
                "the action path builds, so call select_action/predict_action_chunk first."
            )

        with self._lock:
            request.id = self._next_id
            self._next_id += 1
            request.prefix_version = entry.version
            request.prefix = entry
            self._texts.append(request)
        self._wake.set()
        return request

    @property
    def pending_text(self) -> int:
        """How many submitted requests have not finished."""
        with self._lock:
            queued = [*self._texts, *([self._active] if self._active is not None else [])]
            return sum(1 for request in queued if not request.done)

    # -- the schedule --------------------------------------------------------------------------

    def tick(self) -> TickResult:
        """Run every pending action, then up to ``text_token_budget`` text tokens.

        Round-robin over requests rather than draining the oldest to completion, so one 200-token
        summary cannot starve a 16-token reply. The action queue is re-checked after each token:
        that is where token-granular preemption lives.

        Returns:
            `TickResult`: What the tick did.

        Raises:
            RuntimeError: If the worker thread is running and this is not it.
        """
        if self._thread is not None and not self.on_worker_thread():
            raise RuntimeError(
                "tick() from another thread while the worker thread is running would put two "
                "threads on one device queue, which is the interleaving this schedule exists to "
                "prevent. In threaded mode the worker ticks for you: poll request.done."
            )
        actions = self._drain_actions()
        tokens = 0

        while tokens < self.text_token_budget:
            request = self._next_text()
            if request is None:
                break
            self._decode_token(request)
            tokens += 1
            if self._actions:
                self.stats.preemptions += 1
                actions += self._drain_actions()

        return TickResult(actions=actions, tokens=tokens)

    def wait(self, future: Future, *, timeout: float | None = 60.0) -> Any:
        """Block until an action future resolves.

        Drains *actions only*, never text, in both modes. A caller waiting on an action must not
        be charged for text tokens: the wrapper times this as its action stage, so running the
        text budget here would fold text throughput into action latency at the one stage this is
        supposed to leave alone. Text advances when the caller asks, which in a control loop is
        the gap between decisions.

        Args:
            future (`Future`):
                A future from [`submit_action`].
            timeout (`float | None`, *optional*, defaults to 60.0):
                Seconds to wait in threaded mode. ``None`` waits forever.

        Returns:
            `Any`: The job's result.

        Raises:
            RuntimeError: If called from the worker thread, which would deadlock, or if the queue
                empties inline with the future still unresolved.
            Exception: Whatever the job raised.
        """
        if self.on_worker_thread():
            raise RuntimeError("wait() from the worker thread would deadlock")
        if self._thread is not None:
            return future.result(timeout=timeout)
        while not future.done():
            if self._drain_actions() == 0:
                raise RuntimeError("worker is idle and the action future is unresolved")
        return future.result()

    def drain_text(self, *, max_ticks: int = 100_000) -> int:
        """Tick until nothing is pending, for a caller that wants its text finished now.

        Args:
            max_ticks (`int`, *optional*, defaults to 100000):
                Backstop on the loop.

        Returns:
            `int`: Tokens emitted.

        Raises:
            RuntimeError: If text is still pending after ``max_ticks``.
        """
        tokens = 0
        for _ in range(max_ticks):
            if not self.pending_text:
                return tokens
            result = self.tick()
            tokens += result.tokens
            if result.idle:
                return tokens
        raise RuntimeError(f"text still pending after {max_ticks} ticks")

    def drop_text(self) -> int:
        """Abandon every pending request, releasing the prefixes they hold.

        For an episode boundary, where a question about the previous scene has no answer worth
        computing. A dropped request is marked ``done`` with ``pending`` tokens still owed, so a
        caller holding one can tell it was abandoned rather than answered. Call this *before*
        [`PrefixStore.clear`], so the references come off versions that still exist.

        Returns:
            `int`: Requests dropped.
        """
        with self._lock:
            # The request being decoded is in neither queue: popped for its token, not yet put
            # back. It is abandoned with the rest, and the token in flight is discarded when it
            # lands (see `_decode_token`).
            candidates = [*self._texts, *([self._active] if self._active is not None else [])]
            dropped = [request for request in candidates if not request.done]
            self._texts.clear()
        for request in dropped:
            self._finish(request)
        return len(dropped)

    def reset_stats(self) -> None:
        """Drop the counters, keeping the queues and the prefix references.

        Warm-up decisions pay lazy device init and kernel selection, which on an accelerator is
        several times the steady-state cost. Leaving them in ``action_wait_ms`` would put the
        first-call cost into every percentile.
        """
        self.stats = UnifiedCacheStats(action_wait_ms=deque(maxlen=self._wait_history))

    # -- threaded mode -------------------------------------------------------------------------

    def start(self) -> None:
        """Run the schedule on a worker thread, so an action can arrive mid-token.

        Raises:
            RuntimeError: If already started.
        """
        if self._thread is not None:
            raise RuntimeError("worker already started")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="unified-cache-worker", daemon=True)
        self._thread.start()

    def stop(self, *, timeout: float = 30.0) -> None:
        """Stop the worker thread, returning to inline ticking. A no-op if not started.

        Args:
            timeout (`float`, *optional*, defaults to 30.0):
                Seconds to wait for the thread to exit.

        Raises:
            RuntimeError: If the thread did not stop, which means a job is wedged on the device.
        """
        if self._thread is None:
            return
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"worker thread still running {timeout}s after stop()")
        self._thread = None

    @property
    def running(self) -> bool:
        """Whether the worker thread is running."""
        return self._thread is not None

    def on_worker_thread(self) -> bool:
        """Whether the caller is the worker thread."""
        return self._thread is not None and threading.current_thread() is self._thread

    def __enter__(self) -> UnifiedCacheWorker:
        """Start the worker thread."""
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Stop the worker thread."""
        self.stop()

    def _loop(self) -> None:
        """Tick until stopped, sleeping briefly when idle."""
        while not self._stop.is_set():
            try:
                idle = self.tick().idle
            except Exception:  # noqa: BLE001 -- a dead worker would stall every later action
                # Per-request and per-job failures are already caught and handed to their owners;
                # anything reaching here is a bug in the schedule itself. Logged with its
                # traceback and survived, because the alternative is every subsequent
                # `predict_action_chunk` waiting out its timeout on a thread that is gone.
                logger.exception("unified-cache worker: tick() raised; continuing")
                idle = False
            if idle:
                # A short wait rather than a spin: busy-waiting here takes a core from the
                # device's own submission thread, and that shows up as latency in the thing
                # being measured.
                self._wake.wait(0.0005)
                self._wake.clear()

    # -- internals -----------------------------------------------------------------------------

    def _drain_actions(self) -> int:
        """Run every queued action job, newest arrivals included.

        Returns:
            `int`: Jobs run.
        """
        ran = 0
        while True:
            with self._lock:
                job = self._actions.popleft() if self._actions else None
            if job is None:
                return ran

            t_start = self._clock()
            if job.record:
                self.stats.action_wait_ms.append((t_start - job.t_submit) * 1e3)
            if not job.future.set_running_or_notify_cancel():
                continue
            try:
                job.future.set_result(job.fn())
            except BaseException as exc:  # noqa: BLE001 -- re-raised to whoever holds the future
                job.future.set_exception(exc)
            if job.record:
                self.stats.actions += 1
            ran += 1

    def _next_text(self) -> TextRequest | None:
        """Pop the next unfinished request.

        Returns:
            `TextRequest | None`: The request, or ``None`` if none is pending.
        """
        with self._lock:
            while self._texts:
                request = self._texts.popleft()
                if not request.done:
                    self._active = request
                    return request
        return None

    def _decode_token(self, request: TextRequest) -> None:
        """Emit one token for ``request``, then requeue or finish it.

        Args:
            request (`TextRequest`):
                A request popped by [`_next_text`].
        """
        prefix = request.prefix
        try:
            with self.text_context():
                decode_one(self.adapter, prefix.kv, request)
        except Exception as exc:  # noqa: BLE001 -- one request's failure is that request's alone
            request.error = exc
        else:
            self.stats.tokens += 1

        with self._lock:
            self._active = None
            if request.done:
                # Dropped while its token was in flight. The request has already been finished
                # and its prefix released; the token it just produced is discarded with it.
                request.text_kv = None
                return
            requeue = request.error is None and request.pending > 0
            if requeue:
                self._texts.append(request)  # round-robin: back of the queue, not the front
        if not requeue:
            self._finish(request)

    def _finish(self, request: TextRequest) -> None:
        """Mark a request finished, releasing its prefix reference exactly once.

        Args:
            request (`TextRequest`):
                The request.
        """
        with self._lock:
            if request.done:
                return
            request.done = True
        request.text_kv = None
        request.prefix = None
        self.store.release(request.prefix_version)


__all__ = ["TickResult", "UnifiedCacheStats", "UnifiedCacheWorker"]
