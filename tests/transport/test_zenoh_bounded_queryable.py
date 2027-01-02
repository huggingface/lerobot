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

"""Unit tests for concurrency and handle lifecycle in `lerobot.transport.zenoh`."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot.transport.zenoh import BoundedQueryable, BoundedSubscriber, PresenceToken


class _FakePayload:
    def __init__(self, data: bytes, *, fail_to_bytes: bool = False):
        self._data = data
        self._fail_to_bytes = fail_to_bytes

    def __len__(self) -> int:
        return len(self._data)

    def to_bytes(self) -> bytes:
        if self._fail_to_bytes:
            raise RuntimeError("payload decode failed")
        return self._data


def _fake_query(
    key: str = "lerobot/test",
    payload: object | None = None,
    *,
    reply_side_effect: Exception | None = None,
    drop_side_effect: Exception | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        key_expr=key,
        payload=payload,
        reply=Mock(side_effect=reply_side_effect),
        drop=Mock(side_effect=drop_side_effect),
    )


def test_bounded_queryable_drops_oversized_query_handle() -> None:
    channel = BoundedQueryable(capacity=1, maximum=4, reply_timeout=30.0)
    query = _fake_query(payload=_FakePayload(b"12345"))

    channel._receive(query)

    assert channel.oversized == 1
    assert channel.dropped == 0
    assert not channel._pending
    query.drop.assert_called_once_with()


def test_bounded_queryable_releases_slot_and_drops_query_on_payload_decode_error() -> None:
    channel = BoundedQueryable(capacity=1, maximum=16, reply_timeout=30.0)
    bad_query = _fake_query(payload=_FakePayload(b"ok", fail_to_bytes=True))

    with pytest.raises(RuntimeError, match="payload decode failed"):
        channel._receive(bad_query)

    assert not channel._pending
    bad_query.drop.assert_called_once_with()

    # Capacity slot must still be available for the next valid query.
    good_query = _fake_query(payload=_FakePayload(b"ok"))
    channel._receive(good_query)
    pending = channel.get(0)
    assert pending.payload == b"ok"
    assert channel.dropped == 0
    assert pending.reply(b"done")
    assert not channel._pending


def test_bounded_queryable_receive_close_race_leaves_no_stranded_items_or_slots() -> None:
    channel = BoundedQueryable(capacity=2, maximum=16, reply_timeout=30.0)
    entered_to_bytes = threading.Event()
    allow_after_close = threading.Event()

    class SlowPayload:
        def __len__(self) -> int:
            return 2

        def to_bytes(self) -> bytes:
            entered_to_bytes.set()
            allow_after_close.wait(2.0)
            return b"ok"

    slow_query = _fake_query(payload=SlowPayload())
    worker = threading.Thread(target=channel._receive, args=(slow_query,))
    worker.start()
    assert entered_to_bytes.wait(2.0)

    channel.close()
    allow_after_close.set()
    worker.join(timeout=2.0)
    assert not worker.is_alive()

    assert channel._closed
    assert not channel._pending
    assert channel._queue.empty()
    with pytest.raises(Empty):
        channel.get(0)

    # Subsequent arrivals after close increment dropped and never touch _pending or _queue.
    late_query = _fake_query(payload=_FakePayload(b"late"))
    channel._receive(late_query)
    assert channel.dropped == 1
    assert not channel._pending
    assert channel._queue.empty()


def test_bounded_queryable_close_drops_all_handles_even_when_one_drop_raises() -> None:
    channel = BoundedQueryable(capacity=2, maximum=16, reply_timeout=30.0)
    q1 = _fake_query(
        key="lerobot/q1", payload=_FakePayload(b"a"), drop_side_effect=RuntimeError("drop failed")
    )
    q2 = _fake_query(key="lerobot/q2", payload=_FakePayload(b"b"))
    channel._receive(q1)
    channel._receive(q2)

    with pytest.raises(RuntimeError, match="drop failed"):
        channel.close()

    q1.drop.assert_called_once_with()
    q2.drop.assert_called_once_with()
    assert not channel._pending
    assert channel._queue.empty()

    # All capacity slots must have been released cleanly.
    assert channel._slots.acquire(blocking=False)
    assert channel._slots.acquire(blocking=False)
    assert not channel._slots.acquire(blocking=False)


def test_bounded_queryable_release_is_idempotent_under_concurrency() -> None:
    channel = BoundedQueryable(capacity=2, maximum=16, reply_timeout=30.0)
    q = _fake_query(payload=_FakePayload(b"hi"))
    channel._receive(q)
    pending = channel.get(0)

    barrier = threading.Barrier(8)

    def release_worker() -> None:
        barrier.wait()
        pending.drop()
        channel._release(pending)

    threads = [threading.Thread(target=release_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)
        assert not t.is_alive()

    q.drop.assert_called_once_with()
    assert not channel._pending
    # Both semaphore permits must be available exactly once (never over-released).
    assert channel._slots.acquire(blocking=False)
    assert channel._slots.acquire(blocking=False)
    assert not channel._slots.acquire(blocking=False)


def test_bounded_queryable_concurrent_receive_get_reply_and_reap_stress() -> None:
    channel = BoundedQueryable(capacity=8, maximum=64, reply_timeout=0.01)
    total_queries = 200
    queries = [_fake_query(key=f"lerobot/q{i}", payload=_FakePayload(b"x")) for i in range(total_queries)]
    errors: list[BaseException] = []

    def producer() -> None:
        try:
            for q in queries:
                channel._receive(q)
        except BaseException as exc:
            errors.append(exc)

    def consumer() -> None:
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    pending = channel.get(0.005)
                except Empty:
                    with channel._lock:
                        if not channel._pending and channel._queue.empty():
                            break
                    continue
                pending.reply(b"ok")
        except BaseException as exc:
            errors.append(exc)

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_prod.start()
    t_cons.start()
    t_prod.join(timeout=5.0)
    channel.close()
    t_cons.join(timeout=5.0)

    assert not errors
    assert not channel._pending
    assert channel._queue.empty()
    # Every accepted query is replied (which also drops) or dropped at most once; rejected queries account for channel.dropped.
    handled = 0
    for q in queries:
        assert q.reply.call_count <= 1
        assert q.drop.call_count <= 1
        assert q.drop.call_count >= q.reply.call_count
        if q.reply.call_count or q.drop.call_count:
            handled += 1
    assert handled + channel.dropped == total_queries


def test_bounded_subscriber_and_presence_token_teardown_once_under_concurrency() -> None:
    on_close_calls = 0
    undeclare_calls = 0
    handle_barrier = threading.Barrier(2)

    def slow_undeclare() -> None:
        nonlocal undeclare_calls
        undeclare_calls += 1
        time.sleep(0.01)

    def on_close() -> None:
        nonlocal on_close_calls
        on_close_calls += 1
        time.sleep(0.01)

    sub: BoundedSubscriber[bytes] = BoundedSubscriber(4)
    sub._handle = SimpleNamespace(undeclare=slow_undeclare)
    sub._on_close = on_close

    def close_sub() -> None:
        handle_barrier.wait()
        sub.close()

    t1 = threading.Thread(target=close_sub)
    t2 = threading.Thread(target=close_sub)
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert undeclare_calls == 1
    assert on_close_calls == 1

    # Same guarantee for PresenceToken.undeclare() under concurrent calls.
    tok_undeclare = Mock()
    tok_on_close = Mock()
    tok = PresenceToken(SimpleNamespace(undeclare=tok_undeclare), tok_on_close)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(tok.undeclare) for _ in range(4)]
        for f in futures:
            f.result(timeout=2.0)
    tok_undeclare.assert_called_once_with()
    tok_on_close.assert_called_once_with(tok)
