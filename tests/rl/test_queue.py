#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import threading
import time
from queue import Empty, Queue

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from torch.multiprocessing import Queue as TorchMPQueue  # noqa: E402

from lerobot.rl.queue import get_last_item_from_queue  # noqa: E402

pytestmark = pytest.mark.dataset


def test_get_last_item_single_item():
    """Test getting the last item when queue has only one item."""
    queue = Queue()
    queue.put("single_item")

    result = get_last_item_from_queue(queue)

    assert result == "single_item"
    assert queue.empty()


def test_get_last_item_multiple_items():
    """Test getting the last item when queue has multiple items."""
    queue = Queue()
    items = ["first", "second", "third", "fourth", "last"]

    for item in items:
        queue.put(item)

    result = get_last_item_from_queue(queue)

    assert result == "last"
    assert queue.empty()


def test_get_last_item_multiple_items_with_torch_queue():
    """Test getting the last item when queue has multiple items."""
    queue = TorchMPQueue()
    items = ["first", "second", "third", "fourth", "last"]

    for item in items:
        queue.put(item)

    result = get_last_item_from_queue(queue)

    assert result == "last"
    assert queue.empty()


def test_get_last_item_different_types():
    """Test with different data types in the queue."""
    queue = Queue()
    items = [1, 2.5, "string", {"key": "value"}, [1, 2, 3], ("tuple", "data")]

    for item in items:
        queue.put(item)

    result = get_last_item_from_queue(queue)

    assert result == ("tuple", "data")
    assert queue.empty()


def test_get_last_item_maxsize_queue():
    """Test with a queue that has a maximum size."""
    queue = Queue(maxsize=5)

    # Fill the queue
    for i in range(5):
        queue.put(i)

    # Give the queue time to fill
    time.sleep(0.1)

    result = get_last_item_from_queue(queue)

    assert result == 4
    assert queue.empty()


def test_get_last_item_with_none_values():
    """Test with None values in the queue."""
    queue = Queue()
    items = [1, None, 2, None, 3]

    for item in items:
        queue.put(item)

    # Give the queue time to fill
    time.sleep(0.1)

    result = get_last_item_from_queue(queue)

    assert result == 3
    assert queue.empty()


def test_get_last_item_blocking_timeout():
    """Test get_last_item_from_queue returns None on timeout."""
    queue = Queue()
    result = get_last_item_from_queue(queue, block=True, timeout=0.1)
    assert result is None


def test_get_last_item_non_blocking_empty():
    """Test get_last_item_from_queue with block=False on an empty queue returns None."""
    queue = Queue()
    result = get_last_item_from_queue(queue, block=False)
    assert result is None


def test_get_last_item_non_blocking_success():
    """Test get_last_item_from_queue with block=False on a non-empty queue."""
    queue = Queue()
    items = ["first", "second", "last"]
    for item in items:
        queue.put(item)

    # Give the queue time to fill
    time.sleep(0.1)

    result = get_last_item_from_queue(queue, block=False)
    assert result == "last"
    assert queue.empty()


def test_get_last_item_blocking_waits_for_item():
    """Test that get_last_item_from_queue waits for an item if block=True."""
    queue = Queue()
    result = []

    def producer():
        queue.put("item1")
        queue.put("item2")

    def consumer():
        # This will block until the producer puts the first item
        item = get_last_item_from_queue(queue, block=True, timeout=0.2)
        result.append(item)

    producer_thread = threading.Thread(target=producer)
    consumer_thread = threading.Thread(target=consumer)

    producer_thread.start()
    consumer_thread.start()

    producer_thread.join()
    consumer_thread.join()

    assert result == ["item2"]
    assert queue.empty()


class _PipeLikeQueue:
    """A queue whose next item is only visible to a reader that waits for it.

    A multiprocessing queue sends items through a pipe from a background thread, so right after
    one item is read the next can still be on its way: `get_nowait()` raises `Empty` even though
    more items were put. This fake makes that the case every time.
    """

    def __init__(self, items):
        self._items = list(items)
        self._next_in_flight = False

    def get_nowait(self):
        if not self._items or self._next_in_flight:
            raise Empty
        self._next_in_flight = True
        return self._items.pop(0)

    def get(self, timeout=None):
        if not self._items:
            raise Empty
        self._next_in_flight = True
        return self._items.pop(0)

    def empty(self):
        return not self._items


@pytest.mark.parametrize("block", [True, False])
def test_get_last_item_macos_waits_for_items_in_flight(monkeypatch, block):
    """On macOS the drain must not stop at the first `Empty` while items are still arriving (#1523)."""
    monkeypatch.setattr("lerobot.rl.queue.platform.system", lambda: "Darwin")
    queue = _PipeLikeQueue(["first", "second", "third", "fourth", "last"])

    result = get_last_item_from_queue(queue, block=block)

    assert result == "last"
    assert queue.empty()


@pytest.mark.parametrize("block", [True, False])
def test_get_last_item_macos_no_timeout(monkeypatch, block):
    """With timeout=None the macOS drain still waits a little for each next item instead of failing."""
    monkeypatch.setattr("lerobot.rl.queue.platform.system", lambda: "Darwin")
    queue = Queue()
    for i in range(3):
        queue.put(i)

    assert get_last_item_from_queue(queue, block=block, timeout=None) == 2


@pytest.mark.parametrize("block", [True, False])
def test_get_last_item_macos_stops_while_items_keep_arriving(monkeypatch, block):
    """A producer that never pauses must not keep the macOS drain running."""
    now = 0.0

    class _FakeTime:
        @staticmethod
        def monotonic():
            return now

    class _SlowQueue(_PipeLikeQueue):
        def get(self, timeout=None):
            nonlocal now
            now += 0.01
            return super().get(timeout)

    monkeypatch.setattr("lerobot.rl.queue.platform.system", lambda: "Darwin")
    # Replace the module's `time`, not `time.monotonic`, so that nothing else sees the fake clock.
    monkeypatch.setattr("lerobot.rl.queue.time", _FakeTime)
    monkeypatch.setattr("lerobot.rl.queue.MACOS_DRAIN_MAX_S", 0.1, raising=False)
    queue = _SlowQueue(range(100))

    result = get_last_item_from_queue(queue, block=block)

    # It read past the first item, then gave up well before the last one.
    assert 0 < result < 99
    assert not queue.empty()


def test_get_last_item_macos_large_items_with_torch_queue(monkeypatch):
    """Large items take a while to pass through the queue's pipe; the macOS drain must still reach the last one."""
    monkeypatch.setattr("lerobot.rl.queue.platform.system", lambda: "Darwin")
    payload = b"\0" * 1_000_000
    for _ in range(10):
        queue = TorchMPQueue()
        try:
            for i in range(5):
                queue.put((i, payload))

            result = get_last_item_from_queue(queue, block=True, timeout=5.0)

            assert result[0] == 4
            assert get_last_item_from_queue(queue, block=False) is None
        finally:
            # Items left unread would otherwise keep the queue's feeder thread, and the test run, from exiting.
            queue.cancel_join_thread()
            queue.close()
