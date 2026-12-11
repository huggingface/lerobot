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

import platform
import time
from contextlib import suppress
from queue import Empty
from typing import Any

from torch.multiprocessing import Queue

# Longest the macOS drain waits for each next item before deciding the queue is empty. The next
# item of a backlog normally starts arriving within ~10 ms, even for 20 MB items under full CPU load.
MACOS_DRAIN_TIMEOUT_S = 0.05
# Longest the macOS drain runs in total, so that a producer that never pauses can't keep it going.
MACOS_DRAIN_MAX_S = 1.0


def get_last_item_from_queue(queue: Queue, block=True, timeout: float | None = 0.1) -> Any:
    """Empty the queue and return its newest item, or None if there is none.

    With `block=True`, wait up to `timeout` seconds for a first item (`None` waits indefinitely).

    On macOS, reading an item also costs a wait of up to `MACOS_DRAIN_TIMEOUT_S` for a newer one, even
    with `block=False`. If items keep arriving, the drain stops after about `MACOS_DRAIN_MAX_S` and
    returns the newest item read so far.
    """
    if block:
        try:
            item = queue.get(timeout=timeout)
        except Empty:
            return None
    else:
        item = None

    # Drain queue and keep only the most recent parameters
    if platform.system() == "Darwin":
        # On Mac, avoid using `qsize` due to unreliable implementation.
        # There is a comment on `qsize` code in the Python source:
        # Raises NotImplementedError on Mac OSX because of broken sem_getvalue()
        #
        # Without `qsize`, read until nothing more arrives. A multiprocessing queue sends each
        # item through a pipe from a background thread, so `get_nowait()` raises `Empty` while
        # the next item is still on its way. Stopping there returns an old item and leaves the
        # newer ones queued (https://github.com/huggingface/lerobot/issues/1523), so wait a
        # little for each next item instead, never longer than the caller waits for the first.
        if not block:
            try:
                item = queue.get_nowait()
            except Empty:
                return None
        drain_timeout = MACOS_DRAIN_TIMEOUT_S if timeout is None else min(timeout, MACOS_DRAIN_TIMEOUT_S)
        deadline = time.monotonic() + MACOS_DRAIN_MAX_S
        with suppress(Empty):
            while time.monotonic() < deadline:
                item = queue.get(timeout=drain_timeout)

        return item

    # Details about using qsize in https://github.com/huggingface/lerobot/issues/1523
    while queue.qsize() > 0:
        with suppress(Empty):
            item = queue.get_nowait()

    return item
