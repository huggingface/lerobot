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

from collections import deque
from typing import Any


class JointTimestampBuffer:
    """Fixed-size ring buffer of ``(timestamp, joints)`` pairs for eye-hand sync.

    Joint angles are read over the real-time motor bus (~1ms) while camera frames
    are grabbed asynchronously and are therefore "stale" by a few tens of ms. To
    pair a frame with the joint angles at the instant the frame was *captured*, we
    keep a ring buffer of ``(monotonic_timestamp, joints)`` and look up the entry
    nearest to the frame's capture timestamp.
    """

    def __init__(self, maxlen: int = 512):
        self._timestamps: deque[float] = deque(maxlen=maxlen)
        self._joints: deque[Any] = deque(maxlen=maxlen)

    def append(self, timestamp: float, joints: Any) -> None:
        """Record joint angles at the given monotonic timestamp."""
        self._timestamps.append(timestamp)
        self._joints.append(joints)

    def get_nearest(self, timestamp: float) -> Any:
        """Return the joints entry whose timestamp is closest to ``timestamp``.

        Ties (two entries equidistant from ``timestamp``) resolve to the earlier
        entry. Queries before the oldest entry return the oldest; queries after
        the newest entry return the newest.
        """
        if not self._timestamps:
            raise ValueError("JointTimestampBuffer is empty; append before querying.")
        best_idx = 0
        best_dist = abs(self._timestamps[0] - timestamp)
        for i in range(1, len(self._timestamps)):
            dist = abs(self._timestamps[i] - timestamp)
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        return self._joints[best_idx]
