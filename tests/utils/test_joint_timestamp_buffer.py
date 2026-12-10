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

from lerobot.utils.joint_timestamp_buffer import JointTimestampBuffer


def test_get_nearest_returns_closest_entry():
    buf = JointTimestampBuffer(maxlen=4)
    buf.append(0.0, {"a": 0})
    buf.append(10.0, {"a": 10})
    buf.append(20.0, {"a": 20})

    assert buf.get_nearest(11.0) == {"a": 10}
    assert buf.get_nearest(19.0) == {"a": 20}
    # 15.0 is equidistant from 10 and 20; ties resolve to the earlier entry.
    assert buf.get_nearest(15.0) == {"a": 10}


def test_get_nearest_empty_raises():
    buf = JointTimestampBuffer()
    with pytest.raises(ValueError):
        buf.get_nearest(1.0)


def test_get_nearest_clamps_to_edges():
    buf = JointTimestampBuffer(maxlen=4)
    buf.append(10.0, {"a": 10})
    buf.append(20.0, {"a": 20})

    # Before the earliest entry → earliest entry.
    assert buf.get_nearest(0.0) == {"a": 10}
    # After the latest entry → latest entry.
    assert buf.get_nearest(30.0) == {"a": 20}


def test_maxlen_drops_oldest():
    buf = JointTimestampBuffer(maxlen=3)
    buf.append(0.0, {"a": 0})
    buf.append(10.0, {"a": 10})
    buf.append(20.0, {"a": 20})
    buf.append(30.0, {"a": 30})

    # 0.0 was evicted; the closest remaining entry is 10.0.
    assert buf.get_nearest(0.0) == {"a": 10}
