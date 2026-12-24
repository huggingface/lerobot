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

import math

import numpy as np
import pytest

from lerobot.robots.utils import ensure_safe_goal_position


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, np.float32("nan")])
@pytest.mark.parametrize("field", ["goal_pos", "present_pos"])
def test_rejects_non_finite_positions(bad, field, caplog):
    wrist = (bad, 0.0) if field == "goal_pos" else (1.0, bad)
    with pytest.raises(ValueError, match=rf"{field}.*wrist.*finite"):
        ensure_safe_goal_position({"elbow": (10.0, 0.0), "wrist": wrist}, 2.0)
    assert not caplog.records


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
@pytest.mark.parametrize("per_joint", [False, True])
def test_rejects_invalid_relative_limit(bad, per_joint):
    limit = {"elbow": 2.0, "wrist": bad} if per_joint else bad
    with pytest.raises(ValueError, match="max_relative_target.*finite and non-negative") as error:
        ensure_safe_goal_position({"elbow": (1.0, 0.0), "wrist": (0.0, 0.0)}, limit)
    if per_joint:
        assert "wrist" in str(error.value)


def test_rejects_invalid_scalar_limit_even_without_joints():
    with pytest.raises(ValueError, match="max_relative_target"):
        ensure_safe_goal_position({}, math.nan)


def test_clamps_finite_positions_and_warns_once(caplog):
    positions = {"elbow": (10, 1), "wrist": (-10.0, 1.0), "gripper": (np.float32(5), 2.0)}
    limits = {"elbow": 2.0, "wrist": 3.0, "gripper": 0.0}
    assert ensure_safe_goal_position(positions, limits) == {"elbow": 3.0, "wrist": -2.0, "gripper": 2.0}
    assert len(caplog.records) == 1
    assert "clamped" in caplog.text


def test_preserves_in_range_positions_without_warning(caplog):
    assert ensure_safe_goal_position({"wrist": (np.float32(1.5), 1)}, 2.0) == {"wrist": 1.5}
    assert not caplog.records


def test_preserves_relative_limit_contract():
    with pytest.raises(ValueError, match="keys must match"):
        ensure_safe_goal_position({"wrist": (1.0, 0.0)}, {"elbow": 2.0})
    with pytest.raises(TypeError):
        ensure_safe_goal_position({"wrist": (1.0, 0.0)}, (math.nan,))
