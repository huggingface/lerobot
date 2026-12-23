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

import pytest

from lerobot.robots.utils import ensure_safe_goal_position


def test_ensure_safe_goal_position_clamps_finite_targets():
    goal_present_pos = {"joint_a": (25.0, 10.0), "joint_b": (-10.0, 2.0), "joint_c": (12.0, 10.0)}
    assert ensure_safe_goal_position(goal_present_pos, 5.0) == {
        "joint_a": 15.0,
        "joint_b": -3.0,
        "joint_c": 12.0,
    }
    assert ensure_safe_goal_position(goal_present_pos, {"joint_a": 3.0, "joint_b": 4.0, "joint_c": 5.0}) == {
        "joint_a": 13.0,
        "joint_b": -2.0,
        "joint_c": 12.0,
    }


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("max_relative_target", [5.0, {"joint_a": 5.0}])
def test_ensure_safe_goal_position_rejects_non_finite_goal(bad_value, max_relative_target):
    with pytest.raises(ValueError, match="non-finite goal position"):
        ensure_safe_goal_position({"joint_a": (bad_value, 10.0)}, max_relative_target)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("max_relative_target", [5.0, {"joint_a": 5.0}])
def test_ensure_safe_goal_position_rejects_non_finite_present(bad_value, max_relative_target):
    with pytest.raises(ValueError, match="non-finite present position"):
        ensure_safe_goal_position({"joint_a": (10.0, bad_value)}, max_relative_target)


@pytest.mark.parametrize("bad_cap", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_ensure_safe_goal_position_rejects_invalid_max_relative_target(bad_cap):
    with pytest.raises(ValueError, match="Invalid max_relative_target"):
        ensure_safe_goal_position({"joint_a": (12.0, 10.0)}, bad_cap)
    with pytest.raises(ValueError, match="Invalid max_relative_target"):
        ensure_safe_goal_position({"joint_a": (12.0, 10.0)}, {"joint_a": bad_cap})
