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

import math

import pytest

from lerobot.robots.utils import ensure_safe_goal_position


def test_clamps_goal_position_when_it_exceeds_the_relative_limit():
    assert ensure_safe_goal_position({"j1": (2.0, 0.0)}, 1.0) == {"j1": 1.0}
    assert ensure_safe_goal_position({"j1": (0.25, 0.0)}, 1.0) == {"j1": 0.25}
    assert ensure_safe_goal_position({"j1": (0.0, 2.0)}, {"j1": 1.0}) == {"j1": 1.0}


@pytest.mark.parametrize(
    ("goal_present_pos", "max_relative_target", "field"),
    [
        ({"j1": (math.nan, 0.0)}, 1.0, "goal_pos"),
        ({"j1": (math.inf, 0.0)}, 1.0, "goal_pos"),
        ({"j1": (-math.inf, 0.0)}, 1.0, "goal_pos"),
        ({"j1": (0.0, math.nan)}, 1.0, "present_pos"),
        ({"j1": (0.0, math.inf)}, 1.0, "present_pos"),
        ({"j1": (2.0, 0.0)}, math.nan, "max_relative_target"),
        ({"j1": (2.0, 0.0)}, math.inf, "max_relative_target"),
        ({"j1": (2.0, 0.0)}, {"j1": math.nan}, "max_relative_target"),
        ({"j1": (2.0, 0.0)}, {"j1": math.inf}, "max_relative_target"),
    ],
)
def test_non_finite_values_raise_value_error(goal_present_pos, max_relative_target, field):
    with pytest.raises(ValueError, match=rf"{field} for joint 'j1' must be finite"):
        ensure_safe_goal_position(goal_present_pos, max_relative_target)
