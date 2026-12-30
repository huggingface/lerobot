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

import logging

import numpy as np
import pytest

from lerobot.robots.utils import ensure_safe_goal_position


def test_ensure_safe_goal_position_clamps_and_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="lerobot.robots.utils"):
        result = ensure_safe_goal_position({"j1": (2.0, 0.0), "j2": (-3.0, 0.0), "j3": (0.5, 0.0)}, 1.0)

    assert result == {"j1": 1.0, "j2": -1.0, "j3": 0.5}
    assert "clamped to be safe" in caplog.text
    assert "j1" in caplog.text
    assert "j2" in caplog.text
    assert "j3" not in caplog.text


def test_ensure_safe_goal_position_empty_positions(caplog):
    with caplog.at_level(logging.WARNING, logger="lerobot.robots.utils"):
        result = ensure_safe_goal_position({}, 1.0)

    assert result == {}
    assert caplog.text == ""


def test_ensure_safe_goal_position_zero_limit_holds_present_position():
    result = ensure_safe_goal_position({"j1": (2.0, 1.5)}, 0.0)
    assert result == {"j1": 1.5}


def test_ensure_safe_goal_position_dict_limits():
    result = ensure_safe_goal_position(
        {"j1": (5.0, 0.0), "j2": (-5.0, 0.0)},
        {"j1": 1.5, "j2": 2.0},
    )
    assert result == {"j1": 1.5, "j2": -2.0}


def test_ensure_safe_goal_position_rejects_mismatched_keys():
    with pytest.raises(ValueError, match="keys must match"):
        ensure_safe_goal_position({"j1": (1.0, 0.0)}, {"j2": 1.0})


def test_ensure_safe_goal_position_rejects_invalid_limit_type():
    with pytest.raises(TypeError):
        ensure_safe_goal_position({"j1": (1.0, 0.0)}, "1.0")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), np.float32("nan")])
def test_ensure_safe_goal_position_rejects_non_finite_goal_pos(bad_value):
    with pytest.raises(ValueError, match=r"Goal position for 'j1' must be finite"):
        ensure_safe_goal_position({"j1": (bad_value, 0.0)}, 1.0)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), np.float32("nan")])
def test_ensure_safe_goal_position_rejects_non_finite_present_pos(bad_value):
    with pytest.raises(ValueError, match=r"Present position for 'j1' must be finite"):
        ensure_safe_goal_position({"j1": (0.0, bad_value)}, 1.0)


@pytest.mark.parametrize("bad_limit", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_ensure_safe_goal_position_rejects_invalid_scalar_limit(bad_limit):
    with pytest.raises(ValueError, match=r"max_relative_target must be finite and non-negative"):
        ensure_safe_goal_position({"j1": (1.0, 0.0)}, bad_limit)


@pytest.mark.parametrize("bad_limit", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_ensure_safe_goal_position_rejects_invalid_scalar_limit_empty_positions(bad_limit):
    with pytest.raises(ValueError, match=r"max_relative_target must be finite and non-negative"):
        ensure_safe_goal_position({}, bad_limit)


@pytest.mark.parametrize("bad_limit", [float("nan"), float("inf"), float("-inf"), -1.0, np.float32("nan")])
def test_ensure_safe_goal_position_rejects_invalid_dict_limit(bad_limit):
    with pytest.raises(ValueError, match=r"max_relative_target for 'j1' must be finite and non-negative"):
        ensure_safe_goal_position({"j1": (1.0, 0.0)}, {"j1": bad_limit})
