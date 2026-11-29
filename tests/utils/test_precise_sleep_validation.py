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

from types import SimpleNamespace

import pytest

from lerobot.utils import robot_utils


@pytest.mark.parametrize("system", ["Darwin", "Windows", "Linux"])
@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), -float("inf")])
def test_precise_sleep_rejects_nonfinite_duration(monkeypatch, system, seconds):
    monkeypatch.setattr(robot_utils.platform, "system", lambda: system)

    def unexpected_wait(*args):
        pytest.fail("nonfinite duration must be rejected before reading the clock or sleeping")

    monkeypatch.setattr(
        robot_utils, "time", SimpleNamespace(perf_counter=unexpected_wait, sleep=unexpected_wait)
    )
    with pytest.raises(ValueError, match="seconds must be finite"):
        robot_utils.precise_sleep(seconds)


@pytest.mark.parametrize("seconds", [0.0, -0.1])
def test_precise_sleep_keeps_finite_nonpositive_duration_noop(monkeypatch, seconds):
    def unexpected_wait(*args):
        pytest.fail("nonpositive duration should not sleep")

    monkeypatch.setattr(robot_utils, "time", SimpleNamespace(sleep=unexpected_wait))
    robot_utils.precise_sleep(seconds)
