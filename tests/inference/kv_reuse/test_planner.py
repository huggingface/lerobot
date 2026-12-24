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

from lerobot.inference.kv_reuse.planner import ReuseLevel, plan_level

TOP = "observation.images.top"
WRIST = "observation.images.wrist"
BOTH_REUSABLE = {TOP: True, WRIST: True}


def _plan(cameras, **overrides):
    kwargs = {
        "state_same": True,
        "task_same": True,
        "refresh_due": False,
        "state_in_prefix": True,
    }
    kwargs.update(overrides)
    return plan_level(cameras, **kwargs)


def test_everything_unchanged_reuses_the_prefix_wholesale():
    assert _plan(BOTH_REUSABLE) is ReuseLevel.L0


def test_a_state_change_keeps_the_vision_tokens_but_rebuilds_the_prefix():
    # The state sits inside the bidirectional prefix for this architecture, so every prefix layer
    # is invalid -- but the image tokens depend on the images alone and survive.
    assert _plan(BOTH_REUSABLE, state_same=False) is ReuseLevel.L1


def test_a_state_change_is_harmless_when_the_state_is_not_in_the_prefix():
    assert _plan(BOTH_REUSABLE, state_same=False, state_in_prefix=False) is ReuseLevel.L0


def test_one_moved_camera_recomputes_every_camera():
    # Reuse is per call, not per camera: the tower runs as one batched call over all cameras, and
    # re-encoding a subset measured slower than the batched call it would replace.
    assert _plan({TOP: False, WRIST: True}) is ReuseLevel.FULL


def test_every_camera_moved_recomputes_everything():
    assert _plan({TOP: False, WRIST: False}) is ReuseLevel.FULL


@pytest.mark.parametrize("override", [{"refresh_due": True}, {"task_same": False}])
def test_nothing_is_reused_when_the_call_is_disqualified(override):
    assert _plan(BOTH_REUSABLE, **override) is ReuseLevel.FULL


def test_no_cameras_is_not_a_reuse_hit():
    # An empty camera set means "every camera agreed" under a naive reading, which would reuse a
    # prefix on the strength of having checked nothing.
    assert _plan({}) is ReuseLevel.FULL
