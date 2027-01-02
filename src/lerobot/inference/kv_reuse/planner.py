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

"""Pick how much of a VLA's prefix can be skipped on one call.

Policy-agnostic. The one model-dependent input is ``state_in_prefix``, which the adapter supplies
because the answer differs per architecture: pi0.5 formats its discretised robot state into the
prompt string, so it sits inside the fully bidirectional prefix and a state change invalidates
every prefix layer; architectures that feed state only to the action expert keep their prefix.

Reuse is per *call*, not per camera: one moved camera recomputes the vision tower for all of them.
A VLA runs its tower as a single batched call over every camera, because one 224x224 image
underfills an accelerator, so re-encoding a subset means several small calls instead of one large
one -- which measured *slower* than the batched call it replaces once more than about a third of the
cameras had moved.
"""

from __future__ import annotations

from enum import Enum


class ReuseLevel(Enum):
    """What a call gets to skip. Ordered cheapest-first."""

    L0 = "L0"
    """Reuse the prefix KV wholesale; run only the action head."""

    L1 = "L1"
    """Reuse every camera's vision tokens; rebuild the prefix over them."""

    FULL = "FULL"
    """Recompute everything."""


def plan_level(
    cameras: dict[str, bool],
    *,
    state_same: bool,
    task_same: bool,
    refresh_due: bool,
    state_in_prefix: bool,
) -> ReuseLevel:
    """Return the level for this call.

    Args:
        cameras (`dict[str, bool]`):
            Per camera, whether its cached vision tokens are reusable, in prefix order. Why a camera is
            reusable -- byte-identical, or within the noise threshold -- does not change the plan, so
            [`~lerobot.inference.kv_reuse.frame_check.CameraDecision`] is collapsed to a bool before it
            gets here.
        state_same (`bool`):
            Whether every non-image input the prefix depends on is unchanged from what the cached prefix KV
            was built from.
        task_same (`bool`):
            Whether the task instruction is unchanged.
        refresh_due (`bool`):
            Whether a forced full recompute is owed on this call.
        state_in_prefix (`bool`):
            Whether a state change invalidates the prefix KV.

    Returns:
        `ReuseLevel`: The level to execute.

    Note:
        The forced refresh is deliberately unconditional rather than gated on an accuracy
        detector. An action-level detector cannot see the drift that chained reuse causes: each
        step looks like the last one, which is exactly what reuse was asked to assume.
    """
    if refresh_due or not task_same:
        return ReuseLevel.FULL

    # An empty camera set means "every camera agreed" under a naive reading, which would reuse a
    # prefix on the strength of having checked nothing.
    if not cameras:
        return ReuseLevel.FULL

    if not all(cameras.values()):
        return ReuseLevel.FULL

    # Every camera is reusable. The prefix KV survives too, but only if nothing else feeding it
    # moved; otherwise the vision tokens are still good and just the prefix is rebuilt over them.
    prefix_valid = state_same or not state_in_prefix
    return ReuseLevel.L0 if prefix_valid else ReuseLevel.L1


__all__ = ["ReuseLevel", "plan_level"]
