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

"""Validation shared by network robots accepting planar base commands."""

from math import isfinite

from lerobot.lerobot_types import RobotAction

BASE_AXES = ("x.vel", "y.vel", "theta.vel")


def bounded_base_action(action: RobotAction, limits: tuple[float, float, float]) -> dict[str, float]:
    """Fill omitted axes with zero and clamp finite commands to per-axis limits."""
    values = {key: float(action.get(key, 0.0)) for key in BASE_AXES}
    if any(not isfinite(value) for value in values.values()):
        raise ValueError("Base velocities must be finite.")
    return {key: max(-limit, min(limit, values[key])) for key, limit in zip(BASE_AXES, limits, strict=True)}


def validate_positive(**values: float) -> None:
    for name, value in values.items():
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
