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
from dataclasses import replace

import numpy as np

from .controller import Controller, LowLevelState


class JointMap:
    """Resolve the controller's joint layout against a robot once, before touching hardware."""

    def __init__(
        self, robot_state: tuple[str, ...], writable: tuple[str, ...], controller: Controller
    ) -> None:
        inputs, outputs = controller.state_joint_names, controller.target_joint_names
        for label, names in (
            ("robot state", robot_state),
            ("writable joints", writable),
            ("controller state", inputs),
            ("controller targets", outputs),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate joint names in {label}: {names}")

        self._targets = frozenset(outputs)
        optional = controller.optional_target_joint_names
        if unknown := optional - self._targets:
            raise ValueError(f"Optional joints not declared as controller targets: {sorted(unknown)}")
        if missing := frozenset(inputs).difference(robot_state):
            raise ValueError(f"Robot is missing controller state joints: {sorted(missing)}")
        if missing := self._targets.difference(writable, optional):
            raise ValueError(f"Robot cannot drive required controller joints: {sorted(missing)}")
        self._omit = optional.difference(writable)
        self._required = self._targets - self._omit

        self._robot_width, self._input_width = len(robot_state), len(inputs)
        self._read = None if inputs == robot_state else [robot_state.index(name) for name in inputs]
        # Gains and homing poses go the other way and must cover the robot's whole parameter vector.
        self._write = (
            [inputs.index(name) for name in robot_state]
            if self._read is not None and len(inputs) == len(robot_state)
            else None
        )

    def state(self, sample: LowLevelState) -> LowLevelState:
        if sample.q.shape != (self._robot_width,) or sample.dq.shape != (self._robot_width,):
            raise ValueError(f"Robot q and dq must each match its {self._robot_width} declared state joints")
        if self._read is None:
            return sample
        return replace(sample, q=sample.q[self._read], dq=sample.dq[self._read])

    def robot_parameter(self, values: np.ndarray | None, name: str) -> np.ndarray | None:
        if values is None:
            return None
        if values.shape != (self._input_width,) or self._input_width != self._robot_width:
            raise ValueError(f"Controller {name} must supply one value for every robot state joint")
        return values if self._write is None else values[self._write]

    def targets(self, values: dict[str, float]) -> dict[str, float]:
        """Check one step's targets, and drop those this embodiment lacks. Nothing partial gets through."""
        if unknown := values.keys() - self._targets:
            raise ValueError(f"Controller emitted undeclared joint targets: {sorted(unknown)}")
        if missing := self._required - values.keys():
            raise ValueError(f"Controller emitted no target for {sorted(missing)}")
        if nonfinite := [key for key, value in values.items() if not math.isfinite(value)]:
            raise ValueError(f"Controller emitted nonfinite targets for {sorted(nonfinite)}")
        if self._omit:
            return {key: value for key, value in values.items() if key not in self._omit}
        return values
