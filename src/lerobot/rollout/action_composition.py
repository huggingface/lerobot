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

"""Combine policy actions, explicitly selected human channels, and held joints."""

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.processor import (
    HoldUncommandedJointsProcessorStep,
    RobotProcessorPipeline,
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.teleoperators import Teleoperator


class ActionComposition:
    """Compose commands before robot processing and recording, once per motor tick."""

    def __init__(
        self,
        robot_features: dict[str, type | tuple],
        policy_keys: list[str],
        teleop: Teleoperator | None,
        teleop_processor: RobotProcessorPipeline,
        teleop_keys: list[str],
    ) -> None:
        unknown = set(teleop_keys) - robot_features.keys()
        if unknown:
            raise ValueError(f"Unknown teleop_action_keys: {sorted(unknown)}")
        if teleop_keys and teleop is None:
            raise ValueError("Human action channels require a teleoperator")
        if teleop is not None and (missing := set(teleop_keys) - teleop.action_features.keys()):
            raise ValueError(f"Teleoperator does not provide human action channels: {sorted(missing)}")
        unowned = robot_features.keys() - set(policy_keys) - set(teleop_keys)
        if unsupported := {key for key in unowned if not key.endswith(".pos")}:
            raise ValueError(
                f"Every non-position action must have a policy or human owner: {sorted(unsupported)}"
            )
        self.teleop = teleop
        self.teleop_processor = teleop_processor
        self.teleop_keys = tuple(teleop_keys)
        self._hold = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
            steps=[HoldUncommandedJointsProcessorStep(tuple(sorted(unowned)))],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

    def __call__(self, action: RobotAction, observation: RobotObservation) -> RobotAction:
        combined = dict(action)
        if self.teleop_keys and self.teleop is not None:
            raw_human = self.teleop.get_action()
            if missing := set(self.teleop_keys) - raw_human.keys():
                raise KeyError(f"Missing human action channels: {sorted(missing)}")
            human = self.teleop_processor((raw_human, observation))
            # Index explicitly: a missing command is an error, never a stale arm target.
            combined.update({key: human[key] for key in self.teleop_keys})
        return self._hold((combined, observation))

    def reset(self) -> None:
        self._hold.reset()
        self.teleop_processor.reset()
