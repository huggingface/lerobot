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

"""A sim env behind the `Robot` interface, run locally or on an env server."""

import threading
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from lerobot.envs import make_task_env
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.motors import MotorCalibration
from lerobot.sim import EnvDescriptor, StepResult
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE, OBS_STR
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.feature_spec import FeatureSpec

from ..config import RobotConfig
from ..robot import Robot
from .config_sim_robot import SimRobotConfig
from .twins import simulate

if TYPE_CHECKING:
    from lerobot.env_server import RemoteVectorEnv
    from lerobot.sim import LocalVectorEnv


class SimRobot(Robot):
    """A simulated environment as a robot: swappable with hardware.

    Each action advances the environment by one step. When an episode ends, the robot stays in its final state
    and ignores actions until `start_episode` is called; `latest` keeps the final reward, termination and
    success. `robot_type` is the body the environment declares, or `sim_robot` if it declares none.

    Built from another robot's config (`--robot.type=so101_follower --robot.env.*`), it runs that robot class
    with its transports swapped for twins that read the environment's state and write its action (see
    `twins.py`). The robot's features, limits and controllers apply as on hardware; the cameras are the
    environment's. The environment steps once per `send_action`, or, for robots that drive their bus from their
    own control loop, whenever that loop reads the state.
    """

    config_class = SimRobotConfig
    name = "sim_robot"
    supports_command_hold = True

    def __init__(self, config: RobotConfig):
        if config.env is None:
            raise ValueError(f"A sim robot runs in an env: set --robot.env for {config.type}")
        super().__init__(config)
        self.config = config
        self._connected = False
        self.latest: StepResult | None = None
        # Use the env's suite if `task` names exactly one; otherwise the sim's first suite.
        task = config.env.task
        task_group = task if task and "," not in task else None
        task_id = config.task_id if isinstance(config, SimRobotConfig) else None
        # Build the env here, not in connect(): scripts read the features and descriptor before connecting.
        self._env: LocalVectorEnv | RemoteVectorEnv = make_task_env(config.env, task_group, task_id)
        descriptor = self._env.descriptor
        self.robot_type = descriptor.robot_type or self.name
        state = next((feature for feature in descriptor.features if feature.name == OBS_STATE), None)
        if state is None or not state.names:
            self._env.close()
            raise ValueError(f"A sim robot needs an {OBS_STATE} feature with component names")
        self._state_feature: FeatureSpec = state
        # The command the env steps with: what the robot's twins wrote last, kept until they write again.
        self._command: dict[str, float] = {}
        self._lock = threading.Lock()
        # The robot class this env runs, if any; otherwise the env's own features are the robot's.
        self.robot: Robot | None = None
        # Whether the env steps once per send_action, rather than from the robot's own control loop.
        self.steps_on_action = True
        # The calibration the env declares for the robot it simulates, in the env's motor names.
        self.env_calibration: dict[str, MotorCalibration] = {
            name: MotorCalibration(**values)
            for name, values in (descriptor.config.get("calibration") or {}).items()
        }
        if not isinstance(config, SimRobotConfig):
            try:
                self.robot, self.steps_on_action = simulate(replace(config, env=None), self)
            except BaseException:
                self._env.close()
                raise
            self.name = self.robot.name
            # As recorded on hardware: a client's own type, not the type of the robot its env simulates.
            self.robot_type = self.robot.robot_type
            # Teleoperators read it to prefix an arm's action on a mobile manipulator (LeKiwi's `arm_`).
            if hasattr(self.robot, "arm_action_prefix"):
                self.arm_action_prefix: str = self.robot.arm_action_prefix
        self._camera_names: dict[str, str] = {
            feature.name: feature.name.removeprefix(f"{OBS_IMAGES}.").removeprefix(f"{OBS_STR}.")
            for feature in descriptor.features
            if feature.kind == "rgb"
        }
        # Name cameras like a real robot's dataset (observation.images.<camera>), whatever the env calls them.
        self.descriptor: EnvDescriptor = replace(
            descriptor,
            features=tuple(
                replace(feature, name=f"{OBS_IMAGES}.{self._camera_names[feature.name]}")
                if feature.kind == "rgb"
                else feature
                for feature in descriptor.features
            ),
        )

    @property
    def cameras(self) -> dict[str, str]:
        """Map each camera name to its observation feature, keyed like a real robot's cameras."""
        return {camera: f"{OBS_IMAGES}.{camera}" for camera in self._camera_names.values()}

    @property
    def _state_ft(self) -> dict[str, type]:
        return dict.fromkeys(self._state_feature.names, float)

    @property
    def _cameras_ft(self) -> dict[str, tuple[int, ...]]:
        return {
            f.name.removeprefix(f"{OBS_IMAGES}."): f.shape
            for f in self.descriptor.features
            if f.kind == "rgb"
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple[int, ...]]:
        state_ft = self._state_ft if self.robot is None else self.robot.observation_features
        return {**state_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        if self.robot is not None:
            return self.robot.action_features
        return dict.fromkeys(self.descriptor.action_feature.names, float)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        # Start the first episode so the robot has a state to observe.
        try:
            self.start_episode()
            if self.robot is not None:
                self.robot.connect()
        except BaseException:
            self.disconnect()
            raise
        self._connected = True

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs_dict: RobotObservation = self.read_state() if self.robot is None else self.robot.get_observation()
        result = self._env.latest
        for feature_name, cam_key in self._camera_names.items():
            obs_dict[cam_key] = result.obs[feature_name][0]
        return obs_dict

    def read_state(self) -> dict[str, float]:
        """The env's latest state, by component name."""
        state = self._env.latest.obs[self._state_feature.name][0]
        return {name: float(value) for name, value in zip(self._state_feature.names, state, strict=True)}

    def write_command(self, values: dict[str, float]) -> None:
        """Set some of the env's action components; the next step sends them."""
        unknown = set(values) - set(self.descriptor.action_feature.names)
        if unknown:
            raise ValueError(f"The env takes no action named {sorted(unknown)}")
        with self._lock:
            self._command.update(values)

    def step(self) -> None:
        """Step the env with the latest command; nothing once the episode has ended."""
        names = self.descriptor.action_feature.names
        with self._lock:
            values = np.asarray([[self._command[name] for name in names]], dtype=np.float32)
        if not self.episode_ended:
            self._env.step(values)
            self.latest = self._env.latest

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        if self.robot is not None:
            sent = self.robot.send_action(action)
        else:
            names = self.descriptor.action_feature.names
            if set(action) != set(names):
                raise ValueError(
                    f"This sim robot takes exactly the actions {list(names)}; missing "
                    f"{sorted(set(names) - set(action))}, unknown {sorted(set(action) - set(names))}. A "
                    "teleoperator must send the simulated robot's action names, as for the real follower."
                )
            # The env steps in float32.
            sent = {name: float(np.float32(action[name])) for name in names}
            self.write_command(sent)
        if self.steps_on_action:
            self.step()
        return sent

    def start_episode(self, seed: int | None = None) -> None:
        """Reset the environment; a `seed` makes the episode repeatable.

        A robot class is reconnected around the reset, so it starts again from the reset state.
        """
        reconnect = self.robot if self.robot is not None and self.robot.is_connected else None
        if reconnect is not None:
            reconnect.disconnect()
        self._env.reset(seed=seed)
        self.latest = self._env.latest
        # Until the robot commands, hold the reset positions, with zero for the rest (velocities, gains, torques).
        state = self.read_state()
        with self._lock:
            self._command = {name: state.get(name, 0.0) for name in self.descriptor.action_feature.names}
        if reconnect is not None:
            reconnect.connect()

    @property
    def episode_ended(self) -> bool:
        return self.latest is not None and bool(self.latest.terminated[0] or self.latest.truncated[0])

    def hold(self) -> None:
        """Nothing to do: the env keeps the last command."""

    def disconnect(self) -> None:
        # Not decorated: it must also close an env that was built but never connected.
        if self.robot is not None and self.robot.is_connected:
            self.robot.disconnect()
        self._env.close()
        self._connected = False
