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

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

import lerobot.envs as envs
from lerobot.cameras import DepthCamera, make_cameras_from_configs
from lerobot.controllers import LowLevelState, require_controlled
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.import_utils import _unitree_sdk_available, require_package

from ..robot import Robot
from .config_unitree_g1 import UnitreeG1Config
from .g1_embodiments import get_g1_embodiment
from .g1_kinematics import G1_29_ArmIK
from .g1_utils import NUM_MOTORS, G1_29_JointIndex, get_gravity_orientation
from .sim import G1SimChannel

if TYPE_CHECKING or _unitree_sdk_available:
    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize as _SDKChannelFactoryInitialize,
        ChannelPublisher as _SDKChannelPublisher,
        ChannelSubscriber as _SDKChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (
        LowCmd_ as hg_LowCmd,
        LowState_ as hg_LowState,
    )
    from unitree_sdk2py.utils.crc import CRC
else:
    _SDKChannelFactoryInitialize = None
    _SDKChannelPublisher = None
    _SDKChannelSubscriber = None
    unitree_hg_msg_dds__LowCmd_ = None
    hg_LowCmd = None
    hg_LowState = None
    CRC = None

if TYPE_CHECKING:
    import gymnasium as gym

    from lerobot.controllers import LowLevelControl

logger = logging.getLogger(__name__)


# DDS topic names follow Unitree SDK naming conventions
# ruff: noqa: N816
kTopicLowCommand_Debug = "rt/lowcmd"
kTopicLowState = "rt/lowstate"


@dataclass
class MotorState:
    q: float | None = None  # position
    dq: float | None = None  # velocity
    tau_est: float | None = None  # estimated torque
    temperature: float | None = None  # motor temperature


@dataclass
class IMUState:
    quaternion: list[float] | None = None  # [w, x, y, z]
    gyroscope: list[float] | None = None  # [x, y, z] angular velocity (rad/s)
    accelerometer: list[float] | None = None  # [x, y, z] linear acceleration (m/s²)
    rpy: list[float] | None = None  # [roll, pitch, yaw] (rad)
    temperature: float | None = None  # IMU temperature


# g1 observation class
@dataclass
class G1LowState:
    # Keep transport indexing even when some joints are absent from the embodiment.
    motor_state: list[MotorState] = field(default_factory=lambda: [MotorState() for _ in range(NUM_MOTORS)])
    imu_state: IMUState = field(default_factory=IMUState)
    wireless_remote: bytes | None = None  # Raw wireless remote data
    mode_machine: int = 0  # Robot mode
    # time.monotonic() when the message this was decoded from arrived.
    received_at: float = field(default_factory=time.monotonic)


_MAX_FLOAT32 = float(np.finfo(np.float32).max)

# Preserve imports used by existing G1-29 controllers and downstream integrations.
G1_29_LowState = G1LowState


class UnitreeG1(Robot):
    config_class = UnitreeG1Config
    name = "unitree_g1"
    state_joint_names = tuple(f"{G1_29_JointIndex(slot).name}.q" for slot in range(NUM_MOTORS))

    def __init__(self, config: UnitreeG1Config) -> None:
        require_package("unitree-sdk2py", extra="unitree_g1", import_name="unitree_sdk2py")
        super().__init__(config)

        logger.info("Initialize UnitreeG1...")

        self.config = config
        self.embodiment = get_g1_embodiment(config.embodiment)
        self.joint_index = self.embodiment.joint_index
        self.arm_index = self.embodiment.arm_index
        self.control_dt = config.control_dt

        # Initialize cameras config (ZMQ-based) - actual connection in connect()
        self._cameras = make_cameras_from_configs(config.cameras)

        # Import channel classes based on mode
        if config.is_simulation:
            self._ChannelFactoryInitialize = _SDKChannelFactoryInitialize
            self._ChannelPublisher = _SDKChannelPublisher
            self._ChannelSubscriber = _SDKChannelSubscriber
        else:
            from .unitree_sdk2_socket import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )

            self._ChannelFactoryInitialize = ChannelFactoryInitialize
            self._ChannelPublisher = ChannelPublisher
            self._ChannelSubscriber = ChannelSubscriber

        # Initialize state variables
        self.sim_env = None
        self._sim_channel: G1SimChannel | None = None
        self._env_wrapper: dict[str, dict[int, gym.vector.VectorEnv]] | None = None
        self._lowstate: G1LowState | None = None
        self._lowstate_lock = threading.Lock()
        self._sim_lock = threading.Lock()
        self._sim_generation = 0
        # Guards the shared lowcmd message: a controller tick, send_action(), reset() and the
        # shutdown path all publish through it, and a torn update still carries a valid CRC.
        self._lowcmd_lock = threading.Lock()
        # Decides who may drive the joints over a span of time: one controller tick, or a whole
        # reset sweep. Coarser than _lowcmd_lock, which only makes a single command atomic.
        # Reentrant, so a ControlledRobot can hold it across reset() and its controller's reset.
        self._control_lock = threading.RLock()
        self._command_generation = 0
        self._shutdown_event = threading.Event()
        self.subscribe_thread: threading.Thread | None = None
        # The command channel, opened by connect().
        self.lowcmd_publisher: Any = None
        self.lowstate_subscriber: Any = None
        self.msg: Any = None

        self.arm_ik = G1_29_ArmIK() if config.gravity_compensation else None

        self._ease_in_from: dict[str, float] | None = None
        self._ease_in_start: float | None = None
        # PD gains, resolved in connect() from set_gains() (a controller's) when called, else from the config.
        self._gains: tuple[np.ndarray, np.ndarray] | None = None
        self.kp: np.ndarray
        self.kd: np.ndarray

    def _subscribe_lowstate(self) -> None:  # polls robot state @ 250Hz
        while not self._shutdown_event.is_set():
            start_time = time.time()

            # MuJoCo must not see a half-reset pose. Never hold the simulation
            # lock while waiting for a DDS packet.
            generation = None
            if self.sim_env is None:
                msg = self.lowstate_subscriber.Read()
            elif self._sim_channel is not None:
                with self._sim_lock:
                    generation = self._sim_generation
                    msg = self._sim_channel.Read()
            else:
                with self._sim_lock:
                    generation = self._sim_generation
                    self.sim_env.step()
                msg = self.lowstate_subscriber.Read(timeout=0.1)
            if msg is not None:
                # Stamped on arrival: once the robot stops sending, the last state keeps aging and
                # a ControlledRobot's feedback timeout stops the controller.
                lowstate = G1LowState(received_at=time.monotonic())

                # Controllers consume the complete 29-slot transport state even when the
                # selected embodiment exposes only a subset as robot features.
                for index in range(NUM_MOTORS):
                    lowstate.motor_state[index].q = msg.motor_state[index].q
                    lowstate.motor_state[index].dq = msg.motor_state[index].dq
                    lowstate.motor_state[index].tau_est = msg.motor_state[index].tau_est
                    lowstate.motor_state[index].temperature = msg.motor_state[index].temperature

                # Capture IMU state
                lowstate.imu_state.quaternion = list(msg.imu_state.quaternion)
                lowstate.imu_state.gyroscope = list(msg.imu_state.gyroscope)
                lowstate.imu_state.accelerometer = list(msg.imu_state.accelerometer)
                lowstate.imu_state.rpy = list(msg.imu_state.rpy)
                lowstate.imu_state.temperature = msg.imu_state.temperature

                # Capture wireless remote data
                lowstate.wireless_remote = msg.wireless_remote

                # Capture mode_machine
                lowstate.mode_machine = msg.mode_machine

                with self._lowstate_lock:
                    # A reset can finish during a DDS read or while decoding a previous step.
                    if generation is None or generation == self._sim_generation:
                        self._lowstate = lowstate

            current_time = time.time()
            all_t_elapsed = current_time - start_time
            sleep_time = max(0, (self.control_dt - all_t_elapsed))  # maintain constant control dt
            time.sleep(sleep_time)

    def _wait_for_lowstate(
        self, timeout_s: float | None = None, stop_event: threading.Event | None = None
    ) -> G1LowState:
        """Wait for the first motor sample after connecting or resetting the simulator."""
        timeout_s = 10.0 if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout_s
        while True:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("G1 stopped while waiting for motor feedback")
            with self._lowstate_lock:
                if self._lowstate is not None:
                    return self._lowstate
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for G1 motor feedback ({timeout_s}s)")
            delay = min(self.control_dt, remaining)
            if stop_event is None:
                time.sleep(delay)
            else:
                stop_event.wait(delay)

    def publish_lowcmd(
        self,
        action: RobotAction,
        kp: np.ndarray | list[float] | None = None,
        kd: np.ndarray | list[float] | None = None,
        tau: np.ndarray | list[float] | None = None,
    ) -> None:  # writes robot command whenever requested
        # The last gate before the wire, for every writer: a nonfinite value is never serialized.
        kp = self.kp if kp is None else kp
        kd = self.kd if kd is None else kd
        joints = [motor for motor in self.joint_index if f"{motor.name}.q" in action]
        fields: dict[str, list[float]] = {
            "q": [float(action[f"{motor.name}.q"]) for motor in joints],
            "kp": [float(kp[motor.value]) for motor in joints],
            "kd": [float(kd[motor.value]) for motor in joints],
            "tau": [0.0 if tau is None else float(tau[motor.value]) for motor in joints],
        }
        for name, values in fields.items():
            if bad := [
                motor.name for motor, value in zip(joints, values, strict=True) if not np.isfinite(value)
            ]:
                raise ValueError(f"Refusing to publish a nonfinite {name} for {bad}")
            if any(abs(value) > _MAX_FLOAT32 for value in values):
                raise ValueError(f"G1 motor {name} must fit in float32")
            if name in ("kp", "kd") and any(value < 0 for value in values):
                raise ValueError(f"G1 motor {name} must be nonnegative")
        with self._lowcmd_lock:
            # Every packet resends all slots: a failed command must not ride along in the next one.
            previous_crc = self.msg.crc
            previous = [(cmd.mode, cmd.q, cmd.dq, cmd.kp, cmd.kd, cmd.tau) for cmd in self.msg.motor_cmd]
            try:
                for i, motor in enumerate(joints):
                    command = self.msg.motor_cmd[motor.value]
                    command.q, command.dq = fields["q"][i], 0
                    command.kp, command.kd, command.tau = fields["kp"][i], fields["kd"][i], fields["tau"][i]

                if len(self.joint_index) < NUM_MOTORS:
                    active = {joint.value for joint in self.joint_index}
                    for index, command in enumerate(self.msg.motor_cmd):
                        if index not in active:
                            command.mode = 0
                            command.q = command.dq = command.kp = command.kd = command.tau = 0.0

                if self._sim_channel is None:
                    self.msg.crc = self.crc.Crc(self.msg)
                # Only False is a failure: the socket bridge returns None on success.
                if self.lowcmd_publisher.Write(self.msg) is False:
                    raise ConnectionError("G1 command write failed")
            except BaseException:
                for cmd, saved in zip(self.msg.motor_cmd, previous, strict=True):
                    cmd.mode, cmd.q, cmd.dq, cmd.kp, cmd.kd, cmd.tau = saved
                self.msg.crc = previous_crc
                raise

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        features: dict[str, tuple] = {}
        for cam in self.cameras:
            cfg = self.config.cameras[cam]
            if getattr(cfg, "use_rgb", True):
                features[cam] = (cfg.height, cfg.width, 3)
            if getattr(cfg, "use_depth", False):
                features[f"{cam}_depth"] = (cfg.height, cfg.width, 1)
        return features

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    # Low-level control, for the controller a ControlledRobot runs (see lerobot.controllers).

    @property
    def control_lock(self) -> threading.RLock:
        return self._control_lock

    @cached_property
    def writable_joint_names(self) -> tuple[str, ...]:
        return tuple(self.action_features)  # Only the selected embodiment's physical joints.

    @property
    def passthrough_features(self) -> dict[str, type]:
        """Arm joint targets: callers keep driving the arms under a locomotion controller."""
        return {f"{motor.name}.q": float for motor in self.arm_index}

    def read_state(self) -> LowLevelState | None:
        """The latest lowstate decoded into arrays in DDS slot order, or None before the first one.

        The complete 29-slot transport state is decoded even when the selected embodiment exposes
        only a subset as robot features, since controllers are trained on all slots.
        """
        with self._lowstate_lock:
            lowstate = self._lowstate
        if lowstate is None:
            return None
        quaternion, gyroscope = lowstate.imu_state.quaternion, lowstate.imu_state.gyroscope
        if quaternion is None or gyroscope is None:
            # Controllers balance on the IMU: a state without it must fail the step, not feed it NaN.
            raise RuntimeError("The G1 low state carries no IMU sample")
        return LowLevelState(
            q=np.array([lowstate.motor_state[i].q for i in range(NUM_MOTORS)], np.float32),
            dq=np.array([lowstate.motor_state[i].dq for i in range(NUM_MOTORS)], np.float32),
            quat=np.array(quaternion, np.float32),
            ang_vel=np.array(gyroscope, np.float32),
            gravity=get_gravity_orientation(quaternion),
            received_at=lowstate.received_at,
        )

    def write_joint_targets(
        self,
        targets: dict[str, float],
        kp: np.ndarray | list[float] | None = None,
        kd: np.ndarray | list[float] | None = None,
    ) -> None:
        self.publish_lowcmd(targets, kp=kp, kd=kd)

    def set_gains(self, kp: np.ndarray | list[float], kd: np.ndarray | list[float]) -> None:
        """Hold the joints with these gains instead of the config's, from connect() on."""
        self._gains = (np.array(kp, dtype=np.float32), np.array(kd, dtype=np.float32))
        if self.is_connected:
            self.kp, self.kd = self._gains

    def calibrate(self) -> None:
        # TODO: implement g1_29 calibration
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:  # connect to DDS
        require_controlled(self)
        if self.config.is_simulation and not self.embodiment.supports_simulation:
            raise NotImplementedError(f"Simulation is not implemented for {self.embodiment.name}")
        if self._shutdown_event.is_set():
            if self.subscribe_thread is not None and self.subscribe_thread.is_alive():
                raise RuntimeError("Previous G1 state subscriber has not stopped")
            with self._lowstate_lock:
                self._lowstate = None
            self._shutdown_event.clear()

        if self.config.is_simulation:
            self._env_wrapper = envs.make_env(self.config.sim_env)
            if "unitree_g1" in self._env_wrapper:
                self.sim_env = self._env_wrapper["unitree_g1"][0].envs[0]
                port = self.config.sim_camera_port if self.config.sim_publish_images else None
                self._sim_channel = G1SimChannel(self.sim_env, port)
            else:
                self.sim_env = self._env_wrapper["hub_env"][0].envs[0]
                self._ChannelFactoryInitialize(0, "lo")
        else:
            self._ChannelFactoryInitialize(0, config=self.config)

        if self._sim_channel is not None:
            self.lowcmd_publisher = self.lowstate_subscriber = self._sim_channel
        else:
            self.lowcmd_publisher = self._ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
            self.lowcmd_publisher.Init()
            self.lowstate_subscriber = self._ChannelSubscriber(kTopicLowState, hg_LowState)
            self.lowstate_subscriber.Init()

        # Start subscribe thread to read robot state
        self.subscribe_thread = threading.Thread(target=self._subscribe_lowstate)
        self.subscribe_thread.start()

        # Connect cameras
        for cam in self._cameras.values():
            if not cam.is_connected:
                cam.connect()

        logger.info(f"Connected {len(self._cameras)} camera(s).")

        # Initialize lowcmd message
        if self._sim_channel is None:
            self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0

        lowstate = self._wait_for_lowstate()
        logger.info("[UnitreeG1] Connected to robot.")
        self.msg.mode_machine = lowstate.mode_machine

        # Prefer the gains set with set_gains() (a controller's: SONIC loads kp/kd from its ONNX);
        # otherwise fall back to the config defaults.
        if self._gains is not None:
            self.kp, self.kd = self._gains
        else:
            self.kp = np.array(self.config.kp, dtype=np.float32)
            self.kd = np.array(self.config.kd, dtype=np.float32)

        for joint in self.joint_index:
            self.msg.motor_cmd[joint].mode = 1
            self.msg.motor_cmd[joint].kp = self.kp[joint.value]
            self.msg.motor_cmd[joint].kd = self.kd[joint.value]
            self.msg.motor_cmd[joint].q = lowstate.motor_state[joint.value].q

        self._arm_ease_in()

    def stop(self) -> None:
        """Make every active joint passive, even if the feedback that failed the tick is unreadable."""
        # With zero gains, position and velocity do not contribute any torque.
        action = dict.fromkeys((f"{motor.name}.q" for motor in self.joint_index), 0.0)
        zeros: np.ndarray = np.zeros(NUM_MOTORS, dtype=np.float32)
        with self._control_lock:
            self._command_generation += 1
            self.publish_lowcmd(action, kp=zeros, kd=zeros, tau=zeros)

    def disconnect(self) -> None:
        # Whether to go passive is decided first, and from the command channel alone: nothing the
        # shutdown below changes (the event, the subscriber, a camera) may cancel the final stop.
        go_passive = (
            not self.config.is_simulation and self.lowcmd_publisher is not None and self.msg is not None
        )

        # A simulated camera can be waiting for its next image. Keep the physics
        # thread publishing until the readers have exited.
        if self._sim_channel is not None:
            for camera in self._cameras.values():
                if camera.is_connected:
                    try:
                        camera.disconnect()
                    except Exception:
                        logger.exception("Failed to close a G1 simulation camera")
        self._shutdown_event.set()

        # Put robot in passive mode
        if go_passive:
            try:
                self.stop()
            except Exception:
                logger.exception("Failed to send zero-torque command on disconnect")

        # Wait for subscribe thread to finish
        if self.subscribe_thread is not None:
            self.subscribe_thread.join(timeout=2.0)
            if self.subscribe_thread.is_alive():
                logger.warning("Subscribe thread did not stop cleanly")

        # The environment owns its viewer and publisher, including image-free runs.
        if self._sim_channel is not None:
            self._sim_channel.close()
            self._sim_channel = None
        elif self._env_wrapper is not None and "hub_env" in self._env_wrapper:
            for channel in (self.lowstate_subscriber, self.lowcmd_publisher):
                if channel is not None:
                    try:
                        channel.Close()
                    except Exception:
                        logger.exception("Failed to close a G1 simulation channel")
        if self.sim_env is not None:
            try:
                self.sim_env.close()
            except Exception:
                logger.exception("Failed to close G1 simulation")
            self.sim_env = None
            self._env_wrapper = None
        with self._lowstate_lock:
            self._lowstate = None

        for cam in self._cameras.values():
            if cam.is_connected:
                cam.disconnect()

    def get_observation(self) -> RobotObservation:
        with self._lowstate_lock:
            lowstate = self._lowstate
        if lowstate is None:
            return {}

        obs: RobotObservation = {}

        # Motors - q, dq, tau for all joints
        for motor in self.joint_index:
            name = motor.name
            idx = motor.value
            obs[f"{name}.q"] = lowstate.motor_state[idx].q
            obs[f"{name}.dq"] = lowstate.motor_state[idx].dq
            obs[f"{name}.tau"] = lowstate.motor_state[idx].tau_est

        # IMU - gyroscope
        if lowstate.imu_state.gyroscope:
            obs["imu.gyro.x"] = lowstate.imu_state.gyroscope[0]
            obs["imu.gyro.y"] = lowstate.imu_state.gyroscope[1]
            obs["imu.gyro.z"] = lowstate.imu_state.gyroscope[2]

        # IMU - accelerometer
        if lowstate.imu_state.accelerometer:
            obs["imu.accel.x"] = lowstate.imu_state.accelerometer[0]
            obs["imu.accel.y"] = lowstate.imu_state.accelerometer[1]
            obs["imu.accel.z"] = lowstate.imu_state.accelerometer[2]

        # IMU - quaternion
        if lowstate.imu_state.quaternion:
            obs["imu.quat.w"] = lowstate.imu_state.quaternion[0]
            obs["imu.quat.x"] = lowstate.imu_state.quaternion[1]
            obs["imu.quat.y"] = lowstate.imu_state.quaternion[2]
            obs["imu.quat.z"] = lowstate.imu_state.quaternion[3]

        # IMU - rpy
        if lowstate.imu_state.rpy:
            obs["imu.rpy.roll"] = lowstate.imu_state.rpy[0]
            obs["imu.rpy.pitch"] = lowstate.imu_state.rpy[1]
            obs["imu.rpy.yaw"] = lowstate.imu_state.rpy[2]

        # Keep the payload and receipt time from the same sample for teleoperator feedback.
        if lowstate.wireless_remote:
            obs["wireless_remote"] = lowstate.wireless_remote
            obs["wireless_remote_received_at"] = lowstate.received_at

        # Cameras - read images from ZMQ cameras
        for cam_name, cam in self._cameras.items():
            if getattr(cam, "use_rgb", True):
                obs[cam_name] = cam.read_latest()
            if isinstance(cam, DepthCamera) and cam.use_depth:
                obs[f"{cam_name}_depth"] = cam.read_latest_depth()

        return obs

    def send_action(self, action: RobotAction) -> RobotAction:
        with self._control_lock:
            write = self.prepare_direct_action(action)
            return write()

    def prepare_direct_action(self, action: RobotAction) -> Callable[[], RobotAction]:
        """Compute arm torque without holding the controller's motor write lock."""
        solver = self.arm_ik if self.config.gravity_compensation else None
        with self._control_lock:
            if self._shutdown_event.is_set() or self.msg is None:
                raise DeviceNotConnectedError("G1 command channel is closed")
            msg = self.msg
            generation = self._command_generation
            targets, origins, started = self._ease_in(action)
            if solver is not None:
                # The solver needs both arms, including joints omitted from this update.
                positions = [
                    targets.get(f"{joint.name}.q", msg.motor_cmd[joint.value].q) for joint in self.arm_index
                ]

        tau: np.ndarray | None = None
        if solver is not None:
            arm_tau = solver.solve_tau(np.asarray(positions, dtype=np.float32))
            tau = np.zeros(NUM_MOTORS, dtype=np.float32)
            for i, joint in enumerate(self.arm_index):
                tau[joint.value] = arm_tau[i]

        def write() -> RobotAction:
            with self._control_lock:
                if self._shutdown_event.is_set() or self.msg is not msg:
                    raise DeviceNotConnectedError("G1 session ended while preparing the action")
                if generation != self._command_generation:
                    raise RuntimeError("G1 stopped or reset while preparing the action")
                self.publish_lowcmd(targets, tau=tau)
                self._ease_in_from, self._ease_in_start = origins, started
                return targets

        return write

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def is_connected(self) -> bool:
        with self._lowstate_lock:
            return self._lowstate is not None

    @property
    def _motors_ft(self) -> dict[str, type]:
        """Joint positions for the active joints of the selected embodiment."""
        return {f"{motor.name}.q": float for motor in self.joint_index}

    @property
    def cameras(self) -> dict:
        return self._cameras

    def reset(
        self,
        control_dt: float | None = None,
        default_positions: np.ndarray | list[float] | None = None,
        *,
        feedback_timeout_s: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Move home until complete, cancelled by the controller, or motor feedback expires."""
        if control_dt is None:
            control_dt = self.config.control_dt
        # A ControlledRobot passes its controller's home pose: that is what its policy was trained
        # around (SONIC reads it from the ONNX metadata). The config default is for raw joint teleop.
        if default_positions is None:
            default_positions = np.array(self.config.default_positions, dtype=np.float32)

        # Hold control authority for the whole sweep. Otherwise a controller thread keeps
        # publishing its own targets throughout, and the robot is driven by two writers at once.
        with self._control_lock:
            self._command_generation += 1
            if self.config.is_simulation and self.sim_env is not None:
                with self._sim_lock:
                    with self._lowstate_lock:
                        self._sim_generation += 1
                        self._lowstate = None
                    if self._sim_channel is not None:
                        self._sim_channel.reset()
                    else:
                        self.sim_env.reset()
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("G1 stopped while resetting the simulator")
                    self.publish_lowcmd(
                        {
                            f"{motor.name}.q": float(default_positions[motor.value])
                            for motor in self.joint_index
                        }
                    )
                if self.subscribe_thread is not None:
                    self._wait_for_lowstate(feedback_timeout_s, stop_event)
            else:
                total_time = 3.0
                num_steps = int(total_time / control_dt)

                # Homing requires only motor positions. Camera reads can block a stop.
                with self._lowstate_lock:
                    state = self._lowstate
                if state is None:
                    raise RuntimeError("Cannot home without motor feedback")
                init_dof_pos = np.array([m.q for m in state.motor_state], dtype=np.float32)

                # Interpolate to default position
                for step in range(num_steps):
                    start_time = time.monotonic()

                    alpha = step / num_steps
                    action_dict = {}
                    for motor in self.joint_index:
                        target_pos = default_positions[motor.value]
                        interp_pos = init_dof_pos[motor.value] * (1 - alpha) + target_pos * alpha
                        action_dict[f"{motor.name}.q"] = float(interp_pos)

                    if feedback_timeout_s is not None:
                        with self._lowstate_lock:
                            state = self._lowstate
                        if (
                            state is None
                            or not 0 <= time.monotonic() - state.received_at < feedback_timeout_s
                        ):
                            raise TimeoutError("Lost fresh motor feedback while homing the G1")
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("Controller stopped during homing")
                    self.publish_lowcmd(action_dict)

                    # Maintain constant control rate
                    elapsed = time.monotonic() - start_time
                    sleep_time = max(0, control_dt - elapsed)
                    if stop_event is None:
                        time.sleep(sleep_time)
                    elif stop_event.wait(sleep_time):
                        raise RuntimeError("Controller stopped during homing")

            self._arm_ease_in()

        logger.info("Reached default position")

    def _arm_ease_in(self) -> None:
        if self.config.ease_in_s > 0:
            self._ease_in_from = {}
            self._ease_in_start = None

    def _ease_in(self, action: RobotAction) -> tuple[RobotAction, dict[str, float] | None, float | None]:
        """Blend joint targets from the last commanded pose.

        Also returns the ease-in origins and start time to keep once the command is written.
        """
        if self._ease_in_from is None:
            return action, None, None

        now = time.monotonic()
        # Start on the first action to exclude homing time.
        started = now if self._ease_in_start is None else self._ease_in_start
        alpha = (now - started) / self.config.ease_in_s
        if alpha >= 1.0:
            return action, None, None

        eased = dict(action)
        origins = self._ease_in_from.copy()
        for motor in self.joint_index:
            key = f"{motor.name}.q"
            if key in eased:
                start = origins.setdefault(key, float(self.msg.motor_cmd[motor.value].q))
                eased[key] = (1.0 - alpha) * start + alpha * float(eased[key])
        return eased, origins, started


if TYPE_CHECKING:
    # Checked by mypy: the runtime isinstance() test of a Protocol compares member names only, so
    # it accepts a driver whose signatures have drifted from what ControlledRobot calls.
    def _as_low_level_control(robot: UnitreeG1) -> LowLevelControl:
        return robot
