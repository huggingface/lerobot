# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""
Simple script to control a robot from teleoperation.

Requires: pip install 'lerobot[hardware]'

Example:

```shell
lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" \
    --robot.id=black \
    --teleop.type=so101_leader \
    --teleop.port=/dev/tty.usbmodem58760431551 \
    --teleop.id=blue \
    --display_data=true
```

To stream the data to Foxglove instead of Rerun, add ``--display_mode=foxglove``
(then connect the Foxglove app to ``ws://127.0.0.1:8765``; override the port with ``--display_port=<port>``):

```shell
lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" \
    --robot.id=black \
    --teleop.type=so101_leader \
    --teleop.port=/dev/tty.usbmodem58760431551 \
    --teleop.id=blue \
    --display_data=true \
    --display_mode=foxglove
```

Example teleoperation with bimanual so100:

```shell
lerobot-teleoperate \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/tty.usbmodem5A460822851 \
  --robot.right_arm_config.port=/dev/tty.usbmodem5A460814411 \
  --robot.id=bimanual_follower \
  --robot.left_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
  }' --robot.right_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
  }' \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/tty.usbmodem5A460852721 \
  --teleop.right_arm_config.port=/dev/tty.usbmodem5A460819811 \
  --teleop.id=bimanual_leader \
  --display_data=true
```

Example driving a mobile robot's base from the keyboard, with no leader arm (the arm holds its position):

```shell
lerobot-teleoperate \
  --robot.type=lekiwi_client \
  --robot.remote_ip=172.18.134.136 \
  --base_teleop.type=keyboard
```

"""

import logging
import time
from dataclasses import asdict, dataclass, field
from pprint import pformat

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.common.teleop_setup import make_mobile_teleop
from lerobot.configs import parser
from lerobot.processor import (
    RobotAction,
    RobotObservation,
    RobotProcessorPipeline,
    make_default_processors,
)
from lerobot.processor.keyboard_base_processor import KeyboardToBaseActionProcessorStep
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    asimov,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    bi_yam_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    microduck,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    sim_robot,
    so_follower,
    sourccey,
    unitree_g1 as unitree_g1_robot,
    yam_follower,
)
from lerobot.robots.utils import check_control_rate, episode_ended, start_episode
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_openarm_mini,
    bi_rebot_102_leader,
    bi_so_leader,
    gamepad,
    homunculus,
    keyboard,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    openarm_mini,
    reachy2_teleoperator,
    rebot_102_leader,
    so_leader,
    unitree_g1,
)
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging, move_cursor_up
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)


@dataclass
class TeleoperateConfig:
    robot: RobotConfig
    # Teleoperator to control the robot. Optional when `base_teleop` drives a mobile robot alone.
    teleop: TeleoperatorConfig | None = None
    # Teleoperator driving a mobile robot's base, e.g. `--base_teleop.type=keyboard`, alongside `teleop`
    # for the arms. Without `teleop`, the arms hold the position they had when teleoperation started.
    base_teleop: TeleoperatorConfig | None = None
    # Keyboard-to-base mapping, applied in the action pipeline when base_teleop is a raw keyboard.
    base_mapping: KeyboardToBaseActionProcessorStep = field(default_factory=KeyboardToBaseActionProcessorStep)
    # With base-only control, hold other joints at their first measured positions.
    hold_uncommanded: bool = True
    # Limit the maximum frames per second.
    fps: int = 60
    teleop_time_s: float | None = None
    # Display all cameras on screen
    display_data: bool = False
    # Visualization backend used when display_data is True: "rerun" or "foxglove".
    display_mode: str = "rerun"
    # For "rerun": IP of a remote server to send to. For "foxglove": interface to bind the WebSocket
    # server to (127.0.0.1 for local only, 0.0.0.0 for all interfaces).
    display_ip: str | None = None
    # For "rerun": port of the remote server. For "foxglove": port to bind the WebSocket server to.
    display_port: int | None = None
    # Whether to display compressed (JPEG) images instead of raw frames
    display_compressed_images: bool = False

    def __post_init__(self):
        if self.teleop is None and self.base_teleop is None:
            raise ValueError(
                "Use --teleop.type=... to specify a teleoperator, or --base_teleop.type=... for a mobile base."
            )


def teleop_loop(
    teleop: Teleoperator,
    robot: Robot,
    fps: int,
    teleop_action_processor: RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    robot_action_processor: RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    robot_observation_processor: RobotProcessorPipeline[RobotObservation, RobotObservation],
    display_data: bool = False,
    display_mode: str = "rerun",
    duration: float | None = None,
    display_compressed_images: bool = False,
):
    """
    This function continuously reads actions from a teleoperation device, processes them through optional
    pipelines, sends them to a robot, and optionally displays the robot's state. The loop runs at a
    specified frequency until a set duration is reached or it is manually interrupted.

    Args:
        teleop: The teleoperator device instance providing control actions.
        robot: The robot instance being controlled.
        fps: The target frequency for the control loop in frames per second.
        display_data: If True, fetches robot observations and displays them in the console and the
            visualization backend.
        display_mode: Visualization backend to use when display_data is True ("rerun" or "foxglove").
        display_compressed_images: If True, compresses images before sending them to the backend for display.
        duration: The maximum duration of the teleoperation loop in seconds. If None, the loop runs indefinitely.
        teleop_action_processor: An optional pipeline to process raw actions from the teleoperator.
        robot_action_processor: An optional pipeline to process actions before they are sent to the robot.
        robot_observation_processor: An optional pipeline to process raw observations from the robot.
    """

    display_len = max(len(key) for key in robot.action_features)
    # Teleoperation writes no dataset, so a missed deadline costs control smoothness
    # only.  The live readout below is the instantaneous rate; the timer adds the
    # warning when the loop cannot keep up and the summary of where the time went.
    timer = CycleTimer(fps, records_data=False)
    start = time.perf_counter()
    try:
        while True:
            timer.tick()
            loop_start = time.perf_counter()  # for the live readout below

            with timer.section("observe"):
                # Get robot observation, handed to the teleoperator, the processors and the display
                obs = robot.get_observation()

            with timer.section("teleop"):
                # Get teleop action
                raw_action = teleop.get_action(observation=obs)

                # Process teleop action through pipeline
                teleop_action = teleop_action_processor((raw_action, obs))

                # Process action for robot through pipeline
                robot_action_to_send = robot_action_processor((teleop_action, obs))

            with timer.section("send"):
                # Send processed action to robot (robot_action_processor.to_output should return RobotAction)
                _ = robot.send_action(robot_action_to_send)

            # A sim robot stops when its episode ends: start a new one, without counting the reset as loop time.
            if episode_ended(robot):
                start_episode(robot)
                timer.restart()

            if display_data:
                with timer.section("telemetry"):
                    # Process robot observation through pipeline
                    obs_transition = robot_observation_processor(obs)

                    log_visualization_data(
                        display_mode,
                        observation=obs_transition,
                        action=teleop_action,
                        compress_images=display_compressed_images,
                    )

                    print("\n" + "-" * (display_len + 10))
                    print(f"{'NAME':<{display_len}} | {'NORM':>7}")
                    # Display the final robot action that was sent
                    for motor, value in robot_action_to_send.items():
                        print(f"{motor:<{display_len}} | {value:>7.2f}")
                    move_cursor_up(len(robot_action_to_send) + 3)

            timer.wait()
            loop_s = time.perf_counter() - loop_start
            print(f"Teleop loop time: {loop_s * 1e3:.2f}ms ({1 / loop_s:.0f} Hz)")
            move_cursor_up(1)

            if duration is not None and time.perf_counter() - start >= duration:
                return
    finally:
        # In `finally` so ^C — how a teleop session normally ends — still reports.
        timer.log_run_summary()


@parser.wrap()
def teleoperate(cfg: TeleoperateConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        init_visualization(
            cfg.display_mode, session_name="teleoperation", ip=cfg.display_ip, port=cfg.display_port
        )
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    robot = make_robot_from_config(cfg.robot)
    check_control_rate(robot, cfg.fps, "--fps")
    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
    teleop: Teleoperator
    if cfg.base_teleop is not None:
        arm = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
        teleop, teleop_action_processor = make_mobile_teleop(
            robot,
            base=make_teleoperator_from_config(cfg.base_teleop),
            arm=arm,
            keyboard_mapping=cfg.base_mapping,
            hold_uncommanded=cfg.hold_uncommanded,
            action_processor=teleop_action_processor,
        )
    else:
        assert cfg.teleop is not None
        teleop = make_teleoperator_from_config(cfg.teleop)

    try:
        teleop.connect()
        robot.connect()
        teleop_loop(
            teleop=teleop,
            robot=robot,
            fps=cfg.fps,
            display_data=cfg.display_data,
            display_mode=cfg.display_mode,
            duration=cfg.teleop_time_s,
            teleop_action_processor=teleop_action_processor,
            robot_action_processor=robot_action_processor,
            robot_observation_processor=robot_observation_processor,
            display_compressed_images=display_compressed_images,
        )
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if robot.is_connected:
                robot.disconnect()
        finally:
            try:
                if teleop.is_connected:
                    teleop.disconnect()
            finally:
                if cfg.display_data:
                    shutdown_visualization(cfg.display_mode)


def main():
    register_third_party_plugins()
    teleoperate()


if __name__ == "__main__":
    main()
