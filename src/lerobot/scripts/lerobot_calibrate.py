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
Helper to recalibrate your device (robot or teleoperator).

Requires: pip install 'lerobot[hardware]'

Example:

```shell
lerobot-calibrate \
    --teleop.type=so100_leader \
    --teleop.port=/dev/tty.usbmodem58760431551 \
    --teleop.id=blue
```

SO-101 arms can also calibrate themselves, driving each joint into its end stops (the arm moves on
its own; see docs/source/so101.mdx):

```shell
lerobot-calibrate \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.id=my_awesome_follower_arm \
    --auto=true
```
"""

import logging
from dataclasses import asdict, dataclass, field
from pprint import pformat

import draccus

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.motors.feetech.auto_calibration import AutoCalibrationConfig
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_metal_follower,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    bi_yam_follower,
    hope_jr,
    koch_follower,
    lekiwi,
    make_robot_from_config,
    metal_follower,
    omx_follower,
    openarm_follower,
    rebot_b601_follower,
    so_follower,
    yam_follower,
)
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_metal_leader,
    bi_openarm_leader,
    bi_openarm_mini,
    bi_rebot_102_leader,
    bi_so_leader,
    homunculus,
    koch_leader,
    make_teleoperator_from_config,
    metal_leader,
    omx_leader,
    openarm_leader,
    openarm_mini,
    rebot_102_leader,
    so_leader,
    unitree_g1,
)
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging


@dataclass
class CalibrateConfig:
    teleop: TeleoperatorConfig | None = None
    robot: RobotConfig | None = None
    # Calibrate without moving the arm by hand: it drives each joint into its end stops (SO-101).
    auto: bool = False
    # Options of the automatic calibration, e.g. --auto_calibration.velocity=200.
    auto_calibration: AutoCalibrationConfig = field(default_factory=AutoCalibrationConfig)

    def __post_init__(self) -> None:
        if bool(self.teleop) == bool(self.robot):
            raise ValueError("Choose either a teleop or a robot.")

    @property
    def device(self) -> RobotConfig | TeleoperatorConfig:
        """The one device config given on the CLI (`__post_init__` enforces exactly one)."""
        if self.robot is not None:
            return self.robot
        if self.teleop is not None:
            return self.teleop
        raise ValueError("Choose either a teleop or a robot.")


@draccus.wrap()
def calibrate(cfg: CalibrateConfig) -> None:
    init_logging()
    logging.info(pformat(asdict(cfg)))

    device: Robot | Teleoperator
    if isinstance(cfg.device, RobotConfig):
        device = make_robot_from_config(cfg.device)
    elif isinstance(cfg.device, TeleoperatorConfig):
        device = make_teleoperator_from_config(cfg.device)

    auto_calibrate = getattr(device, "auto_calibrate", None)
    if cfg.auto and auto_calibrate is None:
        raise ValueError(f"{device} has no automatic calibration; run it without --auto.")

    device.connect(calibrate=False)

    try:
        if cfg.auto and auto_calibrate is not None:
            auto_calibrate(cfg.auto_calibration)
        else:
            device.calibrate()
    finally:
        device.disconnect()


def main():
    register_third_party_plugins()
    calibrate()


if __name__ == "__main__":
    main()
