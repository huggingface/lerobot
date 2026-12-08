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

"""Serve a robot to an agent, which drives it with `lerobot.robot_server.RobotClient`.

The server is the only process that holds the robot. It rejects targets outside its limits, holds position
between calls, stops when its client leaves, and records each episode the agent starts.

Every action needs a limit in the config file, in the robot's action units. Start from a profile in
`examples/robot_server/`, such as `so101_follower.yaml`, and measure your arm's ranges with
`lerobot-find-joint-limits`:

cp examples/robot_server/so101_follower.yaml so101_server.yaml
lerobot-robot-server --config_path=so101_server.yaml
lerobot-robot-server --config_path=so101_server.yaml --dataset.repo_id=${HF_USER}/agent_attempts  # record episodes

On one machine and user account, the server guards against mistakes, not against an agent that opens the serial
port itself. For that, run the agent as another user, in a container, or on another machine.
"""

import logging
import signal
from collections.abc import Callable
from dataclasses import asdict
from pprint import pformat
from typing import cast

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.robot_server.server import RobotServer, RobotServerConfig
from lerobot.robots import (  # noqa: F401
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    bi_yam_follower,
    koch_follower,
    omx_follower,
    openarm_follower,
    rebot_b601_follower,
    sim_robot,
    so_follower,
    yam_follower,
)
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging


@parser.wrap()
def serve(cfg: RobotServerConfig) -> None:
    """Serve the configured robot until stopped."""
    init_logging()
    logging.info(pformat(asdict(cfg)))
    server = RobotServer(cfg)
    shutdown_requested = False

    def request_shutdown(_signum: int, _frame: object) -> None:
        nonlocal shutdown_requested
        shutdown_requested = True

    previous_handlers = {sig: signal.signal(sig, request_shutdown) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        server.serve(should_stop=lambda: shutdown_requested)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def main() -> None:
    """Parse the robot server CLI and serve."""
    register_third_party_plugins()
    cast(Callable[[], None], serve)()


if __name__ == "__main__":
    main()
