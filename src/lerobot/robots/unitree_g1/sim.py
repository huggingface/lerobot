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

"""Translate the G1's low-level messages at the EnvHub simulation boundary."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.utils.import_utils import _zmq_available, require_package

from .g1_utils import NUM_MOTORS

if TYPE_CHECKING or _zmq_available:
    import zmq

    from lerobot.cameras.zmq.image_server import encode_image

    from .unitree_sdk2_socket import LowStateMsg


class G1SimChannel:
    """Drive one EnvHub G1 from its state thread, keeping the latest complete motor packet."""

    def __init__(self, env: Any, camera_port: int | None):
        require_package("pyzmq", extra="unitree_g1", import_name="zmq")
        self.env = env
        self._lock = threading.Lock()
        self._images: zmq.Socket | None = None
        self._last_frame: np.ndarray | None = None
        self.reset()
        if camera_port is not None:
            self._images = zmq.Context.instance().socket(zmq.PUB)
            try:
                self._images.bind(f"tcp://127.0.0.1:{camera_port}")
            except BaseException:
                self.close()
                raise

    def reset(self) -> None:
        """Reset between physics steps and discard any command from the previous episode."""
        with self._lock:
            self._action: np.ndarray = np.zeros(NUM_MOTORS * 5, dtype=np.float32)
            self.env.reset()

    def Write(self, msg: Any) -> None:  # noqa: N802
        """Copy the SDK packet because the driver reuses it on the next write."""
        self._action = np.asarray(
            [(m.q, m.dq, m.kp, m.kd, m.tau) for m in msg.motor_cmd[:NUM_MOTORS]], dtype=np.float32
        ).ravel()

    def Read(self) -> LowStateMsg:  # noqa: N802
        """Advance one physics tick, then decode body motors and IMU in DDS order."""
        with self._lock:
            observation, _, _, _, _ = self.env.step(self._action)
        pixels = observation.get("pixels")
        if self._images is not None and pixels:
            frame = next(iter(pixels.values()))
            if frame is not self._last_frame:
                self._last_frame = frame
                self._images.send_json(
                    {
                        "images": {name: encode_image(image) for name, image in pixels.items()},
                        "timestamps": dict.fromkeys(pixels, time.time()),
                    }
                )
        state = observation["agent_pos"]
        motors = state[: 3 * NUM_MOTORS].reshape(NUM_MOTORS, 3)
        imu = state[3 * NUM_MOTORS :]
        return LowStateMsg(
            {
                "motor_state": [{"q": q, "dq": dq, "tau_est": tau} for q, dq, tau in motors],
                "imu_state": {"quaternion": imu[:4], "gyroscope": imu[4:7], "accelerometer": imu[7:10]},
            }
        )

    def close(self) -> None:
        if self._images is not None:
            self._images.close(linger=0)
