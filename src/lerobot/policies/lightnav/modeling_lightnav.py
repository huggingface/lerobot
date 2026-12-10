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

"""Inference-only LightNav policy backed by a remote lightnav-serve session.

Network work runs off the control thread. select_action consumes the newest prediction,
so rollout can keep sampling a human arm even while navigation inference is pending.
"""

import base64
import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch
from torch import Tensor

from lerobot.optim import OptimizerParams
from lerobot.utils.import_utils import _websockets_available, require_package

from ..pretrained import PreTrainedPolicy
from .configuration_lightnav import LightNavConfig

if TYPE_CHECKING or _websockets_available:
    from websockets.sync.client import ClientConnection, connect

logger = logging.getLogger(__name__)

# lightnav-serve accepts frames up to 64 MiB; a native-resolution JPEG is far below that.
_MAX_MESSAGE_SIZE = 64 * 1024 * 1024


@dataclass(frozen=True)
class LightNavPrediction:
    """One predicted chunk of cumulative ``[forward_m, lateral_m, yaw_rad]`` poses."""

    waypoints: np.ndarray
    # time.monotonic() when the frame it was predicted from was observed.
    frame_time: float
    stop: bool
    latency_ms: float


def waypoint_velocity(
    waypoints: np.ndarray, elapsed_s: float, dt_s: float
) -> tuple[float, float, float] | None:
    """Return the body velocity (m/s, m/s, rad/s) that follows a chunk ``elapsed_s`` after its frame.

    Rows are poses relative to the robot at the frame (+lateral = left, +yaw = counter-clockwise), one
    row per ``dt_s``. The segment active at ``elapsed_s`` is expressed in the frame of its start pose.
    Returns None once the chunk is exhausted.
    """
    index = max(0, int(elapsed_s // dt_s))
    if index >= len(waypoints):
        return None
    x0, y0, yaw0 = map(float, waypoints[index - 1]) if index > 0 else (0.0, 0.0, 0.0)
    x1, y1, yaw1 = map(float, waypoints[index])
    dx, dy = x1 - x0, y1 - y0
    forward = math.cos(yaw0) * dx + math.sin(yaw0) * dy
    lateral = -math.sin(yaw0) * dx + math.cos(yaw0) * dy
    turn = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
    return forward / dt_s, lateral / dt_s, turn / dt_s


def limit_velocity(
    x_vel: float, y_vel: float, theta_vel: float, max_linear: float, max_angular: float
) -> tuple[float, float, float]:
    """Scale the whole command down to the speed caps, so the robot keeps the planned curvature."""
    scale = 1.0
    linear = math.hypot(x_vel, y_vel)
    if linear > max_linear:
        scale = max_linear / linear
    if abs(theta_vel) > max_angular:
        scale = min(scale, max_angular / abs(theta_vel))
    return x_vel * scale, y_vel * scale, theta_vel * scale


def _encode_jpeg(image: np.ndarray, quality: int) -> str:
    ok, jpeg = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise RuntimeError("Could not JPEG-encode the LightNav camera frame.")
    return base64.b64encode(jpeg.tobytes()).decode("ascii")


def _parse_waypoints(actions: Any) -> np.ndarray:
    rows = actions.get("actions") if isinstance(actions, dict) else None
    waypoints = np.asarray(rows, dtype=np.float64)
    if waypoints.ndim != 2 or waypoints.shape[0] == 0 or waypoints.shape[1] != 3:
        raise ValueError(f"LightNav returned malformed waypoints: {actions!r}")
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("LightNav returned non-finite waypoints.")
    return waypoints


class LightNavPolicy(PreTrainedPolicy):
    """Follow time-indexed waypoints, returning zero velocities on arrival, expiry or failure."""

    requires_pretrained_weights = False
    config_class = LightNavConfig
    name = "lightnav"

    def __init__(self, config: LightNavConfig, **kwargs: Any) -> None:
        super().__init__(config)
        require_package("websockets", extra="lightnav")
        config.validate_features()
        self.config = config
        self._instruction = ""
        self._ws: ClientConnection | None = None
        self._worker: threading.Thread | None = None
        self._closing = threading.Event()
        # Guards everything below, shared between the control loop and the worker thread.
        self._lock = threading.Condition()
        self._frame: tuple[float, np.ndarray] | None = None
        self._episode = 0
        self._reset_requested = False
        self._prediction: LightNavPrediction | None = None
        self._arrived = False
        self._started = False
        self._seq = 0

    @property
    def is_connected(self) -> bool:
        return self._worker is not None and self._worker.is_alive() and self._ws is not None

    @property
    def arrived(self) -> bool:
        """Whether the model reported that the goal is reached in the current episode."""
        with self._lock:
            return self._arrived

    @property
    def instruction(self) -> str:
        with self._lock:
            return self._instruction

    @property
    def last_prediction(self) -> LightNavPrediction | None:
        with self._lock:
            return self._prediction

    def _start(self) -> None:
        require_package("websockets", extra="lightnav")
        self._started = True
        self._closing.clear()
        self._worker = threading.Thread(target=self._run, name="lightnav-policy", daemon=True)
        self._worker.start()

    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Queue one BCHW RGB frame and return a (1, 3) physical velocity tensor."""
        task = batch.get("task")
        if (
            not isinstance(task, (list, tuple))
            or len(task) != 1
            or not isinstance(task[0], str)
            or not task[0].strip()
        ):
            raise ValueError("LightNav requires a single navigation task; set --task or /subtask.")
        image = batch[self.config.camera_key]
        if not isinstance(image, Tensor) or image.ndim != 4 or image.shape[:2] != (1, 3):
            raise ValueError("LightNav requires a single BCHW RGB image with shape (1, 3, H, W).")
        if (
            not image.is_floating_point()
            or not torch.isfinite(image).all()
            or image.min() < 0
            or image.max() > 1
        ):
            raise ValueError("LightNav expects finite RGB floats in [0, 1].")
        if task[0] != self.instruction:
            self.reset()
            with self._lock:
                self._instruction = task[0]
        if not self._started:
            self._start()
        frame = image[0].detach().to(device="cpu").permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
        with self._lock:
            self._frame = (time.monotonic(), frame)
            self._lock.notify()
            prediction = None if self._arrived else self._prediction
        velocity = None
        if prediction is not None and self.is_connected:
            velocity = waypoint_velocity(
                prediction.waypoints, time.monotonic() - prediction.frame_time, self.config.waypoint_dt_s
            )
        if velocity is None:
            return torch.zeros((1, 3), device=self.config.device)
        x, y, theta = velocity
        return torch.tensor(
            [
                limit_velocity(
                    x,
                    y if self.config.holonomic else 0.0,
                    math.degrees(theta),
                    self.config.max_linear_speed,
                    self.config.max_angular_speed,
                )
            ],
            dtype=torch.float32,
            device=self.config.device,
        )

    def reset(self) -> None:
        """Discard stale replies and clear the server's visual history between tasks/episodes."""
        with self._lock:
            self._episode += 1
            self._reset_requested = True
            self._frame = None
            self._prediction = None
            self._arrived = False
            self._lock.notify()

    def drop_queued_actions(self) -> None:
        self.reset()

    def close(self) -> None:
        """Close the session and join its worker when rollout shuts down."""
        self._closing.set()
        with self._lock:
            self._lock.notify()
        ws = self._ws
        if ws is not None:
            ws.close()
        worker = self._worker
        if worker is not None:
            worker.join(timeout=self.config.connect_timeout_s + self.config.response_timeout_s + 1)
            if worker.is_alive():
                raise TimeoutError("LightNav worker did not stop; refusing to reuse its session.")
        self._worker = None
        self._started = False
        self.reset()

    def get_optim_params(self) -> OptimizerParams:
        raise NotImplementedError("LightNav is inference-only.")

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("Train LightNav on the model server, not through this client.")

    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        raise NotImplementedError("LightNav replays timed waypoints internally; use --inference.type=sync.")

    def _save_pretrained(self, save_directory: Path) -> None:
        self.config._save_pretrained(save_directory)

    @classmethod
    def from_pretrained(
        cls, pretrained_name_or_path: str | Path, *, config: LightNavConfig | None = None, **kwargs: Any
    ) -> "LightNavPolicy":
        if config is None:
            config = LightNavConfig.from_pretrained(pretrained_name_or_path, **kwargs)
        return cls(config)

    def _has_work(self) -> bool:
        return (
            self._closing.is_set() or self._reset_requested or (self._frame is not None and not self._arrived)
        )

    def _run(self) -> None:
        try:
            self._ws = connect(
                self.config.server_url,
                open_timeout=self.config.connect_timeout_s,
                max_size=_MAX_MESSAGE_SIZE,
                close_timeout=1,
            ).__enter__()
            if self._closing.is_set():
                return
            self._checked("login", {"clientId": "lerobot-lightnav"})
            self._checked("reset", {})
            while not self._closing.is_set():
                with self._lock:
                    if not self._lock.wait_for(self._has_work, timeout=0.1) or self._closing.is_set():
                        continue
                    if self._reset_requested:
                        self._reset_requested = False
                        frame = None
                    else:
                        frame, self._frame = self._frame, None
                    episode, instruction = self._episode, self._instruction
                if frame is None:
                    self._checked("reset", {})
                else:
                    self._predict(frame, episode, instruction)
        except Exception as exc:
            if not self._closing.is_set():
                logger.error("LightNav client stopped (%s): %s", type(exc).__name__, exc)
        finally:
            # Clear motion before a potentially slow WebSocket close handshake.
            with self._lock:
                self._prediction = None
            ws, self._ws = self._ws, None
            if ws is not None:
                ws.close()

    def _predict(self, frame: tuple[float, np.ndarray], episode: int, instruction: str) -> None:
        frame_time, image = frame
        self._seq += 1
        data = self._exchange(
            "next",
            {
                "seq": self._seq,
                "image": _encode_jpeg(image, self.config.jpeg_quality),
                "instruction": instruction,
            },
        )
        if data.get("seq") != self._seq:
            raise RuntimeError(f"LightNav answered request {data.get('seq')} instead of {self._seq}.")
        if data.get("rc") != 0:
            # The server keeps the session open; the current chunk keeps running until it is exhausted.
            logger.warning("LightNav could not predict (rc=%s): %s", data.get("rc"), data.get("msg"))
            return
        if "actions" not in data:
            return
        prediction = LightNavPrediction(
            waypoints=_parse_waypoints(data["actions"]),
            frame_time=frame_time,
            stop=bool(data.get("stop", False)),
            latency_ms=float(data.get("latency_ms", math.nan)),
        )
        with self._lock:
            if episode != self._episode:
                return
            self._prediction = prediction
            if prediction.stop and not self._arrived:
                self._arrived = True
                logger.info("LightNav reached the goal, the base stays stopped until reset().")

    def _checked(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = self._exchange(action, payload)
        if data.get("rc") != 0:
            raise RuntimeError(f"LightNav {action} failed (rc={data.get('rc')}): {data.get('msg')}")
        return data

    def _exchange(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one request and return the ``data`` of its reply; one request is in flight at a time."""
        if self._ws is None:
            raise RuntimeError("LightNav is not connected.")
        self._ws.send(json.dumps({"action": action, "data": payload}))
        reply = json.loads(self._ws.recv(timeout=self.config.response_timeout_s))
        data = reply.get("data") if isinstance(reply, dict) else None
        if not isinstance(data, dict) or reply.get("action") != action:
            raise RuntimeError(f"Unexpected LightNav reply to {action}: {reply!r}")
        return data
