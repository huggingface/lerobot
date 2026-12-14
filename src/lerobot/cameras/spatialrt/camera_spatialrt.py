#!/usr/bin/env python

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

"""SpatialRTCamera — Pure-CUDA and Apple Metal virtual RGB-D camera driver."""

import importlib
import pathlib
import tempfile
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch

from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from ..camera import Camera
from ..configs import ColorMode
from .configuration_spatialrt import SpatialRTCameraConfig


def _load_spatialrt() -> Any:
    try:
        return importlib.import_module("spatialrt")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "SpatialRTCamera requires the optional 'spatialrt' package. "
            "Install it via: pip install git+https://github.com/xkqin/SpatialRT.git"
        ) from exc


class SpatialRTCamera(Camera):
    """LeRobot camera driver backed by SpatialRT ``SplitSpace`` pure-CUDA / Metal kernels."""

    def __init__(self, config: SpatialRTCameraConfig, spatialrt_module: Any | None = None):
        super().__init__(config)
        self.config = config
        self.color_mode = config.color_mode
        self.use_depth = config.use_depth
        self._spatialrt_override = spatialrt_module
        self._sensor: Any | None = None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._connected = False
        self._pos = np.asarray([config.cam_pos], dtype=np.float32)
        self._quat = np.asarray([config.cam_quat_wxyz], dtype=np.float32)
        self._latest_rgb: NDArray[Any] | None = None
        self._latest_depth: NDArray[Any] | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        return [{"name": "SpatialRT Virtual RGB-D Camera", "type": "spatialrt"}]

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        srt = self._spatialrt_override if self._spatialrt_override is not None else _load_spatialrt()
        capsule_path = self.config.capsule_path
        if not capsule_path:
            self._tmp_dir = tempfile.TemporaryDirectory()
            auto_cap = pathlib.Path(self._tmp_dir.name) / "lerobot_spatialrt_capsule.npz"
            srt.build_demo_arena_capsule(auto_cap, device=self.config.device, face_res=self.config.face_res)
            capsule_path = str(auto_cap)

        cam_cfg = srt.SplitSpaceCameraCfg(
            capsule_path=capsule_path,
            width=int(self.width or 224),
            height=int(self.height or 224),
            offset_pos=(0.0, 0.0, 0.0),
            offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        )
        self._sensor = srt.SplitSpaceSensor(cfg=cam_cfg, num_envs=1, device=self.config.device)
        self._connected = True
        if warmup:
            self.read()

    def set_pose(
        self, pos_xyz: tuple[float, float, float], quat_wxyz: tuple[float, float, float, float]
    ) -> None:
        """Updates the virtual camera 6-DoF pose in world coordinates."""
        self._pos = np.asarray([pos_xyz], dtype=np.float32)
        self._quat = np.asarray([quat_wxyz], dtype=np.float32)

    @check_if_not_connected
    def read(self) -> NDArray[Any]:
        assert self._sensor is not None
        pos_t = torch.as_tensor(self._pos, dtype=torch.float32, device=self.config.device)
        quat_t = torch.as_tensor(self._quat, dtype=torch.float32, device=self.config.device)
        rgbd = self._sensor.render_from_isaac_states(base_pos_w=pos_t, base_quat_wxyz=quat_t)
        if isinstance(rgbd, torch.Tensor):
            arr = rgbd[0].detach().cpu().float().numpy()
        else:
            arr = np.asarray(rgbd[0], dtype=np.float32)

        rgb = np.clip(arr[..., :3] * (255.0 if arr[..., :3].max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
        if self.color_mode == ColorMode.BGR:
            rgb = rgb[..., ::-1].copy()
        self._latest_rgb = rgb
        self._latest_depth = arr[..., 3].astype(np.float32)
        return rgb

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        del timeout_ms
        return self.read()

    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        del max_age_ms
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self._latest_rgb is None:
            return self.read()
        return self._latest_rgb

    def read_latest_depth(self, max_age_ms: int = 500) -> NDArray[Any]:
        del max_age_ms
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self._latest_depth is None:
            self.read()
        assert self._latest_depth is not None
        return self._latest_depth

    @check_if_not_connected
    def disconnect(self) -> None:
        self._sensor = None
        self._connected = False
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
