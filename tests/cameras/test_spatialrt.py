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

import pathlib
import types
from unittest import mock

import numpy as np
import pytest
import torch

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.spatialrt import SpatialRTCamera, SpatialRTCameraConfig
from lerobot.utils.errors import DeviceNotConnectedError


def _make_stub_spatialrt() -> types.SimpleNamespace:
    mod = types.SimpleNamespace()

    def _build(path: pathlib.Path, device: str = "cpu", face_res: int = 160) -> None:
        del device, face_res
        path.write_bytes(b"stub")

    class _Cfg:
        def __init__(
            self,
            capsule_path: str,
            width: int,
            height: int,
            offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
            offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        ) -> None:
            self.capsule_path = capsule_path
            self.width = width
            self.height = height
            self.offset_pos = offset_pos
            self.offset_quat_wxyz = offset_quat_wxyz

    class _Sensor:
        def __init__(self, cfg: _Cfg, num_envs: int, device: str) -> None:
            del num_envs, device
            self.cfg = cfg

        def render_from_isaac_states(
            self, base_pos_w: torch.Tensor, base_quat_wxyz: torch.Tensor
        ) -> torch.Tensor:
            del base_quat_wxyz
            out = torch.zeros((1, self.cfg.height, self.cfg.width, 4), dtype=torch.float32, device=base_pos_w.device)
            out[..., 0] = 0.8
            out[..., 1] = 0.4
            out[..., 2] = 0.2
            out[..., 3] = 1.5
            return out

    mod.build_demo_arena_capsule = _build
    mod.SplitSpaceCameraCfg = _Cfg
    mod.SplitSpaceSensor = _Sensor
    return mod


def test_spatialrt_config_registration():
    cfg = SpatialRTCameraConfig(width=128, height=96, device="cpu")
    assert cfg.type == "spatialrt"
    assert cfg.color_mode == ColorMode.RGB


def test_spatialrt_camera_missing_package():
    cam = SpatialRTCamera(SpatialRTCameraConfig(device="cpu"))
    with mock.patch("importlib.import_module", side_effect=ModuleNotFoundError):
        with pytest.raises(ModuleNotFoundError, match="spatialrt"):
            cam.connect()


def test_spatialrt_camera_lifecycle_and_depth():
    stub = _make_stub_spatialrt()
    cfg = SpatialRTCameraConfig(width=64, height=48, device="cpu")
    cam = SpatialRTCamera(cfg, spatialrt_module=stub)

    with pytest.raises(DeviceNotConnectedError):
        cam.read_latest()

    cam.connect(warmup=True)
    assert cam.is_connected
    rgb = cam.read()
    depth = cam.read_latest_depth()
    assert rgb.shape == (48, 64, 3)
    assert rgb.dtype == np.uint8
    assert np.allclose(rgb[0, 0], [204, 102, 51], atol=1)
    assert depth.shape == (48, 64)
    assert np.allclose(depth, 1.5)

    cam.disconnect()
    assert not cam.is_connected
