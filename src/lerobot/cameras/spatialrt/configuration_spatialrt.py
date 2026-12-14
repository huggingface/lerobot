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

from dataclasses import dataclass

from ..configs import CameraConfig, ColorMode

__all__ = ["SpatialRTCameraConfig", "ColorMode"]


@CameraConfig.register_subclass("spatialrt")
@dataclass
class SpatialRTCameraConfig(CameraConfig):
    """Configuration for the pure-CUDA / Metal SpatialRT virtual RGB-D camera."""

    capsule_path: str = ""
    device: str = "cuda:0"
    color_mode: ColorMode = ColorMode.RGB
    use_depth: bool = True
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 0.65)
    cam_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    face_res: int = 160

    def __post_init__(self) -> None:
        self.color_mode = ColorMode(self.color_mode)
        if self.width is None:
            self.width = 224
        if self.height is None:
            self.height = 224
        if self.fps is None:
            self.fps = 30
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"`width` and `height` must be positive, got ({self.width}, {self.height}).")
        if self.face_res <= 0:
            raise ValueError(f"`face_res` must be positive, got {self.face_res}.")
