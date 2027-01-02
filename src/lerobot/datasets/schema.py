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
from __future__ import annotations

from typing import TYPE_CHECKING

from lerobot.configs import is_depth_map
from lerobot.utils.constants import LANGUAGE_COLUMNS, PAD_TIME, TASK

if TYPE_CHECKING:
    from lerobot.transforms import DatasetTransformPipeline

    from .dataset_metadata import LeRobotDatasetMetadata


class LeRobotDatasetSchema:
    """What ``dataset[i]`` returns: the features of a sample, their statistics and its indicators.

    ``features`` and ``indicators`` have the same format, and together they have exactly the keys of a sample.
    The features are the data, and the indicators say something about it, such as ``pad.time.{key}``, which
    marks the time steps of ``key`` that are padding. The shape of a feature leaves out its time window.

    ``LeRobotDatasetMetadata`` describes the stored files. The schema is computed from it once, at
    construction, and is never saved.
    """

    def __init__(
        self,
        meta: LeRobotDatasetMetadata,
        transforms: DatasetTransformPipeline,
        delta_timestamps: dict[str, list[float]] | None,
    ):
        # The readers add the task of the frame and one marker for each time window to the stored features.
        features = {**meta.features, TASK: {"dtype": "string", "shape": (1,), "names": None}}
        indicators = {
            f"{PAD_TIME}.{key}": {"dtype": "bool", "shape": (len(window),), "names": None}
            for key, window in (delta_timestamps or {}).items()
        }
        self.features, self.stats, self.indicators = transforms.transform_schema(
            features, meta.stats or {}, indicators
        )

    @property
    def camera_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] in ("video", "image")]

    @property
    def depth_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if is_depth_map(ft)]

    @property
    def has_language_columns(self) -> bool:
        return any(column in self.features for column in LANGUAGE_COLUMNS)
