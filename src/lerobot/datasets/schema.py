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

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from lerobot.configs import is_depth_map
from lerobot.utils.constants import IMAGENET_STATS, LANGUAGE_COLUMNS

if TYPE_CHECKING:
    from lerobot.transforms import DatasetTransform


@dataclass(frozen=True)
class DatasetSchema:
    """What one sample looks like: its features and their statistics.

    ``LeRobotDatasetMetadata.schema`` describes the samples stored in the files.
    ``LeRobotDataset.schema`` and ``StreamingLeRobotDataset.schema`` describe the samples that the
    dataset returns, after its ``transforms``.
    """

    features: dict[str, dict[str, Any]]
    stats: dict[str, dict[str, Any]] | None = None

    @property
    def camera_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] in ("video", "image")]

    @property
    def depth_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if is_depth_map(ft)]

    @property
    def has_language_columns(self) -> bool:
        return any(column in self.features for column in LANGUAGE_COLUMNS)

    def transform(self, transforms: Iterable[DatasetTransform]) -> DatasetSchema:
        """Schema of the samples after ``transforms``. No data is read."""
        features, stats = self.features, self.stats
        for transform in transforms:
            features = transform.transform_features(features)
            stats = transform.transform_stats(stats) if stats is not None else None
        return DatasetSchema(features, stats)

    def with_imagenet_stats(self) -> DatasetSchema:
        """Schema with the ImageNet mean and std for the RGB cameras. Depth cameras keep their own."""
        if self.stats is None:
            return self
        imagenet = {name: torch.tensor(value, dtype=torch.float32) for name, value in IMAGENET_STATS.items()}
        rgb_keys = [key for key in self.camera_keys if key not in self.depth_keys]
        rgb_stats = {key: {**self.stats.get(key, {}), **imagenet} for key in rgb_keys}
        return replace(self, stats={**self.stats, **rgb_stats})
