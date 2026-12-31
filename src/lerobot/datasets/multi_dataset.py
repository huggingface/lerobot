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
"""Several datasets that are read as one."""

import logging
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from itertools import accumulate
from typing import Any

import torch
import torch.utils.data

from lerobot.configs import is_depth_map
from lerobot.utils.constants import LANGUAGE_COLUMNS

from .dataset_metadata import LeRobotDatasetMetadata
from .lerobot_dataset import LeRobotDataset
from .schema import LeRobotDatasetSchema

logger = logging.getLogger(__name__)


class MultiLeRobotDatasetMetadata:
    """Metadata of multiple datasets. ``metas[i]`` describes the stored files of dataset ``i``."""

    def __init__(self, metas: Sequence[LeRobotDatasetMetadata]):
        self.metas = list(metas)

    @property
    def total_frames(self) -> int:
        return sum(meta.total_frames for meta in self.metas)

    @property
    def total_episodes(self) -> int:
        return sum(meta.total_episodes for meta in self.metas)

    @property
    def fps(self) -> dict[int, int]:
        """The fps of every dataset, by ``dataset_index``."""
        return {dataset_index: meta.fps for dataset_index, meta in enumerate(self.metas)}


class MultiLeRobotDatasetSchema:
    """What ``dataset[i]`` of a ``MultiLeRobotDataset`` returns.

    All samples share the same ``features``. Statistics describe one dataset and are never merged: those of a
    sample are ``schemas[dataset_index].stats``.
    """

    def __init__(self, schemas: Sequence[LeRobotDatasetSchema]):
        self.schemas = list(schemas)
        features = [schema.features for schema in self.schemas]
        for i, other in enumerate(features[1:], start=1):
            if different := features[0].keys() ^ other.keys():
                raise ValueError(f"Only one of the datasets 0 and {i} has the features {sorted(different)}.")
            for key in features[0]:
                # Compare the values that the datasets return, which can be the same for different declarations.
                formats = []
                for feature in (features[0][key], other[key]):
                    dtype, shape = feature["dtype"], tuple(feature["shape"])
                    if dtype in ("image", "video") and feature["names"][2] in ("channel", "channels"):
                        shape = (shape[2], *shape[:2])  # cameras are returned as (C, H, W)
                    elif dtype.startswith("float"):
                        dtype = "float"  # the default format returns floats of any precision as float32
                    formats.append((dtype, shape))
                if formats[0] != formats[1]:
                    raise ValueError(
                        f"The datasets 0 and {i} return different values for {key!r}. "
                        f"(dtype, shape) is {formats[0]} and {formats[1]}."
                    )

        self.features = {}
        for key, feature in features[0].items():
            shared = {"dtype": feature["dtype"], "shape": feature["shape"], "names": feature.get("names")}
            # The names of a camera are the order of its axes and belong to the shape next to them.
            if feature["dtype"] not in ("image", "video") and any(
                other[key].get("names") != shared["names"] for other in features
            ):
                shared["names"] = None
                logger.warning(
                    f"The datasets name the dimensions of {key!r} differently, so the shared feature has no names. "
                    "Settings that select dimensions by name, such as `relative_exclude_joints`, will not apply."
                )
            if is_depth_map(feature):
                shared["info"] = {"is_depth_map": True}
            self.features[key] = shared

    @property
    def camera_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] in ("video", "image")]

    @property
    def depth_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if is_depth_map(ft)]

    @property
    def has_language_columns(self) -> bool:
        return any(column in self.features for column in LANGUAGE_COLUMNS)


class MultiLeRobotDataset(torch.utils.data.Dataset):
    """A concatenation of datasets that return the same features.

    A sample is the one of its dataset, plus ``dataset_index``, the position of that dataset in ``datasets``.
    """

    def __init__(self, datasets: Sequence[LeRobotDataset]):
        self.datasets = list(datasets)
        self.meta = MultiLeRobotDatasetMetadata([dataset.meta for dataset in self.datasets])
        self.schema = MultiLeRobotDatasetSchema([dataset.schema for dataset in self.datasets])
        self._offsets = [0, *accumulate(len(dataset) for dataset in self.datasets)]

    @property
    def num_frames(self) -> int:
        return self._offsets[-1]

    @property
    def num_episodes(self) -> int:
        return sum(dataset.num_episodes for dataset in self.datasets)

    def __len__(self) -> int:
        return self.num_frames

    def _resolve_index(self, idx: int) -> tuple[int, int]:
        idx = range(len(self))[idx]  # negative indices count from the end
        dataset_index = bisect_right(self._offsets, idx) - 1
        return dataset_index, idx - self._offsets[dataset_index]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        dataset_index, local_index = self._resolve_index(idx)
        sample = self.datasets[dataset_index][local_index]
        return {**sample, "dataset_index": torch.tensor(dataset_index)}

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any]]:
        """Read once per dataset and return samples in the requested order, including duplicates."""
        if type(self).__getitem__ is not MultiLeRobotDataset.__getitem__:
            return [self[idx] for idx in indices]

        groups: dict[int, list[int]] = defaultdict(list)
        order = []
        for idx in indices:
            dataset_index, local_index = self._resolve_index(idx)
            groups[dataset_index].append(local_index)
            order.append(dataset_index)

        batches = {
            i: self.datasets[i]._iter_items(local_indices, interleaved=len(groups) > 1)
            for i, local_indices in groups.items()
        }
        return [
            {**next(batches[i]), "dataset_index": torch.scalar_tensor(i, dtype=torch.long)} for i in order
        ]
