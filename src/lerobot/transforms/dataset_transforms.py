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

import abc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import draccus
import numpy as np
import torch
import torchvision.transforms.v2.functional as F  # noqa: N812
from torchvision.transforms import InterpolationMode

from lerobot.utils.constants import (
    DEFAULT_FEATURES,
    IMAGENET_STATS,
    LANGUAGE_COLUMNS,
    PAD_TIME,
)

RESERVED_KEYS = (*DEFAULT_FEATURES, "task", *LANGUAGE_COLUMNS)
CAMERA_DTYPES = ("video", "image")


@dataclass
class DatasetTransform(draccus.ChoiceRegistry, abc.ABC):
    """One deterministic, stateless step applied to each sample of a dataset on CPU workers.

    Subclasses are dataclasses whose fields form their JSON/YAML configuration and whose registered
    ``type`` selects the class via ``draccus.ChoiceRegistry``. Every transform must be stateless,
    deterministic, picklable for ``spawn`` workers, and non-mutating: its methods return new dicts and
    leave their input unchanged.

    A step describes its effect twice: ``__call__`` on a sample, and ``transform_schema`` on the features and
    statistics of the dataset. Policies and processors are built from the latter before any sample is read.

    Inside a :class:`DatasetTransformPipeline`:
    - Every numeric tensor ends with its declared feature shape, including ``(1,)`` scalars.
    - A native time window adds ``pad.time.{key}`` and usually a leading axis ``T``. Video readers
      squeeze a singleton window. Choose aligned frame offsets for columns combined by a step.
    - Camera tensors have trailing shape ``(C, H, W)`` (or ``(T, C, H, W)``) and preserve input dtype.
    """

    @abc.abstractmethod
    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        """Transform one sample dict and return a new dict."""

    @abc.abstractmethod
    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        """Return the features of the transformed samples and the statistics to normalize them with.

        ``stats`` may lack any feature. Return both unchanged when the step does not affect them.
        """


def map_stats(
    stats: dict[str, dict], keys: Sequence[str], fn: Callable[[torch.Tensor], torch.Tensor]
) -> dict[str, dict]:
    """Statistics of the features ``keys`` after ``fn`` was applied to their values.

    ``fn`` is the function that ``__call__`` applies to the samples. It has to select, reorder, scale or
    shift dimensions, because only then the statistics of its outputs follow from those of its inputs.
    """
    stats = dict(stats)
    for key in keys:
        if key not in stats:
            continue
        values = {
            name: torch.as_tensor(np.atleast_1d(np.asarray(value, dtype=np.float64)))
            for name, value in stats[key].items()
            if name != "count"
        }
        mapped = {name: fn(value) for name, value in values.items()}
        if "std" in values:
            # An offset does not change the std, and a negative scale does not make it negative.
            mapped["std"] = (mapped["std"] - fn(torch.zeros_like(values["std"]))).abs()
        for low, high in (("min", "max"), ("q01", "q99"), ("q10", "q90")):
            if low in mapped and high in mapped:
                # A negative scale swaps the two.
                bounds = torch.stack([mapped[low], mapped[high]])
                mapped[low], mapped[high] = bounds.amin(dim=0), bounds.amax(dim=0)
        stats[key] = {**stats[key], **{name: value.numpy() for name, value in mapped.items()}}
    return stats


def _feature_key(key: str) -> str:
    """Return the feature name that ``key`` belongs to, stripping any ``pad.time.`` prefix."""
    return key.removeprefix(f"{PAD_TIME}.")


def _flatten_dim_names(names: Any, size: int) -> list[str | None] | None:
    if names is None:
        return None
    if isinstance(names, list):
        return names if len(names) == size else None
    if isinstance(names, dict) and all(isinstance(v, (list, tuple)) for v in names.values()):
        flat = [name for group in names.values() for name in group]
        return flat if len(flat) == size else None
    return None


def _is_chw_feature(feature: dict[str, Any]) -> bool:
    names = feature.get("names")
    return isinstance(names, (list, tuple)) and len(names) == 3 and names[0] in ("channel", "channels")


def _image_hwc(feature: dict[str, Any]) -> tuple[int, int, int]:
    if _is_chw_feature(feature):
        channels, height, width = feature["shape"]
    else:
        height, width, channels = feature["shape"]
    return height, width, channels


def _with_image_hw(feature: dict[str, Any], height: int, width: int) -> dict[str, Any]:
    _, _, channels = _image_hwc(feature)
    new_shape = (channels, height, width) if _is_chw_feature(feature) else (height, width, channels)
    return {**feature, "shape": new_shape}


@DatasetTransform.register_subclass("rename_features")
@dataclass
class RenameFeaturesTransform(DatasetTransform):
    """Rename features according to ``rename_map``."""

    rename_map: dict[str, str]

    def _rename(self, mapping: dict[str, Any]) -> dict[str, Any]:
        renamed = {}
        for key, value in mapping.items():
            feature = _feature_key(key)
            prefix = key.removesuffix(feature)
            renamed[prefix + self.rename_map.get(feature, feature)] = value
        if len(renamed) != len(mapping):
            raise ValueError(f"{self.rename_map} gives several features the same key.")
        return renamed

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return self._rename(item)

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        return self._rename(features), self._rename(stats)


@DatasetTransform.register_subclass("select_features")
@dataclass
class SelectFeaturesTransform(DatasetTransform):
    """Keep the listed features (plus reserved metadata columns) and drop all others."""

    keys: list[str]

    def _select(self, mapping: dict[str, Any]) -> dict[str, Any]:
        kept = (*self.keys, *RESERVED_KEYS)
        return {key: value for key, value in mapping.items() if _feature_key(key) in kept}

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return self._select(item)

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        return self._select(features), self._select(stats)


@DatasetTransform.register_subclass("slice_vector")
@dataclass
class SliceVectorTransform(DatasetTransform):
    """Keep the dimensions ``indices`` of a vector feature, in the given order."""

    key: str
    indices: list[int]

    def _slice(self, value: torch.Tensor) -> torch.Tensor:
        return value[..., self.indices]

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {**item, self.key: self._slice(item[self.key])}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        feature = features[self.key]
        dim = feature["shape"][-1]
        sliced: dict[str, Any] = {**feature, "shape": (*feature["shape"][:-1], len(self.indices))}
        flat_names = _flatten_dim_names(feature.get("names"), dim)
        sliced["names"] = [flat_names[i] for i in self.indices] if flat_names is not None else None
        return {**features, self.key: sliced}, map_stats(stats, [self.key], self._slice)


@DatasetTransform.register_subclass("concat_vectors")
@dataclass
class ConcatVectorsTransform(DatasetTransform):
    """Concatenate vector features along their last dimension into ``output_key``.

    Give all inputs the same ordered frame offsets in ``DatasetConfig.delta_indices`` when needed.
    Equal tensor shapes alone do not imply that the time steps match.
    """

    keys: list[str]
    output_key: str

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        time_pads = [item.pop(f"{PAD_TIME}.{key}") for key in self.keys if f"{PAD_TIME}.{key}" in item]
        item[self.output_key] = torch.cat([item.pop(key) for key in self.keys], dim=-1)
        if time_pads:
            item[f"{PAD_TIME}.{self.output_key}"] = torch.stack(time_pads).any(dim=0)
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        features, stats = dict(features), dict(stats)
        parts = [features.pop(key) for key in self.keys]
        if self.output_key in features:
            raise ValueError(f"The dataset already has a feature {self.output_key!r}.")
        sizes = [part["shape"][-1] for part in parts]
        flat_names = [
            _flatten_dim_names(part.get("names"), size) for part, size in zip(parts, sizes, strict=True)
        ]
        names = (
            [
                name
                for part_names, size in zip(flat_names, sizes, strict=True)
                for name in (part_names or [None] * size)
            ]
            if any(part_names is not None for part_names in flat_names)
            else None
        )
        features[self.output_key] = {
            "dtype": parts[0]["dtype"],
            "shape": (*parts[0]["shape"][:-1], sum(sizes)),
            "names": names,
        }

        # The statistics of some dimensions do not describe the whole vector.
        part_stats = [stats.pop(key) for key in self.keys if key in stats]
        if len(part_stats) == len(self.keys):
            merged = {
                name: np.concatenate([np.atleast_1d(part[name]) for part in part_stats], axis=-1)
                for name in part_stats[0]
                if name != "count" and all(name in part for part in part_stats)
            }
            if "count" in part_stats[0]:
                merged["count"] = part_stats[0]["count"]
            stats[self.output_key] = merged
        return features, stats


@DatasetTransform.register_subclass("scale_vector")
@dataclass
class ScaleVectorTransform(DatasetTransform):
    """Multiply selected dimensions (or all dimensions) of a vector feature by ``scale``."""

    key: str
    scale: float | list[float]
    indices: list[int] | None = None

    def _scale(self, value: torch.Tensor) -> torch.Tensor:
        value = value.clone()
        idx: slice | list[int] = slice(None) if self.indices is None else self.indices
        value[..., idx] *= torch.tensor(self.scale, dtype=value.dtype, device=value.device)
        return value

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {**item, self.key: self._scale(item[self.key])}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        return features, map_stats(stats, [self.key], self._scale)


@DatasetTransform.register_subclass("resize_image")
@dataclass
class ResizeImageTransform(DatasetTransform):
    """Resize camera features to ``size`` = (height, width)."""

    keys: list[str]
    size: tuple[int, int]
    interpolation: Literal["nearest", "bilinear", "bicubic"] = "bilinear"

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        size, mode = list(self.size), InterpolationMode(self.interpolation)
        return {**item, **{key: F.resize(item[key], size, interpolation=mode) for key in self.keys}}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        features = dict(features)
        for key in self.keys:
            features[key] = _with_image_hw(features[key], self.size[0], self.size[1])
        return features, stats


@DatasetTransform.register_subclass("convert_depth_unit")
@dataclass
class ConvertDepthUnitTransform(DatasetTransform):
    """Convert depth features and their statistics between metres (``"m"``) and millimetres (``"mm"``)."""

    keys: list[str]
    from_unit: str
    to_unit: str

    def __post_init__(self) -> None:
        if {self.from_unit, self.to_unit} != {"m", "mm"}:
            raise ValueError(
                f"convert_depth_unit converts between 'm' and 'mm', got {self.from_unit!r} to {self.to_unit!r}."
            )

    def _convert(self, depth: torch.Tensor) -> torch.Tensor:
        return depth * 1000.0 if self.to_unit == "mm" else depth / 1000.0

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {**item, **{key: self._convert(item[key]) for key in self.keys}}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        features = dict(features)
        for key in self.keys:
            info = features[key].get("info") or {}
            unit = info.get("depth_unit") or self.from_unit
            if unit != self.from_unit:
                raise ValueError(f"Depth feature {key!r} is in {unit!r}, not in {self.from_unit!r}.")
            features[key] = {**features[key], "info": {**info, "depth_unit": self.to_unit}}
        return features, map_stats(stats, self.keys, self._convert)


@DatasetTransform.register_subclass("use_imagenet_stats")
@dataclass
class UseImagenetStatsTransform(DatasetTransform):
    """Normalize every RGB camera with the ImageNet mean and std. The samples are unchanged.

    Put it after the steps that add cameras, so that it covers them.
    """

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        imagenet = {name: torch.tensor(value, dtype=torch.float32) for name, value in IMAGENET_STATS.items()}
        rgb_keys = [
            key for key, ft in features.items() if ft["dtype"] in CAMERA_DTYPES and _image_hwc(ft)[2] == 3
        ]
        return features, {**stats, **{key: {**stats.get(key, {}), **imagenet} for key in rgb_keys}}


class DatasetTransformPipeline:
    """An ordered sequence of transforms, applied as one.

    It holds no information about a dataset, so the same pipeline can serve several datasets. Numeric
    tensors have their declared feature shape on the way in and out, including the ``(1,)`` of a scalar.
    """

    def __init__(self, steps: Sequence[DatasetTransform] = ()):
        self.steps = list(steps)

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        for step in self.steps:
            item = step(item)
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        """Return the features of the transformed samples and the statistics to normalize them with."""
        for step in self.steps:
            try:
                features, stats = step.transform_schema(features, stats)
            except Exception as error:
                error.add_note(f"Raised by {step} for the features {sorted(features)}.")
                raise
        return features, stats
