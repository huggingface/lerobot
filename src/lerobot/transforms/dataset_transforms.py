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
import copy
from collections.abc import Sequence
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
    PAD_DIM,
    PAD_KEY,
    PAD_SIZE,
    PAD_TIME,
)

RESERVED_KEYS = (*DEFAULT_FEATURES, "task", *LANGUAGE_COLUMNS)
CAMERA_DTYPES = ("video", "image")
_INTERPOLATION_MODES: dict[str, InterpolationMode] = {
    "nearest": InterpolationMode.NEAREST,
    "bilinear": InterpolationMode.BILINEAR,
    "bicubic": InterpolationMode.BICUBIC,
}
# Values for zero-padded vector dimensions that map 0.0 to 0.0 across MEAN_STD,
# MIN_MAX, QUANTILES, and QUANTILE10 normalization modes.
_PAD_STAT_FILL: dict[str, float] = {
    "mean": 0.0,
    "std": 1.0,
    "min": -1.0,
    "max": 1.0,
    "q01": -1.0,
    "q10": -1.0,
    "q50": 0.0,
    "q90": 1.0,
    "q99": 1.0,
}


@dataclass
class DatasetTransform(draccus.ChoiceRegistry, abc.ABC):
    """One deterministic, stateless step applied to each sample of a dataset on CPU workers.

    Subclasses are dataclasses whose fields form their JSON/YAML configuration and whose registered
    ``type`` selects the class via ``draccus.ChoiceRegistry``. Every transform must be stateless,
    deterministic, picklable for ``spawn`` workers, and non-mutating: its methods return new dicts and
    leave their input unchanged.

    Inside a :class:`DatasetTransformPipeline`:
    - Every numeric tensor ends with its declared feature shape, including ``(1,)`` scalars.
    - A native time window adds ``pad.time.{key}`` and usually a leading axis ``T``. Video readers
      squeeze a singleton window. Choose aligned frame offsets for columns combined by a step.
    - Camera tensors have trailing shape ``(C, H, W)`` (or ``(T, C, H, W)``) and preserve input dtype.
    """

    @abc.abstractmethod
    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        """Transform one sample dict and return a new dict."""

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Describe the effect on feature metadata. Override when keys, shapes, dtypes, or names change."""
        return features

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Statistics to normalize the transformed samples with. Defaults to a no-op.

        ``features`` describes the samples before this step.
        """
        return stats


def _feature_key(key: str) -> str:
    """Return the feature name that ``key`` belongs to, stripping any ``pad.time.`` prefix."""
    return key.removeprefix(f"{PAD_TIME}.")


def _rename_mapping(mapping: dict[str, Any], rename_map: dict[str, str]) -> dict[str, Any]:
    renamed: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for key, value in mapping.items():
        feature = _feature_key(key)
        prefix = key[: len(key) - len(feature)]
        new_key = prefix + rename_map.get(feature, feature)
        if new_key in sources:
            raise ValueError(f"Both {sources[new_key]!r} and {key!r} map to {new_key!r} under rename_map.")
        renamed[new_key] = value
        sources[new_key] = key
    return renamed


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
    shape = tuple(feature["shape"])
    if len(shape) != 3:
        raise ValueError(f"Expected 3D camera feature shape, got {shape}.")
    if _is_chw_feature(feature):
        channels, height, width = shape
        return height, width, channels
    height, width, channels = shape
    return height, width, channels


def _with_image_hw(feature: dict[str, Any], height: int, width: int) -> dict[str, Any]:
    _, _, channels = _image_hwc(feature)
    new_shape = (channels, height, width) if _is_chw_feature(feature) else (height, width, channels)
    return {**feature, "shape": new_shape}


def pad_markers(features: dict[str, dict[str, Any]]) -> dict[str, torch.Tensor]:
    """The constant ``pad.*`` entries of every sample, read from the features."""
    markers = {}
    for key, feature in features.items():
        if any(feature.get("dim_is_pad", ())):
            markers[f"{PAD_DIM}.{key}"] = torch.tensor(feature["dim_is_pad"], dtype=torch.bool)
        if "unpadded_size" in feature and tuple(feature["unpadded_size"]) != _image_hwc(feature)[:2]:
            markers[f"{PAD_SIZE}.{key}"] = torch.tensor(tuple(feature["unpadded_size"]), dtype=torch.int64)
        if feature.get("is_filled"):
            markers[f"{PAD_KEY}.{key}"] = torch.tensor(True, dtype=torch.bool)
    return markers


@DatasetTransform.register_subclass("rename_features")
@dataclass
class RenameFeaturesTransform(DatasetTransform):
    """Rename features according to ``rename_map``."""

    rename_map: dict[str, str]

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return _rename_mapping(item, self.rename_map)

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return _rename_mapping(features, self.rename_map)

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        return _rename_mapping(stats, self.rename_map)


@DatasetTransform.register_subclass("select_features")
@dataclass
class SelectFeaturesTransform(DatasetTransform):
    """Keep the listed features (plus reserved metadata columns) and drop all others."""

    keys: list[str]

    def _keep(self, key: str) -> bool:
        feature = _feature_key(key)
        return feature in self.keys or feature in RESERVED_KEYS

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in item.items() if self._keep(key)}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {key: feature for key, feature in features.items() if self._keep(key)}

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        return {key: value for key, value in stats.items() if self._keep(key)}


@DatasetTransform.register_subclass("slice_vector")
@dataclass
class SliceVectorTransform(DatasetTransform):
    """Keep the dimensions ``indices`` of a vector feature, in the given order."""

    key: str
    indices: list[int]

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {**item, self.key: item[self.key][..., self.indices]}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        feature = features[self.key]
        dim = feature["shape"][-1]
        for idx in self.indices:
            if not -dim <= idx < dim:
                raise IndexError(f"Index {idx} out of bounds for feature {self.key!r} of size {dim}.")
        sliced: dict[str, Any] = {**feature, "shape": (*feature["shape"][:-1], len(self.indices))}
        flat_names = _flatten_dim_names(feature.get("names"), dim)
        sliced["names"] = [flat_names[i] for i in self.indices] if flat_names is not None else None
        if isinstance(feature.get("dim_is_pad"), list):
            sliced["dim_is_pad"] = [feature["dim_is_pad"][i] for i in self.indices]
        return {**features, self.key: sliced}

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        if self.key not in stats:
            return stats
        src = stats[self.key]
        out: dict[str, Any] = {}
        for stat_name, value in src.items():
            if stat_name == "count":
                out[stat_name] = value
            else:
                out[stat_name] = np.atleast_1d(np.asarray(value))[..., self.indices]
        return {**stats, self.key: out}


@DatasetTransform.register_subclass("concat_vectors")
@dataclass
class ConcatVectorsTransform(DatasetTransform):
    """Concatenate vector features along their last dimension into ``output_key``.

    Give all inputs the same ordered frame offsets in ``DatasetConfig.delta_indices`` when needed.
    Equal tensor shapes alone do not imply that the time steps match.
    """

    keys: list[str]
    output_key: str

    def __post_init__(self) -> None:
        if not self.keys:
            raise ValueError("concat_vectors requires at least one input key.")

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        time_pads = [item.pop(f"{PAD_TIME}.{key}") for key in self.keys if f"{PAD_TIME}.{key}" in item]
        item[self.output_key] = torch.cat([item.pop(key) for key in self.keys], dim=-1)
        if time_pads:
            item[f"{PAD_TIME}.{self.output_key}"] = torch.stack(time_pads).any(dim=0)
        return item

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        features = dict(features)
        parts = [features.pop(key) for key in self.keys]
        if self.output_key in features:
            raise ValueError(f"concat_vectors output_key {self.output_key!r} already exists in features.")
        prefix_shapes = {tuple(part["shape"][:-1]) for part in parts}
        if len(prefix_shapes) != 1:
            raise ValueError(f"concat_vectors inputs {self.keys} have incompatible shapes.")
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
        merged: dict[str, Any] = {
            "dtype": parts[0]["dtype"],
            "shape": (*parts[0]["shape"][:-1], sum(sizes)),
            "names": names,
        }
        # Dimensions originating from a filled feature count as padded dimensions of the merged vector.
        dim_is_pad = [
            p
            for part, size in zip(parts, sizes, strict=True)
            for p in part.get("dim_is_pad", [bool(part.get("is_filled"))] * size)
        ]
        if any(dim_is_pad) or any("dim_is_pad" in part for part in parts):
            merged["dim_is_pad"] = dim_is_pad
        features[self.output_key] = merged
        return features

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        if not any(key in stats for key in self.keys):
            return stats
        out = dict(stats)
        if not all(key in out for key in self.keys):
            for key in self.keys:
                out.pop(key, None)
            return out
        parts = [out.pop(key) for key in self.keys]
        common_stat_keys = [k for k in parts[0] if k != "count" and all(k in part for part in parts[1:])]
        merged: dict[str, Any] = {}
        if "count" in parts[0]:
            merged["count"] = parts[0]["count"]
        for stat_name in common_stat_keys:
            merged[stat_name] = np.concatenate(
                [np.atleast_1d(np.asarray(part[stat_name])) for part in parts], axis=-1
            )
        out[self.output_key] = merged
        return out


@DatasetTransform.register_subclass("pad_vector")
@dataclass
class PadVectorTransform(DatasetTransform):
    """Pad the last dimension of a vector feature with zeros up to ``size``."""

    key: str
    size: int

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValueError(f"pad_vector size must be non-negative, got {self.size}.")

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        value = item[self.key]
        added = self.size - value.shape[-1]
        if added < 0:
            raise ValueError(
                f"Cannot pad {self.key!r} of size {value.shape[-1]} to the smaller size {self.size}."
            )
        return {**item, self.key: torch.nn.functional.pad(value, (0, added))}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        feature = features[self.key]
        dim = feature["shape"][-1]
        added = self.size - dim
        if added < 0:
            raise ValueError(f"Cannot pad {self.key!r} of size {dim} to the smaller size {self.size}.")
        if added == 0 and "dim_is_pad" not in feature:
            return features
        flat_names = _flatten_dim_names(feature.get("names"), dim)
        names = [*flat_names, *[None] * added] if flat_names is not None else None
        dim_is_pad = [*feature.get("dim_is_pad", [False] * dim), *[True] * added]
        return {
            **features,
            self.key: {
                **feature,
                "shape": (*feature["shape"][:-1], self.size),
                "names": names,
                "dim_is_pad": dim_is_pad,
            },
        }

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        if self.key not in stats:
            return stats
        src = stats[self.key]
        out: dict[str, Any] = {}
        for stat_name, value in src.items():
            if stat_name == "count":
                out[stat_name] = value
                continue
            arr = np.atleast_1d(np.asarray(value))
            added = self.size - arr.shape[-1]
            if added < 0:
                raise ValueError(
                    f"Cannot pad stats for {self.key!r} of size {arr.shape[-1]} to the smaller size {self.size}."
                )
            fill_value = _PAD_STAT_FILL.get(stat_name, 0.0)
            out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.dtype(np.float64)
            pad_arr = np.full((*arr.shape[:-1], added), fill_value, dtype=out_dtype)
            out[stat_name] = np.concatenate([arr.astype(out_dtype, copy=False), pad_arr], axis=-1)
        return {**stats, self.key: out}


@DatasetTransform.register_subclass("scale_vector")
@dataclass
class ScaleVectorTransform(DatasetTransform):
    """Multiply selected dimensions (or all dimensions) of a vector feature by ``scale``."""

    key: str
    scale: float | list[float]
    indices: list[int] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.scale, list) and self.indices is not None and len(self.scale) != len(self.indices):
            raise ValueError(f"scale_vector got {len(self.scale)} scales for {len(self.indices)} indices.")

    def _factor(self, dim: int, dtype: np.dtype[Any]) -> np.ndarray:
        out_dtype = dtype if np.issubdtype(dtype, np.floating) else np.dtype(np.float64)
        factor: np.ndarray = np.ones(dim, dtype=out_dtype)
        if isinstance(self.scale, list) and self.indices is None and len(self.scale) != dim:
            raise ValueError(
                f"scale_vector got {len(self.scale)} scales for feature {self.key!r} of size {dim}."
            )
        idx: slice | list[int] = slice(None) if self.indices is None else self.indices
        factor[idx] = self.scale
        return factor

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        value = item[self.key].clone()
        idx: slice | list[int] = slice(None) if self.indices is None else self.indices
        scale: float | torch.Tensor = (
            torch.tensor(self.scale, dtype=value.dtype, device=value.device)
            if isinstance(self.scale, list)
            else self.scale
        )
        value[..., idx] *= scale
        return {**item, self.key: value}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        feature = features[self.key]
        dim = feature["shape"][-1]
        if self.indices is not None:
            for idx in self.indices:
                if not -dim <= idx < dim:
                    raise IndexError(f"Index {idx} out of bounds for feature {self.key!r} of size {dim}.")
            resolved = [idx % dim for idx in self.indices]
            if len(set(resolved)) != len(resolved):
                raise ValueError(f"scale_vector received duplicate indices for {self.key!r}: {self.indices}.")
        elif isinstance(self.scale, list) and len(self.scale) != dim:
            raise ValueError(
                f"scale_vector got {len(self.scale)} scales for feature {self.key!r} of size {dim}."
            )
        return features

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        if self.key not in stats:
            return stats
        src = stats[self.key]
        sample_arr = next((np.atleast_1d(np.asarray(v)) for k, v in src.items() if k != "count"), None)
        if sample_arr is None:
            return stats
        factor = self._factor(sample_arr.shape[-1], sample_arr.dtype)
        out: dict[str, Any] = {}
        if "count" in src:
            out["count"] = src["count"]
        for name in ("mean", "q50"):
            if name in src:
                out[name] = np.atleast_1d(np.asarray(src[name])) * factor
        if "std" in src:
            out["std"] = np.atleast_1d(np.asarray(src["std"])) * np.abs(factor)
        for lo_key, hi_key in (("min", "max"), ("q01", "q99"), ("q10", "q90")):
            if lo_key in src and hi_key in src:
                a = np.atleast_1d(np.asarray(src[lo_key])) * factor
                b = np.atleast_1d(np.asarray(src[hi_key])) * factor
                out[lo_key], out[hi_key] = np.minimum(a, b), np.maximum(a, b)
            elif lo_key in src and np.all(factor >= 0):
                out[lo_key] = np.atleast_1d(np.asarray(src[lo_key])) * factor
            elif hi_key in src and np.all(factor >= 0):
                out[hi_key] = np.atleast_1d(np.asarray(src[hi_key])) * factor
        return {**stats, self.key: out}


@DatasetTransform.register_subclass("pad_image")
@dataclass
class PadImageTransform(DatasetTransform):
    """Place camera features in the top-left corner of a zero-filled canvas of ``size`` = (height, width)."""

    keys: list[str]
    size: tuple[int, int]

    def __post_init__(self) -> None:
        if len(self.size) != 2 or self.size[0] <= 0 or self.size[1] <= 0:
            raise ValueError(f"pad_image size must be positive (height, width), got {self.size}.")

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        padded = {}
        for key in self.keys:
            height, width = item[key].shape[-2:]
            if height > self.size[0] or width > self.size[1]:
                raise ValueError(
                    f"Camera {key!r} is {(height, width)}, larger than the canvas {tuple(self.size)}."
                )
            padded[key] = torch.nn.functional.pad(
                item[key], (0, self.size[1] - width, 0, self.size[0] - height)
            )
        return {**item, **padded}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        features = dict(features)
        for key in self.keys:
            height, width, _ = _image_hwc(features[key])
            if height > self.size[0] or width > self.size[1]:
                raise ValueError(
                    f"Camera {key!r} is {(height, width)}, larger than the canvas {tuple(self.size)}."
                )
            if (height, width) == tuple(self.size) and "unpadded_size" not in features[key]:
                continue
            unpadded_size = features[key].get("unpadded_size", (height, width))
            features[key] = {
                **_with_image_hw(features[key], self.size[0], self.size[1]),
                "unpadded_size": unpadded_size,
            }
        return features


@DatasetTransform.register_subclass("resize_image")
@dataclass
class ResizeImageTransform(DatasetTransform):
    """Resize camera features to ``size`` = (height, width)."""

    keys: list[str]
    size: tuple[int, int]
    interpolation: Literal["nearest", "bilinear", "bicubic"] = "bilinear"

    def __post_init__(self) -> None:
        if len(self.size) != 2 or self.size[0] <= 0 or self.size[1] <= 0:
            raise ValueError(f"resize_image size must be positive (height, width), got {self.size}.")
        if self.interpolation not in _INTERPOLATION_MODES:
            raise ValueError(
                f"Unsupported interpolation {self.interpolation!r}. "
                f"Expected one of {sorted(_INTERPOLATION_MODES)}."
            )

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        mode = _INTERPOLATION_MODES[self.interpolation]
        antialias = self.interpolation != "nearest"
        resized = {
            key: F.resize(item[key], list(self.size), interpolation=mode, antialias=antialias)
            for key in self.keys
        }
        return {**item, **resized}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        features = dict(features)
        for key in self.keys:
            if "unpadded_size" in features[key]:
                raise ValueError(f"Resize {key!r} before `pad_image`, not after.")
            features[key] = _with_image_hw(features[key], self.size[0], self.size[1])
        return features


@DatasetTransform.register_subclass("crop_image")
@dataclass
class CropImageTransform(DatasetTransform):
    """Crop camera features to the rectangle starting at ``(top, left)`` with size ``(height, width)``."""

    keys: list[str]
    top: int
    left: int
    height: int
    width: int

    def __post_init__(self) -> None:
        if self.top < 0 or self.left < 0 or self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"crop_image requires non-negative top/left and positive height/width, got "
                f"top={self.top}, left={self.left}, height={self.height}, width={self.width}."
            )

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        cropped = {}
        for key in self.keys:
            img = item[key]
            height, width = img.shape[-2:]
            if self.top + self.height > height or self.left + self.width > width:
                raise ValueError(
                    f"Crop box (top={self.top}, left={self.left}, height={self.height}, width={self.width}) "
                    f"exceeds image {key!r} of size {(height, width)}."
                )
            # Clone to release the uncropped parent storage before DataLoader IPC.
            cropped[key] = img[
                ..., self.top : self.top + self.height, self.left : self.left + self.width
            ].clone()
        return {**item, **cropped}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        features = dict(features)
        for key in self.keys:
            if "unpadded_size" in features[key]:
                raise ValueError(f"Crop {key!r} before `pad_image`, not after.")
            height, width, _ = _image_hwc(features[key])
            if self.top + self.height > height or self.left + self.width > width:
                raise ValueError(
                    f"Crop box (top={self.top}, left={self.left}, height={self.height}, width={self.width}) "
                    f"exceeds camera {key!r} of size {(height, width)}."
                )
            features[key] = _with_image_hw(features[key], self.height, self.width)
        return features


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

    def _convert(self, depth: Any) -> Any:
        return depth * 1000.0 if self.to_unit == "mm" else depth / 1000.0

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {**item, **{key: self._convert(item[key]) for key in self.keys}}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        features = dict(features)
        for key in self.keys:
            info = features[key].get("info") or {}
            unit = info.get("depth_unit") or self.from_unit
            if unit != self.from_unit:
                raise ValueError(f"Depth feature {key!r} is in {unit!r}, not in {self.from_unit!r}.")
            features[key] = {**features[key], "info": {**info, "depth_unit": self.to_unit}}
        return features

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        stats = dict(stats)
        for key in self.keys:
            if key in stats:
                stats[key] = {
                    name: value if name == "count" else self._convert(value)
                    for name, value in stats[key].items()
                }
        return stats


@DatasetTransform.register_subclass("use_imagenet_stats")
@dataclass
class UseImagenetStatsTransform(DatasetTransform):
    """Normalize every RGB camera with the ImageNet mean and std. The samples are unchanged.

    Put it after the steps that add cameras, so that it covers them.
    """

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return item

    def transform_stats(
        self, stats: dict[str, dict[str, Any]], features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        imagenet = {name: torch.tensor(value, dtype=torch.float32) for name, value in IMAGENET_STATS.items()}
        rgb_keys = [
            key for key, ft in features.items() if ft["dtype"] in CAMERA_DTYPES and _image_hwc(ft)[2] == 3
        ]
        return {**stats, **{key: {**stats.get(key, {}), **imagenet} for key in rgb_keys}}


@DatasetTransform.register_subclass("fill_missing_feature_like")
@dataclass
class FillMissingFeatureLikeTransform(DatasetTransform):
    """Add zero-filled feature ``key`` matching the layout of ``like`` when ``key`` is absent."""

    key: str
    like: str

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        if self.key in item:
            return item
        filled: dict[str, Any] = {self.key: torch.zeros_like(item[self.like])}
        if f"{PAD_TIME}.{self.like}" in item:
            filled[f"{PAD_TIME}.{self.key}"] = torch.zeros_like(item[f"{PAD_TIME}.{self.like}"])
        return {**item, **filled}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if self.key in features:
            return features
        like = features[self.like]
        filled: dict[str, Any] = {
            "dtype": like["dtype"],
            "shape": tuple(like["shape"]),
            "names": like.get("names"),
            "is_filled": True,
        }
        if "info" in like:
            filled["info"] = copy.deepcopy(like["info"])
        if "video_info" in like:
            filled["video_info"] = copy.deepcopy(like["video_info"])
        return {**features, self.key: filled}


@DatasetTransform.register_subclass("fill_missing_feature_with_shape")
@dataclass
class FillMissingFeatureWithShapeTransform(DatasetTransform):
    """Add zero-filled feature ``key`` with explicit ``shape`` and ``dtype`` when ``key`` is absent."""

    key: str
    shape: list[int]
    dtype: str = "float32"
    time_steps: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(getattr(torch, self.dtype, None), torch.dtype):
            raise ValueError(f"Unsupported torch dtype {self.dtype!r} for fill_missing_feature_with_shape.")
        if self.time_steps is not None and self.time_steps <= 0:
            raise ValueError(f"time_steps must be positive, got {self.time_steps}.")

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        if self.key in item:
            return item
        window = [] if self.time_steps is None else [self.time_steps]
        filled: dict[str, Any] = {
            self.key: torch.zeros((*window, *self.shape), dtype=getattr(torch, self.dtype))
        }
        if self.time_steps is not None:
            filled[f"{PAD_TIME}.{self.key}"] = torch.zeros(self.time_steps, dtype=torch.bool)
        return {**item, **filled}

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if self.key in features:
            return features
        filled = {"dtype": self.dtype, "shape": tuple(self.shape), "names": None, "is_filled": True}
        return {**features, self.key: filled}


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

    def transform_features(self, features: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Features of the transformed samples."""
        for step in self.steps:
            features = step.transform_features(features)
        return features

    def transform_stats(
        self, stats: dict[str, dict[str, Any]] | None, features: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]] | None:
        """Statistics to normalize the transformed samples with, from the stored ``stats`` and ``features``."""
        if stats is None:
            return None
        for step in self.steps:
            stats = step.transform_stats(stats, features)
            features = step.transform_features(features)
        return stats
