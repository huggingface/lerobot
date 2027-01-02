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
import logging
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
    PAD_DIM,
    PAD_KEY,
    PAD_PREFIX_RE,
    PAD_SIZE,
    PAD_TIME,
)

logger = logging.getLogger(__name__)

# Statistics of added zeros, with which they stay zero in every normalization mode.
NEUTRAL_STATS = {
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
class DatasetTransformStep(draccus.ChoiceRegistry, abc.ABC):
    """A step that brings the samples of a dataset into the format of the robot or environment of the policy.

    Datasets name, order and measure the same quantities differently. Dataset transforms remove these
    differences and only run on datasets, because the robot already returns the right format. An operation that
    the deployment also needs, such as normalization or cropping, is a processor step, which is saved with the
    policy.

    A subclass is a dataclass, registered with ``DatasetTransformStep.register_subclass``, whose fields are its
    configuration. ``__call__`` transforms a sample, and ``transform_schema`` its description in the schema of
    the dataset, from which policies and processors are built before any sample is read. Both return new dicts
    and leave their input unchanged. A step has no state and no randomness, and it is pickled for the DataLoader
    workers.

    The values of a sample are tensors with these shapes:

    - A vector ends with the shape of its feature, which is ``(1,)`` for a scalar.
    - A camera ends with ``(C, H, W)``, as uint8 or float. Image augmentation comes before the steps.
    - A feature with a time window has a leading axis and an indicator ``pad.time.{key}``.

    A step that pads a feature marks it in an indicator such as ``pad.dim.{key}``, see ``lerobot.utils.constants``.
    The marker is there even when this dataset needs no padding, so that the keys of a sample only depend on the
    configuration. A feature without a marker has no padding.
    """

    @abc.abstractmethod
    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        """Transform one sample dict and return a new dict."""

    @abc.abstractmethod
    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        """Return the features, the statistics and the indicators of the transformed samples.

        ``features`` and ``indicators`` need every key that ``__call__`` returns. ``stats`` may lack any
        feature. Return what the step does not affect unchanged. Statistics that no longer describe the values
        have to be updated, see ``map_stats``, or removed.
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
            name: torch.as_tensor(value, dtype=torch.float64)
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


def _marker(dtype: str, *shape: int) -> dict[str, Any]:
    """The description of a pad marker in the schema."""
    return {"dtype": dtype, "shape": shape, "names": None}


def _dim_names(feature: dict[str, Any]) -> list[str | None] | None:
    """One name per value of a vector feature. Grouped names such as ``{"motors": [...]}`` are flattened."""
    names = feature.get("names")
    if isinstance(names, dict) and all(isinstance(group, list) for group in names.values()):
        names = [name for group in names.values() for name in group]
    return names if isinstance(names, list) and len(names) == feature["shape"][-1] else None


@DatasetTransformStep.register_subclass("rename_features")
@dataclass
class RenameFeaturesTransformStep(DatasetTransformStep):
    """Rename features according to ``rename_map``."""

    rename_map: dict[str, str]

    def _rename(self, mapping: dict[str, Any]) -> dict[str, Any]:
        renamed = {}
        for key, value in mapping.items():
            feature = PAD_PREFIX_RE.sub("", key)
            prefix = key.removesuffix(feature)
            renamed[prefix + self.rename_map.get(feature, feature)] = value
        if len(renamed) != len(mapping):
            raise ValueError(f"{self.rename_map} gives several features the same key.")
        return renamed

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return self._rename(item)

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        if unknown := set(self.rename_map) - features.keys():
            raise ValueError(f"Unknown features {sorted(unknown)}.")
        return self._rename(features), self._rename(stats), self._rename(indicators)


@DatasetTransformStep.register_subclass("select_features")
@dataclass
class SelectFeaturesTransformStep(DatasetTransformStep):
    """Keep the listed features and drop all others.

    Only the default features (``timestamp``, ``frame_index``, ``episode_index``, ``index`` and ``task_index``)
    are kept without being listed, unless ``keep_default_features`` is false. List everything else that the
    policy reads, such as ``task`` and the language columns.
    """

    keys: list[str]
    keep_default_features: bool = True

    def _select(self, mapping: dict[str, Any]) -> dict[str, Any]:
        kept = (*self.keys, *DEFAULT_FEATURES) if self.keep_default_features else self.keys
        return {key: value for key, value in mapping.items() if PAD_PREFIX_RE.sub("", key) in kept}

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return self._select(item)

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        if unknown := set(self.keys) - features.keys():
            raise ValueError(f"Unknown features {sorted(unknown)}.")
        return self._select(features), self._select(stats), self._select(indicators)


@DatasetTransformStep.register_subclass("remove_features")
@dataclass
class RemoveFeaturesTransformStep(DatasetTransformStep):
    """Remove the listed features and keep all others."""

    keys: list[str]

    def _remove(self, mapping: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in mapping.items() if PAD_PREFIX_RE.sub("", key) not in self.keys}

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return self._remove(item)

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        if unknown := set(self.keys) - features.keys():
            raise ValueError(f"Unknown features {sorted(unknown)}.")
        return self._remove(features), self._remove(stats), self._remove(indicators)


@DatasetTransformStep.register_subclass("select_vector_dims")
@dataclass
class SelectVectorDimsTransformStep(DatasetTransformStep):
    """Keep the dimensions ``indices`` of vector features, in the given order.

    All ``keys`` get the same ``indices``. Use one step for each group of features with other ``indices``.
    """

    keys: list[str]
    indices: list[int]

    def _select(self, value: torch.Tensor) -> torch.Tensor:
        return value[..., self.indices]

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        markers = [f"{PAD_DIM}.{key}" for key in self.keys if f"{PAD_DIM}.{key}" in item]
        return {**item, **{key: self._select(item[key]) for key in (*self.keys, *markers)}}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        features, indicators = dict(features), dict(indicators)
        for key in self.keys:
            names = _dim_names(features[key])
            features[key] = {
                **features[key],
                "shape": (*features[key]["shape"][:-1], len(self.indices)),
                "names": names and [names[i] for i in self.indices],
            }
            if f"{PAD_DIM}.{key}" in indicators:
                indicators[f"{PAD_DIM}.{key}"] = _marker("bool", len(self.indices))
        return features, map_stats(stats, self.keys, self._select), indicators


@DatasetTransformStep.register_subclass("concat_vectors")
@dataclass
class ConcatVectorsTransformStep(DatasetTransformStep):
    """Concatenate vector features along their last dimension into ``output_key``.

    The output only has statistics when all inputs have them, and ``pad.dim.{output_key}`` when one is padded.
    Inputs with a time window need the same offsets in ``DatasetConfig.delta_indices``. Equal shapes do not
    imply equal time steps.
    """

    keys: list[str]
    output_key: str

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        time_pads = [item.pop(f"{PAD_TIME}.{key}") for key in self.keys if f"{PAD_TIME}.{key}" in item]
        if any(f"{kind}.{key}" in item for kind in (PAD_DIM, PAD_KEY) for key in self.keys):
            item[f"{PAD_DIM}.{self.output_key}"] = torch.cat(
                [
                    item.pop(f"{PAD_DIM}.{key}", torch.zeros(item[key].shape[-1], dtype=torch.bool))
                    | item.pop(f"{PAD_KEY}.{key}", False)
                    for key in self.keys
                ]
            )
        item[self.output_key] = torch.cat([item.pop(key) for key in self.keys], dim=-1)
        if time_pads:
            item[f"{PAD_TIME}.{self.output_key}"] = torch.stack(time_pads).any(dim=0)
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        features, stats, indicators = dict(features), dict(stats), dict(indicators)
        parts = [features.pop(key) for key in self.keys]
        if self.output_key in features:
            raise ValueError(f"The dataset already has a feature {self.output_key!r}.")
        names = [name for part in parts for name in _dim_names(part) or [None] * part["shape"][-1]]
        dtypes = [part["dtype"] for part in parts]
        features[self.output_key] = {
            # `torch.cat` returns floats when any input is a float.
            "dtype": next((dtype for dtype in dtypes if dtype.startswith("float")), dtypes[0]),
            "shape": (*parts[0]["shape"][:-1], len(names)),
            "names": names if any(names) else None,
        }
        time_pads = [
            indicators.pop(f"{PAD_TIME}.{key}") for key in self.keys if f"{PAD_TIME}.{key}" in indicators
        ]
        if time_pads:
            indicators[f"{PAD_TIME}.{self.output_key}"] = time_pads[0]
        dim_pads = [
            indicators.pop(f"{kind}.{key}")
            for kind in (PAD_DIM, PAD_KEY)
            for key in self.keys
            if f"{kind}.{key}" in indicators
        ]
        if dim_pads:
            indicators[f"{PAD_DIM}.{self.output_key}"] = _marker("bool", len(names))

        missing = [key for key in self.keys if key not in stats]
        part_stats = [stats.pop(key) for key in self.keys if key in stats]
        if not missing:
            merged = {
                name: np.concatenate([part[name] for part in part_stats], axis=-1)
                for name in part_stats[0]
                if name != "count" and all(name in part for part in part_stats)
            }
            if "count" in part_stats[0]:
                merged["count"] = part_stats[0]["count"]
            stats[self.output_key] = merged
        elif part_stats:
            logger.warning(
                f"{missing} have no statistics, so {self.output_key!r} has none and will not be normalized."
            )
        return features, stats, indicators


@DatasetTransformStep.register_subclass("rescale_vectors")
@dataclass
class RescaleVectorsTransformStep(DatasetTransformStep):
    """Map values to ``value * scale + offset``, for all dimensions or for ``indices``.

    It converts between units and conventions, for example degrees to radians, or a gripper where 1 means open
    to one where 1 means closed (``scale=-1, offset=1``). Integers and booleans become float32.
    """

    keys: list[str]
    scale: float = 1.0
    offset: float = 0.0
    indices: list[int] | None = None

    def _rescale(self, value: torch.Tensor) -> torch.Tensor:
        dims: slice | list[int] = slice(None) if self.indices is None else self.indices
        value = value * 1.0  # a copy, with integers and booleans as float32
        value[..., dims] = value[..., dims] * self.scale + self.offset
        return value

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {**item, **{key: self._rescale(item[key]) for key in self.keys}}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        features = dict(features)
        for key in self.keys:
            if not features[key]["dtype"].startswith("float"):
                features[key] = {**features[key], "dtype": "float32"}
        return features, map_stats(stats, self.keys, self._rescale), indicators


@DatasetTransformStep.register_subclass("resize_images")
@dataclass
class ResizeImagesTransformStep(DatasetTransformStep):
    """Resize cameras to ``size`` = (height, width).

    The policy or its processor has to resize the images at deployment. Use ``pad_images`` after this step.
    """

    keys: list[str]
    size: tuple[int, int]
    interpolation: Literal["nearest", "bilinear", "bicubic"] = "bilinear"

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        size, mode = list(self.size), InterpolationMode(self.interpolation)
        return {**item, **{key: F.resize(item[key], size, interpolation=mode) for key in self.keys}}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        if padded := [key for key in self.keys if f"{PAD_SIZE}.{key}" in indicators]:
            raise ValueError(f"Resize {padded} before `pad_images`, which marks the size of the image.")
        features = dict(features)
        for key in self.keys:
            names, shape = features[key].get("names"), features[key]["shape"]
            channels_first = names and names[0] in ("channel", "channels")
            shape = (shape[0], *self.size) if channels_first else (*self.size, shape[2])
            features[key] = {**features[key], "shape": shape}
        return features, stats, indicators


@DatasetTransformStep.register_subclass("use_imagenet_stats")
@dataclass
class UseImagenetStatsTransformStep(DatasetTransformStep):
    """Normalize every RGB camera with the ImageNet mean and std. The samples are unchanged."""

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        imagenet = {name: torch.tensor(value, dtype=torch.float32) for name, value in IMAGENET_STATS.items()}
        rgb_keys = [
            key
            for key, ft in features.items()
            if ft["dtype"] in ("video", "image") and 3 in (ft["shape"][0], ft["shape"][-1])
        ]
        stats = {**stats, **{key: {**stats.get(key, {}), **imagenet} for key in rgb_keys}}
        return features, stats, indicators


@DatasetTransformStep.register_subclass("fill_missing_feature_like")
@dataclass
class FillMissingFeatureLikeTransformStep(DatasetTransformStep):
    """Add the feature ``key`` as zeros in the format of the feature ``like``, unless the dataset has it.

    The format includes the time window. ``pad.key.{key}`` is true when the feature was added.
    """

    key: str
    like: str

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        if self.key not in item:
            item[self.key] = torch.zeros_like(item[self.like])
            item[f"{PAD_KEY}.{self.key}"] = torch.tensor(True)
            if f"{PAD_TIME}.{self.like}" in item:
                item[f"{PAD_TIME}.{self.key}"] = torch.zeros_like(item[f"{PAD_TIME}.{self.like}"])
        item.setdefault(f"{PAD_KEY}.{self.key}", torch.tensor(False))
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        features, stats, indicators = dict(features), dict(stats), dict(indicators)
        if self.key not in features:
            like = features[self.like]
            # The names of a camera are its axes, but those of a vector only describe the values of `like`.
            names = like.get("names") if like["dtype"] in ("image", "video") else None
            features[self.key] = {**like, "names": names}
            if self.like in stats:
                stats[self.key] = {
                    name: np.full(np.shape(value), NEUTRAL_STATS[name])
                    for name, value in stats[self.like].items()
                    if name in NEUTRAL_STATS
                }
            if f"{PAD_TIME}.{self.like}" in indicators:
                indicators[f"{PAD_TIME}.{self.key}"] = indicators[f"{PAD_TIME}.{self.like}"]
        indicators[f"{PAD_KEY}.{self.key}"] = _marker("bool")
        return features, stats, indicators


@DatasetTransformStep.register_subclass("fill_missing_feature_with_shape")
@dataclass
class FillMissingFeatureWithShapeTransformStep(DatasetTransformStep):
    """Add the feature ``key`` as zeros of ``shape``, unless the dataset has it.

    ``time_steps`` is the length of its time window in the datasets that have it. With ``dtype="language"``, it
    is a language column without messages. Use ``fill_missing_feature_like`` for a camera. ``pad.key.{key}`` is
    true when the feature was added.
    """

    key: str
    shape: tuple[int, ...]
    dtype: str = "float32"
    time_steps: int | None = None

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        if self.key not in item:
            window = () if self.time_steps is None else (self.time_steps,)
            if self.dtype == "language":
                item[self.key] = []
            else:
                # Parquet datasets return all integers as int64 and all floats as float32.
                item[self.key] = torch.tensor(np.zeros((*window, *self.shape), self.dtype).tolist())
            item[f"{PAD_KEY}.{self.key}"] = torch.tensor(True)
            if window:
                item[f"{PAD_TIME}.{self.key}"] = torch.zeros(window, dtype=torch.bool)
        item.setdefault(f"{PAD_KEY}.{self.key}", torch.tensor(False))
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        features, stats, indicators = dict(features), dict(stats), dict(indicators)
        if self.key not in features:
            features[self.key] = {"dtype": self.dtype, "shape": self.shape, "names": None}
            if self.dtype != "language":
                stats[self.key] = {name: np.full(self.shape, value) for name, value in NEUTRAL_STATS.items()}
            if self.time_steps is not None:
                indicators[f"{PAD_TIME}.{self.key}"] = _marker("bool", self.time_steps)
        indicators[f"{PAD_KEY}.{self.key}"] = _marker("bool")
        return features, stats, indicators


@DatasetTransformStep.register_subclass("pad_vectors")
@dataclass
class PadVectorsTransformStep(DatasetTransformStep):
    """Append zeros to vector features until they have ``size`` dimensions.

    ``pad.dim.{key}`` is true for the dimensions that were added.
    """

    keys: list[str]
    size: int

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        for key in self.keys:
            dim = item[key].shape[-1]
            is_pad = item.get(f"{PAD_DIM}.{key}", torch.zeros(dim, dtype=torch.bool))
            item[key] = torch.nn.functional.pad(item[key], (0, self.size - dim))
            item[f"{PAD_DIM}.{key}"] = torch.nn.functional.pad(is_pad, (0, self.size - dim), value=True)
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        features, stats, indicators = dict(features), dict(stats), dict(indicators)
        for key in self.keys:
            *leading, dim = features[key]["shape"]
            if dim > self.size:
                raise ValueError(f"{key!r} has {dim} dimensions, more than {self.size}.")
            added = self.size - dim
            names = _dim_names(features[key])
            features[key] = {
                **features[key],
                "shape": (*leading, self.size),
                "names": names and names + [None] * added,
            }
            indicators[f"{PAD_DIM}.{key}"] = _marker("bool", self.size)
            if key in stats:
                padding = {name: np.full((*leading, added), value) for name, value in NEUTRAL_STATS.items()}
                stats[key] = {
                    name: np.concatenate([value, padding[name]], axis=-1) if name in padding else value
                    for name, value in stats[key].items()
                }
        return features, stats, indicators


@DatasetTransformStep.register_subclass("pad_images")
@dataclass
class PadImagesTransformStep(DatasetTransformStep):
    """Put cameras in the top left corner of a black image of ``size`` = (height, width).

    ``pad.size.{key}`` is the height and width of the image without the padding.
    """

    keys: list[str]
    size: tuple[int, int]

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        for key in self.keys:
            height, width = item[key].shape[-2:]
            padding = (0, self.size[1] - width, 0, self.size[0] - height)  # left, right, top, bottom
            item[key] = torch.nn.functional.pad(item[key], padding)
            item.setdefault(f"{PAD_SIZE}.{key}", torch.tensor([height, width]))
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        features, indicators = dict(features), dict(indicators)
        for key in self.keys:
            names, shape = features[key].get("names"), features[key]["shape"]
            channels_first = names and names[0] in ("channel", "channels")
            height, width = shape[1:] if channels_first else shape[:2]
            if height > self.size[0] or width > self.size[1]:
                raise ValueError(f"The images of {key!r} are {(height, width)}, larger than {self.size}.")
            shape = (shape[0], *self.size) if channels_first else (*self.size, shape[2])
            features[key] = {**features[key], "shape": shape}
            indicators[f"{PAD_SIZE}.{key}"] = _marker("int64", 2)
        return features, stats, indicators


@DatasetTransformStep.register_subclass("add_pad_markers")
@dataclass
class AddPadMarkersTransformStep(DatasetTransformStep):
    """Add ``markers``, such as ``pad.dim.action``, for features that have no padding.

    A dataset that needs no padding gets the markers of the datasets that it shares a batch with from this step,
    because the samples of a batch need the same keys. The features do not change.
    """

    markers: list[str]

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        for marker in self.markers:
            key = PAD_PREFIX_RE.sub("", marker)
            if marker == f"{PAD_DIM}.{key}":
                item[marker] = torch.zeros(item[key].shape[-1], dtype=torch.bool)
            elif marker == f"{PAD_SIZE}.{key}":
                item[marker] = torch.tensor(item[key].shape[-2:])
            else:
                item[marker] = torch.tensor(False)
        return item

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        indicators = dict(indicators)
        for marker in self.markers:
            key = PAD_PREFIX_RE.sub("", marker)
            if marker == f"{PAD_DIM}.{key}":
                indicators[marker] = _marker("bool", features[key]["shape"][-1])
            elif marker == f"{PAD_SIZE}.{key}":
                indicators[marker] = _marker("int64", 2)
            else:
                indicators[marker] = _marker("bool")
        return features, stats, indicators


def _has_ndim(item: dict[str, Any], key: str, ndim: int) -> bool:
    """Whether ``item[key]`` is a tensor of a feature with ``ndim`` dimensions, not counting a time window."""
    if PAD_PREFIX_RE.match(key) or not isinstance(item[key], torch.Tensor):
        return False
    return item[key].ndim == ndim + (f"{PAD_TIME}.{key}" in item)


@dataclass
class DatasetTransformPipeline:
    """An ordered sequence of transforms, applied as one.

    It holds no information about a dataset, so the same pipeline can serve several datasets.
    """

    steps: Sequence[DatasetTransformStep] = ()

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        """Transform a sample of a dataset."""
        if not self.steps:
            return item
        # Datasets return features of shape (1,) without that dimension. The steps get it back, because they
        # could not tell a window of T scalars from a vector of length T.
        item = {key: value.unsqueeze(-1) if _has_ndim(item, key, 0) else value for key, value in item.items()}
        for step in self.steps:
            item = step(item)
        # `squeeze(-1)` only removes a dimension of size 1.
        return {key: value.squeeze(-1) if _has_ndim(item, key, 1) else value for key, value in item.items()}

    def transform_schema(
        self, features: dict[str, dict], stats: dict[str, dict], indicators: dict[str, dict]
    ) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
        """Return the features, the statistics and the indicators of the transformed samples."""
        for step in self.steps:
            features, stats, indicators = step.transform_schema(features, stats, indicators)
        return features, stats, indicators
