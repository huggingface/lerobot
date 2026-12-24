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

"""Feature schemas and array checks without torch, shared by envs, policies and servers."""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FeatureSpec:
    """Schema of one named value: shape, dtype, kind (`tensor` or `rgb`), component names, semantics."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    kind: str = "tensor"
    names: tuple[str, ...] = ()
    semantics: str = ""

    def __post_init__(self) -> None:
        """Convert `shape` and `names` to tuples and reject invalid metadata."""
        if not isinstance(self.shape, (list, tuple)):
            raise ValueError(f"Feature {self.name!r}: shape must be a list or tuple of dimensions.")
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "names", tuple(self.names))
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Feature names must be nonempty strings.")
        prefix = f"Feature {self.name!r}"
        if not isinstance(self.semantics, str) or not self.semantics.strip():
            raise ValueError(f"{prefix}: an explicit semantic convention is required.")
        if self.kind not in {"tensor", "rgb"}:
            raise ValueError(f"{prefix}: unsupported modality {self.kind!r}.")
        if len(self.shape) > 4 or any(type(dim) is not int or dim <= 0 for dim in self.shape):
            raise ValueError(f"{prefix}: invalid shape {self.shape!r}.")
        if self.dtype not in {"bool", "uint8", "int32", "int64", "float32", "float64"}:
            raise ValueError(f"{prefix}: unsupported dtype {self.dtype!r}.")
        if self.kind == "rgb" and (len(self.shape) != 3 or self.shape[-1] != 3 or self.dtype != "uint8"):
            raise ValueError(
                f"{prefix}: RGB features need HWC uint8 with three channels, got {self.shape}, {self.dtype}."
            )
        if self.names and (len(self.shape) != 1 or len(self.names) != self.shape[0]):
            raise ValueError(
                f"{prefix}: ordered component names must match a one-dimensional feature, "
                f"got {len(self.names)} names for shape {self.shape}."
            )
        if any(not isinstance(name, str) or not name.strip() for name in self.names):
            raise ValueError(f"{prefix}: component names must be nonempty strings.")
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"{prefix}: component names must be unique.")


def validate_array(value: Any, feature: FeatureSpec, *, leading_shape: tuple[int, ...] = ()) -> None:
    """Raise `ValueError` unless `value` is an array with `feature`'s shape and dtype and finite values.

    `leading_shape` adds dims in front, such as the batch.
    """
    shape = (*leading_shape, *feature.shape)
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype.name != feature.dtype:
        got = f"{value.shape}, {value.dtype}" if isinstance(value, np.ndarray) else type(value).__name__
        raise ValueError(
            f"Feature {feature.name!r} shape/dtype mismatch: expected {shape}, {feature.dtype}; got {got}"
        )
    if value.dtype.kind == "f" and not np.isfinite(value).all():
        raise ValueError(f"Non-finite feature values: {feature.name}")
