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

"""Feature schemas and the validation of values against them."""

from typing import Any

import numpy as np
import pytest

from lerobot.utils.feature_spec import FeatureSpec, validate_array


@pytest.mark.parametrize(
    "value",
    [
        None,
        [1, 2],
        np.zeros((2,), np.float32),
        np.zeros((3, 2), np.float64),
        np.full((3, 2), np.nan, np.float32),
    ],
)
def test_array_validation_checks_batch_dtype_and_finiteness(value):
    feature = FeatureSpec("state", (2,), "float32", semantics="state-v1")
    validate_array(np.zeros((3, 2), np.float32), feature, leading_shape=(3,))
    with pytest.raises(ValueError):
        validate_array(value, feature, leading_shape=(3,))


@pytest.mark.parametrize(
    "invalid",
    [
        {"semantics": ""},
        {"dtype": "float16"},
        {"dtype": "uint8", "kind": "rgb"},
        {"names": ("x", "y", "z")},
    ],
)
def test_an_invalid_feature_is_named_in_its_error(invalid):
    valid = {"name": "observation.state", "shape": (2,), "dtype": "float32", "semantics": "state-v1"}
    with pytest.raises(ValueError, match="'observation.state'"):
        FeatureSpec(**{**valid, **invalid})


@pytest.mark.parametrize(
    "shape",
    ["", b"\x02\x03", bytearray([2, 3]), {2, 3}, frozenset({2, 3}), {2: "rows", 3: "cols"}, {}, None, 2],
)
def test_shape_rejects_unordered_or_non_sequence_metadata(shape: Any) -> None:
    with pytest.raises(ValueError, match="Feature 'observation.state':.*shape"):
        FeatureSpec("observation.state", shape, "float32", semantics="state-v1")


@pytest.mark.parametrize("shape", [(2, 3), [2, 3], (), []])
def test_shape_accepts_ordered_dimensions_and_scalars(shape: tuple[int, ...] | list[int]) -> None:
    feature = FeatureSpec("observation.state", shape, "float32", semantics="state-v1")

    assert feature.shape == tuple(shape)
    validate_array(np.zeros(tuple(shape), dtype=np.float32), feature)
