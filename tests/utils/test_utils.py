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
"""Tests for general utilities in `lerobot.utils.utils`."""

import math

import pytest

from lerobot.utils.utils import format_big_number


@pytest.mark.parametrize(
    ("num", "precision", "expected"),
    [
        (0, 0, "0"),
        (999, 0, "999"),
        (1_000, 0, "1K"),
        (1_500, 1, "1.5K"),
        (1_000_000, 0, "1M"),
        (2_500_000_000, 1, "2.5B"),
        (3_000_000_000_000, 0, "3T"),
        (4_000_000_000_000_000, 0, "4Q"),
        (-1_250, 2, "-1.25K"),
    ],
)
def test_format_big_number_standard_ranges(num, precision, expected):
    result = format_big_number(num, precision=precision)
    assert isinstance(result, str)
    assert result == expected


@pytest.mark.parametrize(
    ("num", "precision", "expected"),
    [
        (1e18, 0, "1000Q"),
        (2.5e18, 1, "2500.0Q"),
        (-1e18, 0, "-1000Q"),
    ],
)
def test_format_big_number_exceeds_largest_suffix(num, precision, expected):
    result = format_big_number(num, precision=precision)
    assert isinstance(result, str)
    assert result == expected


@pytest.mark.parametrize(
    ("num", "expected"),
    [
        (math.inf, "inf"),
        (-math.inf, "-inf"),
        (math.nan, "nan"),
    ],
)
def test_format_big_number_non_finite(num, expected):
    result = format_big_number(num)
    assert isinstance(result, str)
    assert result == expected
