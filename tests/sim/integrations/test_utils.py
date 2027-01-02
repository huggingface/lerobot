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

"""Tests for shared simulator integration helpers in `lerobot.sim.integrations.utils`."""

import numpy as np
import pytest

from lerobot.sim.integrations import utils as sim_utils
from lerobot.sim.integrations.utils import canonical_observation


@pytest.mark.parametrize(
    "shape",
    [(0, 0, 3), (0, 4, 3), (4, 0, 3), (1, 1, 3), (1, 7, 3), (7, 1, 3), (16, 24, 3), (256, 256, 3)],
)
def test_canonical_observation_flip_matches_numpy_and_returns_fresh_contiguous(
    shape: tuple[int, int, int],
) -> None:
    rng = np.random.default_rng(123)
    image = rng.integers(0, 256, size=shape, dtype=np.uint8)
    expected = np.ascontiguousarray(image[::-1, ::-1])

    out = canonical_observation({"pixels": image}, flip_images=True)["observation.image"]

    assert out.shape == shape
    assert out.dtype == np.uint8
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out, expected)
    if image.size > 0:
        assert not np.shares_memory(out, image)


@pytest.mark.parametrize(
    "layout",
    ["fortran", "row_padded", "chw_transposed", "col_strided", "v_flipped", "already_180", "readonly"],
)
def test_canonical_observation_flip_handles_non_contiguous_and_readonly_layouts(layout: str) -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)

    if layout == "fortran":
        image = np.asfortranarray(base)
    elif layout == "row_padded":
        padded = rng.integers(0, 256, size=(12, 24, 3), dtype=np.uint8)
        padded[:, :16, :] = base
        image = padded[:, :16, :]
    elif layout == "chw_transposed":
        image = np.transpose(base.transpose(2, 0, 1).copy(), (1, 2, 0))
    elif layout == "col_strided":
        wide = rng.integers(0, 256, size=(12, 32, 3), dtype=np.uint8)
        wide[:, ::2, :] = base
        image = wide[:, ::2, :]
    elif layout == "v_flipped":
        image = base[::-1]
    elif layout == "already_180":
        image = base[::-1, ::-1]
    else:
        image = base.copy()
        image.setflags(write=False)

    expected = np.ascontiguousarray(image[::-1, ::-1])
    out = canonical_observation({"pixels": {"cam": image}}, flip_images=True)["observation.images.cam"]

    assert out.shape == base.shape
    assert out.dtype == np.uint8
    assert out.flags.c_contiguous
    if layout != "already_180":
        assert not np.shares_memory(out, image)
    else:
        np.testing.assert_array_equal(out, base)
    np.testing.assert_array_equal(out, expected)


def test_canonical_observation_flip_fallback_without_cv2(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(99)
    image = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    expected = np.ascontiguousarray(image[::-1, ::-1])

    monkeypatch.setattr(sim_utils, "cv2", None)
    out = canonical_observation({"pixels": image}, flip_images=True)["observation.image"]

    assert out.flags.c_contiguous
    assert not np.shares_memory(out, image)
    np.testing.assert_array_equal(out, expected)


def test_canonical_observation_no_flip_contiguous_and_non_contiguous() -> None:
    rng = np.random.default_rng(5)
    c_img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    nc_img = np.asfortranarray(c_img)

    out = canonical_observation({"pixels": {"c": c_img, "nc": nc_img}}, flip_images=False)
    assert out["observation.images.c"] is c_img
    assert out["observation.images.nc"].flags.c_contiguous
    np.testing.assert_array_equal(out["observation.images.nc"], c_img)


def test_canonical_observation_validates_images_and_preserves_state() -> None:
    obs = {
        "pixels": {"front": np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)},
        "agent_pos": np.array([1.0, 2.0], dtype=np.float64),
        "environment_state": np.array([3.0], dtype=np.float64),
        "extra": np.array([4.0], dtype=np.float64),
    }
    out = canonical_observation(obs, flip_images=True)
    assert out["observation.state"].dtype == np.float32
    assert out["observation.environment_state"].dtype == np.float32
    assert out["observation.extra"].dtype == np.float32

    with pytest.raises(ValueError, match="HWC uint8"):
        canonical_observation({"pixels": np.zeros((4, 4), dtype=np.uint8)}, flip_images=True)
    with pytest.raises(ValueError, match="HWC uint8"):
        canonical_observation({"pixels": np.zeros((4, 4, 4), dtype=np.uint8)}, flip_images=True)
    with pytest.raises(ValueError, match="HWC uint8"):
        canonical_observation({"pixels": np.zeros((4, 4, 3), dtype=np.float32)}, flip_images=True)
