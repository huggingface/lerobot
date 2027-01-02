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

"""Tests for X-VLA SO(3) / 6D rotation conversion helpers."""

from __future__ import annotations

import numpy as np
import pytest

from lerobot.policies.xvla.utils import mat2quat, quat2axisangle, rotate6d_to_axis_angle


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=q.dtype,
    )


def _axis_angle_to_mat(aa: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(aa))
    if theta == 0.0:
        return np.eye(3, dtype=aa.dtype)
    kx, ky, kz = aa / theta
    k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mat2quat_preserves_dtype_and_reconstructs_all_four_branches(dtype: type) -> None:
    rotations: np.ndarray = np.array(
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # identity (branch 0)
            [[1, 0, 0], [0, -1, 0], [0, 0, -1]],  # 180 deg X (branch 1)
            [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],  # 180 deg Y (branch 2)
            [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],  # 180 deg Z (branch 3)
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],  # 90 deg Z (branch 0)
            [[1, 0, 0], [0, 0, -1], [0, 1, 0]],  # 90 deg X (branch 0)
        ],
        dtype=dtype,
    )

    for r in rotations:
        q = mat2quat(r)
        assert q.shape == (4,)
        assert q.dtype == dtype
        assert q[3] >= 0.0
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-6)
        np.testing.assert_allclose(_quat_to_mat(q), r, atol=1e-5)

    batched = mat2quat(rotations)
    assert batched.shape == (len(rotations), 4)
    assert batched.dtype == dtype
    for i, r in enumerate(rotations):
        np.testing.assert_allclose(_quat_to_mat(batched[i]), r, atol=1e-5)

    empty = mat2quat(np.empty((0, 3, 3), dtype=dtype))
    assert empty.shape == (0, 4)
    assert empty.dtype == dtype

    with pytest.raises(ValueError, match=">=3"):
        mat2quat(np.eye(2, dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quat2axisangle_no_mutation_readonly_and_consistent_dtype(dtype: type) -> None:
    # Out-of-range w must not mutate caller array and must work on read-only arrays.
    q_unclipped: np.ndarray = np.array([0.0, 0.0, 0.0, 1.5], dtype=dtype)
    q_unclipped.setflags(write=False)
    aa_unclipped = quat2axisangle(q_unclipped)
    assert q_unclipped[3] == dtype(1.5)
    assert aa_unclipped.dtype == dtype
    np.testing.assert_array_equal(aa_unclipped, np.zeros(3, dtype=dtype))

    # Identity / negative identity preserve input floating dtype.
    for w in (1.0, -1.0):
        aa_id = quat2axisangle(np.array([0.0, 0.0, 0.0, w], dtype=dtype))
        assert aa_id.dtype == dtype
        np.testing.assert_array_equal(aa_id, np.zeros(3, dtype=dtype))

    # 90 deg around Z in both 1D and batched forms.
    q_90: np.ndarray = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], dtype=dtype)
    aa_90 = quat2axisangle(q_90)
    assert aa_90.dtype == dtype
    np.testing.assert_allclose(aa_90, np.array([0.0, 0.0, np.pi / 2], dtype=dtype), atol=1e-6)

    batched = quat2axisangle(np.stack([q_90, np.array([0.0, 0.0, 0.0, 1.0], dtype=dtype)]))
    assert batched.shape == (2, 3)
    assert batched.dtype == dtype
    np.testing.assert_allclose(batched[0], np.array([0.0, 0.0, np.pi / 2], dtype=dtype), atol=1e-6)
    np.testing.assert_array_equal(batched[1], np.zeros(3, dtype=dtype))

    empty = quat2axisangle(np.empty((0, 4), dtype=dtype))
    assert empty.shape == (0, 3)
    assert empty.dtype == dtype

    with pytest.raises(ValueError, match="4"):
        quat2axisangle(np.zeros((3,), dtype=dtype))
    with pytest.raises(ValueError, match="4"):
        quat2axisangle(np.zeros((2, 3), dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rotate6d_to_axis_angle_accuracy_and_edge_cases(dtype: type) -> None:
    # Empty batch must not raise.
    empty = rotate6d_to_axis_angle(np.empty((0, 6), dtype=dtype))
    assert empty.shape == (0, 3)
    assert empty.dtype == dtype

    # 1D single vector input returns 1D (3,) output.
    aa_90 = rotate6d_to_axis_angle(np.array([0, 1, 0, -1, 0, 0], dtype=dtype))
    assert aa_90.shape == (3,)
    assert aa_90.dtype == dtype
    np.testing.assert_allclose(aa_90, np.array([0.0, 0.0, np.pi / 2], dtype=dtype), atol=1e-5)

    # Identity and 180-degree canonical axes.
    specials: np.ndarray = np.array(
        [
            [1, 0, 0, 0, 1, 0],
            [1, 0, 0, 0, -1, 0],
            [-1, 0, 0, 0, 1, 0],
            [-1, 0, 0, 0, -1, 0],
            [1, 0, 0, 0, 0, 1],
        ],
        dtype=dtype,
    )
    aa_specials = rotate6d_to_axis_angle(specials)
    expected_specials: np.ndarray = np.array(
        [
            [0.0, 0.0, 0.0],
            [np.pi, 0.0, 0.0],
            [0.0, np.pi, 0.0],
            [0.0, 0.0, np.pi],
            [np.pi / 2, 0.0, 0.0],
        ],
        dtype=dtype,
    )
    np.testing.assert_allclose(aa_specials, expected_specials, atol=1e-5)

    # Random rotations across all four branches match exact SO(3) reconstruction and mat2quat+quat2axisangle.
    rng = np.random.default_rng(42)
    r6d: np.ndarray = np.concatenate([rng.normal(size=(512, 3)), rng.normal(size=(512, 3))], axis=-1).astype(
        dtype
    )
    aa = rotate6d_to_axis_angle(r6d)
    assert aa.shape == (512, 3)
    assert aa.dtype == dtype

    a1, a2 = r6d[:, :3], r6d[:, 3:]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + dtype(1e-6))
    b2_o = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2_o / (np.linalg.norm(b2_o, axis=-1, keepdims=True) + dtype(1e-6))
    rmat = np.stack([b1, b2, np.cross(b1, b2, axis=-1)], axis=-1)
    aa_ref = quat2axisangle(mat2quat(rmat))
    np.testing.assert_allclose(aa, aa_ref, atol=2e-4, rtol=2e-4)

    for i in range(64):
        np.testing.assert_allclose(_axis_angle_to_mat(aa[i]), rmat[i], atol=2e-4, rtol=2e-4)

    with pytest.raises(ValueError, match="6"):
        rotate6d_to_axis_angle(np.zeros((4, 5), dtype=dtype))
