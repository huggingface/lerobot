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


"""Tests for ``lerobot.model.kinematics.RobotKinematics``.

Uses the SO-101 URDF from the ``lerobot/robot-urdfs`` Hub dataset.
"""

import os

import numpy as np
import pytest

pytest.importorskip("placo")
huggingface_hub = pytest.importorskip("huggingface_hub")
from lerobot.model.kinematics import RobotKinematics  # noqa: E402
from lerobot.utils.constants import ROBOT_URDFS_REPO_ID  # noqa: E402

SO101_URDF = "so101/so101_new_calib.urdf"
SO101_FRAME = "gripper_frame_link"
SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SO101_SEED_DEG = np.array([0.0, -30.0, 20.0, 60.0, 0.0])

# A reachable target (the tip pose of another joint configuration), about 150 mm from the seed.
SO101_TARGET_DEG = np.array([30.0, -10.0, 0.0, 50.0, 0.0])
MAX_JOINT_STEP_DEG = 5.0


@pytest.fixture(scope="module")
def so101_urdf_path() -> str:
    repo_path = huggingface_hub.snapshot_download(
        ROBOT_URDFS_REPO_ID,
        repo_type="dataset",
        allow_patterns=[SO101_URDF, "so101/assets/*.stl"],
    )
    return os.path.join(repo_path, SO101_URDF)


def _so101(urdf_path: str, max_joint_step_deg: float | None = None) -> RobotKinematics:
    return RobotKinematics(
        urdf_path=urdf_path,
        target_frame_name=SO101_FRAME,
        joint_names=SO101_JOINTS,
        max_joint_step_deg=max_joint_step_deg,
    )


def test_max_joint_step_limits_each_call(so101_urdf_path: str):
    """With max_joint_step_deg set, no joint moves more than that in one inverse_kinematics call."""
    free, limited = _so101(so101_urdf_path), _so101(so101_urdf_path, MAX_JOINT_STEP_DEG)
    target = free.forward_kinematics(SO101_TARGET_DEG)

    q_free = free.inverse_kinematics(SO101_SEED_DEG, target)
    assert np.abs(q_free - SO101_SEED_DEG).max() > 2 * MAX_JOINT_STEP_DEG, (
        "target too close to test the limit"
    )

    q_limited = limited.inverse_kinematics(SO101_SEED_DEG, target)
    max_step = float(np.abs(q_limited - SO101_SEED_DEG).max())
    assert max_step <= MAX_JOINT_STEP_DEG + 1e-6, f"a joint moved {max_step:.3f} deg (> {MAX_JOINT_STEP_DEG})"


def test_max_joint_step_reaches_target_over_calls(so101_urdf_path: str):
    """The limit spreads the motion over several calls; it does not stop the arm short of the target."""
    limited = _so101(so101_urdf_path, MAX_JOINT_STEP_DEG)
    target = limited.forward_kinematics(SO101_TARGET_DEG)

    q = SO101_SEED_DEG.copy()
    for _ in range(20):
        q = limited.inverse_kinematics(q, target)

    pos_err_mm = float(np.linalg.norm(limited.forward_kinematics(q)[:3, 3] - target[:3, 3]) * 1000.0)
    assert pos_err_mm < 1.0, f"position error after 20 calls is {pos_err_mm:.2f} mm (>1 mm)"


@pytest.mark.parametrize("max_joint_step_deg", [0.0, -1.0, float("nan"), float("inf")])
def test_max_joint_step_must_be_finite_and_positive(so101_urdf_path: str, max_joint_step_deg: float):
    """Non-finite or non-positive values are rejected."""
    with pytest.raises(ValueError, match="max_joint_step_deg"):
        _so101(so101_urdf_path, max_joint_step_deg)


def test_max_joint_step_with_zero_iters_returns_seed(so101_urdf_path: str):
    """With the limit and max_iters=0, inverse_kinematics runs no solver step and returns the seed."""
    limited = _so101(so101_urdf_path, MAX_JOINT_STEP_DEG)
    target = limited.forward_kinematics(SO101_TARGET_DEG)

    q = limited.inverse_kinematics(SO101_SEED_DEG, target, max_iters=0)
    np.testing.assert_allclose(q, SO101_SEED_DEG, atol=1e-9)
