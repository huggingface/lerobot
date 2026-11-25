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

"""Tests for the SuperMimic motion-tracking controller.

No robot and no network: a tiny linear ONNX graph stands in for the official
``policy_motion.onnx``, carrying the same inputs, output name and mjlab metadata. These cover
the observation layout, the goal window, joint reordering, the action mapping and the
clip-selection phases.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper  # noqa: E402

from lerobot.controllers.unitree_g1 import supermimic_tracking as smt  # noqa: E402
from lerobot.controllers.unitree_g1.supermimic_motion import (  # noqa: E402
    CSV_JOINT_NAMES,
    GOAL_FRAME_STRIDE,
    NUM_GOAL_FRAMES,
    MotionClips,
    quat_to_rot6d,
)
from lerobot.robots.unitree_g1.g1_utils import NUM_MOTORS, G1_29_JointIndex  # noqa: E402

# A policy joint order that differs from the SDK order, so the slot remapping is exercised.
POLICY_JOINTS = list(CSV_JOINT_NAMES[15:]) + list(CSV_JOINT_NAMES[:15])
OBS_NAMES = [*smt.SENSOR_TERMS, *smt.GOAL_TERMS]
SENSOR_DIM = 3 + 3 + 3 * NUM_MOTORS
GOAL_DIM = NUM_GOAL_FRAMES * (2 * NUM_MOTORS + 6)


def metadata(history: int = 1, **overrides) -> dict[str, str]:
    joints = len(POLICY_JOINTS)
    values = {
        "joint_names": ",".join(POLICY_JOINTS),
        "joint_stiffness": ",".join(f"{40.0 + i:.3f}" for i in range(joints)),
        "joint_damping": ",".join(f"{1.0 + 0.1 * i:.3f}" for i in range(joints)),
        "default_joint_pos": ",".join(f"{0.01 * i:.3f}" for i in range(joints)),
        "action_scale": ",".join(f"{0.2 + 0.01 * i:.3f}" for i in range(joints)),
        "observation_names": ",".join(OBS_NAMES),
        "observation_history_lengths": ",".join([str(history)] * 5 + ["1", "1"]),
        "anchor_body_name": "pelvis",
        "command_names": "motion",
    }
    values.update(overrides)
    return values


def write_policy(path: Path, weights: np.ndarray, meta: dict[str, str]) -> Path:
    """``actions = obs @ weights``, with the motion export's ``obs`` / ``time_step`` inputs."""
    obs_dim = weights.shape[0]
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["obs", "W"], ["actions"]),
            helper.make_node("Identity", ["time_step"], ["time_step_out"]),
        ],
        "policy",
        [
            helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim]),
            helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]),
        ],
        [
            helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, NUM_MOTORS]),
            helper.make_tensor_value_info("time_step_out", TensorProto.FLOAT, [1, 1]),
        ],
        [helper.make_tensor("W", TensorProto.FLOAT, weights.shape, weights.reshape(-1).tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    for key, value in meta.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
    onnx.save(model, path)
    return path


def make_clips(lengths=(12, 60), seed: int = 0) -> MotionClips:
    rng = np.random.default_rng(seed)
    clips = []
    for n in lengths:
        yaw = np.linspace(0.0, 0.5, n)
        clips.append(
            {
                "root_pos": np.column_stack([np.zeros(n), np.zeros(n), np.full(n, 0.78)]).astype(np.float32),
                "root_quat": np.column_stack(
                    [np.cos(yaw / 2), np.zeros(n), np.zeros(n), np.sin(yaw / 2)]
                ).astype(np.float32),
                "joint_pos": rng.normal(scale=0.2, size=(n, NUM_MOTORS)).astype(np.float32),
                "joint_vel": rng.normal(size=(n, NUM_MOTORS)).astype(np.float32),
            }
        )
    return MotionClips(clips, [f"clip{i}" for i in range(len(lengths))])


def make_controller(tmp_path, history: int = 1, weights=None, **kwargs):
    obs_dim = SENSOR_DIM * history + GOAL_DIM
    weights = np.zeros((obs_dim, NUM_MOTORS), np.float32) if weights is None else weights
    path = write_policy(tmp_path / "policy_motion.onnx", weights, metadata(history))
    return smt.SuperMimicController(smt.load_session(path), make_clips(), **kwargs)


def lowstate(q=None, dq=None, quat=(1.0, 0.0, 0.0, 0.0), gyro=(0.1, -0.2, 0.3), keys: int = 0):
    q = np.zeros(NUM_MOTORS) if q is None else q
    dq = np.zeros(NUM_MOTORS) if dq is None else dq
    remote = [0, 0, keys & 0xFF, keys >> 8] + [0] * 36
    return SimpleNamespace(
        motor_state=[SimpleNamespace(q=float(q[i]), dq=float(dq[i])) for i in range(NUM_MOTORS)],
        imu_state=SimpleNamespace(quaternion=list(quat), gyroscope=list(gyro)),
        wireless_remote=remote,
    )


def policy_order(controller, sdk_values: np.ndarray) -> np.ndarray:
    return np.asarray(sdk_values)[controller.slots]


def test_metadata_is_mapped_to_sdk_slots(tmp_path):
    controller = make_controller(tmp_path)
    spec = controller.spec
    assert spec.history_length == 1
    for i, name in enumerate(POLICY_JOINTS):
        slot = G1_29_JointIndex[smt.dds_joint_name(name)].value
        assert controller.kp[slot] == pytest.approx(spec.kp[i])
        assert controller.kd[slot] == pytest.approx(spec.kd[i])
    first = controller.clips.joint_pos[0]
    assert np.allclose(policy_order(controller, controller.default_angles), first)


def test_scalar_action_scale_is_broadcast():
    spec = smt.PolicySpec.from_metadata(metadata(action_scale="0.25"))
    assert spec.action_scale.shape == (NUM_MOTORS,)
    assert np.allclose(spec.action_scale, 0.25)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"observation_names": "base_lin_vel,base_ang_vel,joint_pos,joint_vel,actions,command"}, "proprio"),
        ({"anchor_body_name": "torso_link"}, "anchor"),
        ({"joint_stiffness": "1.0,2.0"}, "kp"),
    ],
)
def test_unsupported_metadata_is_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        smt.PolicySpec.from_metadata(metadata(**overrides))


def test_missing_metadata_is_rejected():
    meta = metadata()
    del meta["joint_stiffness"]
    with pytest.raises(ValueError, match="joint_stiffness"):
        smt.PolicySpec.from_metadata(meta)


def test_observation_layout(tmp_path):
    controller = make_controller(tmp_path, autoplay=True)
    rng = np.random.default_rng(1)
    q, dq = rng.normal(size=NUM_MOTORS), rng.normal(size=NUM_MOTORS)
    obs = controller.build_observation(lowstate(q, dq))
    assert obs.shape == (SENSOR_DIM + GOAL_DIM,)

    spec = controller.spec
    assert np.allclose(obs[0:3], [0.0, 0.0, -1.0])
    assert np.allclose(obs[3:6], [0.1, -0.2, 0.3])
    joint_pos = obs[6 : 6 + NUM_MOTORS]
    assert np.allclose(joint_pos, policy_order(controller, q) - spec.default_joint_pos, atol=1e-6)
    joint_vel = obs[6 + NUM_MOTORS : 6 + 2 * NUM_MOTORS]
    assert np.allclose(joint_vel, policy_order(controller, dq), atol=1e-6)
    assert np.allclose(obs[6 + 2 * NUM_MOTORS : SENSOR_DIM], 0.0)

    frames = np.arange(NUM_GOAL_FRAMES) * GOAL_FRAME_STRIDE
    frames = np.minimum(frames, controller.clips.clip_end[0])
    command = obs[SENSOR_DIM : SENSOR_DIM + NUM_GOAL_FRAMES * 2 * NUM_MOTORS].reshape(NUM_GOAL_FRAMES, -1)
    assert np.allclose(command[:, :NUM_MOTORS], controller.clips.joint_pos[frames])
    assert np.allclose(command[:, NUM_MOTORS:], controller.clips.joint_vel[frames])

    # The clip starts facing the robot (yaw 0), so the first frame's relative orientation is identity.
    anchor = obs[SENSOR_DIM + NUM_GOAL_FRAMES * 2 * NUM_MOTORS :].reshape(NUM_GOAL_FRAMES, 6)
    assert np.allclose(anchor[0], [1, 0, 0, 1, 0, 0], atol=1e-6)
    expected = quat_to_rot6d(controller.clips.root_quat[frames].astype(np.float64))
    assert np.allclose(anchor, expected, atol=1e-6)


def test_reference_heading_is_aligned_to_the_robot(tmp_path):
    controller = make_controller(tmp_path, autoplay=True)
    yaw = np.pi / 2
    quat = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    obs = controller.build_observation(lowstate(quat=quat))
    anchor = obs[SENSOR_DIM + NUM_GOAL_FRAMES * 2 * NUM_MOTORS :].reshape(NUM_GOAL_FRAMES, 6)
    assert np.allclose(anchor[0], [1, 0, 0, 1, 0, 0], atol=1e-6)


def test_history_is_term_major_and_oldest_first(tmp_path):
    controller = make_controller(tmp_path, history=3, autoplay=True)
    for value in (1.0, 2.0, 3.0, 4.0):
        obs = controller.build_observation(lowstate(gyro=(value, 0.0, 0.0)))
    gravity = obs[0:9].reshape(3, 3)
    assert np.allclose(gravity, [[0, 0, -1]] * 3)
    angular = obs[9:18].reshape(3, 3)
    assert np.allclose(angular[:, 0], [2.0, 3.0, 4.0])
    assert obs.shape == (3 * SENSOR_DIM + GOAL_DIM,)


def test_first_history_frame_is_repeated(tmp_path):
    controller = make_controller(tmp_path, history=2, autoplay=True)
    obs = controller.build_observation(lowstate(gyro=(5.0, 0.0, 0.0)))
    assert np.allclose(obs[6:12].reshape(2, 3)[:, 0], [5.0, 5.0])


def test_action_mapping_and_previous_action(tmp_path):
    obs_dim = SENSOR_DIM + GOAL_DIM
    weights = np.zeros((obs_dim, NUM_MOTORS), np.float32)
    weights[2, :] = -np.arange(NUM_MOTORS) * 0.1  # gravity z is -1, so action[i] = 0.1 * i
    controller = make_controller(tmp_path, weights=weights, autoplay=True)
    targets = controller.run_step({}, lowstate())

    spec = controller.spec
    action = np.arange(NUM_MOTORS) * 0.1
    expected = spec.default_joint_pos + spec.action_scale * action
    for i, name in enumerate(POLICY_JOINTS):
        key = f"{G1_29_JointIndex[smt.dds_joint_name(name)].name}.q"
        assert targets[key] == pytest.approx(expected[i], abs=1e-5)

    obs = controller.build_observation(lowstate())
    assert np.allclose(obs[6 + 2 * NUM_MOTORS : SENSOR_DIM], action, atol=1e-5)


def test_hold_until_play_then_track_to_done(tmp_path):
    controller = make_controller(tmp_path)
    assert controller.phase == smt.Phase.HOLD
    controller.run_step({}, lowstate())
    assert controller.frame == 0

    controller.run_step({smt.PLAY_KEY: 1.0}, lowstate())
    assert controller.phase == smt.Phase.TRACK
    first, last = controller.clips.clip_frames(0)
    for _ in range(last - first + 5):
        controller.run_step({smt.PLAY_KEY: 1.0}, lowstate())
    assert controller.phase == smt.Phase.DONE
    assert controller.frame == last
    assert controller.observation_state()[smt.DONE_KEY] == 1.0


def test_hold_goal_is_the_still_first_frame(tmp_path):
    controller = make_controller(tmp_path)
    obs = controller.build_observation(lowstate())
    command = obs[SENSOR_DIM : SENSOR_DIM + NUM_GOAL_FRAMES * 2 * NUM_MOTORS].reshape(NUM_GOAL_FRAMES, -1)
    assert np.allclose(command[:, :NUM_MOTORS], controller.clips.joint_pos[0])
    assert np.allclose(command[:, NUM_MOTORS:], 0.0)


def test_remote_buttons_cycle_clips(tmp_path):
    controller = make_controller(tmp_path)
    controller.run_step({}, lowstate(keys=smt.REMOTE_R1))
    assert controller.clip == 1
    controller.run_step({}, lowstate())
    controller.run_step({}, lowstate(keys=smt.REMOTE_R1))
    assert controller.clip == 0
    controller.run_step({}, lowstate())
    controller.run_step({}, lowstate(keys=smt.REMOTE_L1))
    assert controller.clip == 1
    # L1 is still held from the previous tick, so only START counts as a new press.
    controller.run_step({}, lowstate(keys=smt.REMOTE_L1 | smt.REMOTE_START))
    assert controller.clip == 1
    assert controller.phase == smt.Phase.TRACK


def test_auto_advance_moves_to_the_next_clip(tmp_path):
    controller = make_controller(tmp_path, autoplay=True, auto_advance=True)
    first, last = controller.clips.clip_frames(0)
    for _ in range(last - first + 1):
        controller.run_step({}, lowstate())
    assert controller.clip == 1
    assert controller.phase == smt.Phase.TRACK


def test_obs_width_mismatch_is_rejected(tmp_path):
    weights = np.zeros((SENSOR_DIM + GOAL_DIM + 3, NUM_MOTORS), np.float32)
    path = write_policy(tmp_path / "policy_motion.onnx", weights, metadata())
    with pytest.raises(ValueError, match="observations"):
        smt.SuperMimicController(smt.load_session(path), make_clips())


def test_npz_clips_are_reordered_and_fps_checked(tmp_path):
    n = 20
    rng = np.random.default_rng(2)
    joint_pos = rng.normal(size=(n, NUM_MOTORS)).astype(np.float32)
    clip = {
        "fps": np.array([50.0]),
        "joint_names": np.array(CSV_JOINT_NAMES),
        "joint_pos": joint_pos,
        "joint_vel": np.zeros_like(joint_pos),
        "root_pos_w": np.zeros((n, 3), np.float32),
        "root_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    }
    np.savez(tmp_path / "walk.npz", **clip)
    clips = MotionClips.load(tmp_path, POLICY_JOINTS, fps=50.0)
    order = [CSV_JOINT_NAMES.index(name) for name in POLICY_JOINTS]
    assert clips.names == ["walk"]
    assert np.allclose(clips.joint_pos, joint_pos[:, order])

    with pytest.raises(ValueError, match="fps"):
        MotionClips.load(tmp_path / "walk.npz", POLICY_JOINTS, fps=30.0)


def test_csv_clips_are_resampled(tmp_path):
    n = 31  # 1 s at 30 fps -> 51 frames at 50 fps
    t = np.arange(n) / 30.0
    joints = np.tile(t[:, None], (1, NUM_MOTORS))
    rows = np.column_stack([np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), joints])
    np.savetxt(tmp_path / "ramp.csv", rows, delimiter=",")
    clips = MotionClips.load(tmp_path, CSV_JOINT_NAMES, fps=50.0, csv_fps=30.0)
    assert clips.joint_pos.shape == (51, NUM_MOTORS)
    assert np.allclose(clips.joint_pos[:, 0], np.arange(51) / 50.0, atol=1e-5)
    assert np.allclose(clips.joint_vel, 1.0, atol=1e-4)
    assert np.allclose(clips.root_quat, [1.0, 0.0, 0.0, 0.0])


def test_from_robot_config(tmp_path):
    weights = np.zeros((SENSOR_DIM + GOAL_DIM, NUM_MOTORS), np.float32)
    write_policy(tmp_path / "policy_motion.onnx", weights, metadata())
    motions = tmp_path / "motions"
    motions.mkdir()
    n = 10
    rows = np.column_stack(
        [np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), np.zeros((n, NUM_MOTORS))]
    )
    np.savetxt(motions / "stand.csv", rows, delimiter=",")
    config = SimpleNamespace(
        supermimic=SimpleNamespace(
            policy=str(tmp_path),
            revision=None,
            motions=str(motions),
            csv_fps=30.0,
            start_clip="stand",
            autoplay=False,
            auto_advance=False,
            num_threads=1,
        )
    )
    controller = smt.SuperMimicController.from_robot_config(config)
    assert controller.clip_name == "stand"
    assert len(controller.run_step({}, lowstate())) == NUM_MOTORS
    assert controller.default_base_pose.shape == (7,)
