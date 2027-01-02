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

"""Unit tests for the RoboMME env wrapper and config.

RoboMME requires Linux + ManiSkill (Vulkan/SAPIEN), so tests that build the
env wrapper stub the ``robomme`` package. The other tests run without it.
"""

import sys
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.envs.configs import RoboMMEEnvConfig
from lerobot.sim import SimConfig, SimSettings
from lerobot.sim.integrations.robomme import RoboMMEGymEnv, canonical_observation, env_fns


@pytest.fixture
def robomme_stub(monkeypatch):
    """Register a minimal stub for the ``robomme`` package, which the env wrapper imports when built."""
    stub = ModuleType("robomme")
    wrapper_stub = ModuleType("robomme.env_record_wrapper")

    class FakeBuilder:
        def __init__(self, **kwargs):
            pass

        def make_env_for_episode(self, episode_idx: int, max_steps: int):
            env = MagicMock()
            obs = {
                "front_rgb_list": [np.zeros((256, 256, 3), dtype=np.uint8)],
                "wrist_rgb_list": [np.zeros((256, 256, 3), dtype=np.uint8)],
                "joint_state_list": [np.zeros(7, dtype=np.float32)],
                "gripper_state_list": [np.zeros(2, dtype=np.float32)],
            }
            env.reset.return_value = (
                obs,
                {"status": "ongoing", "task_goal": ["pick the cube", "pick the blue cube"]},
            )
            env.step.return_value = (obs, 0.0, False, False, {"status": "ongoing", "task_goal": ""})
            return env

    wrapper_stub.BenchmarkEnvBuilder = FakeBuilder
    stub.env_record_wrapper = wrapper_stub
    monkeypatch.setitem(sys.modules, "robomme", stub)
    monkeypatch.setitem(sys.modules, "robomme.env_record_wrapper", wrapper_stub)


# ---------------------------------------------------------------------------
# Config tests (no sim required)
# ---------------------------------------------------------------------------


def test_robomme_env_config_defaults():
    cfg = RoboMMEEnvConfig()
    assert cfg.task == "PickXtimes"
    assert cfg.fps == 10
    assert cfg.episode_length == 300
    assert cfg.action_space == "joint_angle"
    assert cfg.dataset_split == "test"
    assert cfg.task_ids is None


def test_robomme_env_config_type():
    assert RoboMMEEnvConfig().type == "robomme"


def test_robomme_rejects_duplicate_camera_names():
    with pytest.raises(ValueError, match="camera names must be distinct"):
        RoboMMEEnvConfig(front_camera_name="camera", wrist_camera_name="camera")


def test_robomme_settings_name_the_cameras_and_action_space():
    kwargs = RoboMMEEnvConfig(front_camera_name="image", wrist_camera_name="wrist_image").sim_settings()[
        "kwargs"
    ]
    assert (kwargs["front_camera_name"], kwargs["wrist_camera_name"]) == ("image", "wrist_image")


@pytest.mark.parametrize(
    ("action_space", "control_mode", "names"), [("joint_angle", "position", 8), ("ee_pose", "eef_pose", 0)]
)
def test_robomme_settings_follow_the_action_space(action_space, control_mode, names):
    config = RoboMMEEnvConfig(action_space=action_space)
    sim = SimConfig.resolve(SimSettings(**config.sim_settings()), config.task)
    assert sim.control_mode == control_mode and len(sim.action_names) == names


# ---------------------------------------------------------------------------
# Env wrapper (stubbed sim)
# ---------------------------------------------------------------------------


def test_reset_exposes_episode_task_description(robomme_stub):
    env = RoboMMEGymEnv(task="PickXtimes")
    env.reset()

    assert env.task == "PickXtimes"
    assert env.task_description == "pick the cube"


def test_close_releases_underlying_simulator(robomme_stub):
    env = RoboMMEGymEnv(task="PickXtimes")
    env.reset()
    simulator = env._env
    env.close()

    simulator.close.assert_called_once_with()
    assert env._env is None
    assert env._last_raw_obs is None


def test_reset_closes_previous_simulator(robomme_stub):
    env = RoboMMEGymEnv(task="PickXtimes")
    env.reset()
    first_simulator = env._env
    env.reset()

    first_simulator.close.assert_called_once_with()
    assert env._env is not first_simulator


# ---------------------------------------------------------------------------
# Obs conversion (pure Python, no sim)
# ---------------------------------------------------------------------------


def test_convert_obs_list_format():
    """_convert_obs takes the last element from list-format obs fields and
    emits a nested ``pixels`` dict using policy-aligned camera names plus ``agent_pos``.

    The nested layout is required so the integration's ``canonical_observation()``
    maps each camera to ``observation.images.<cam>``.
    """
    env = RoboMMEGymEnv.__new__(RoboMMEGymEnv)

    front = np.full((256, 256, 3), 42, dtype=np.uint8)
    wrist = np.full((256, 256, 3), 7, dtype=np.uint8)
    joints = np.arange(7, dtype=np.float32)
    gripper = np.array([0.5, 0.5], dtype=np.float32)

    obs_raw = {
        "front_rgb_list": [np.zeros_like(front), front],
        "wrist_rgb_list": [np.zeros_like(wrist), wrist],
        "joint_state_list": [np.zeros(7, dtype=np.float32), joints],
        "gripper_state_list": [np.zeros(2, dtype=np.float32), gripper],
    }

    result = env._convert_obs(obs_raw)
    np.testing.assert_array_equal(result["pixels"]["camera1"], front)
    np.testing.assert_array_equal(result["pixels"]["camera2"], wrist)
    assert result["agent_pos"].shape == (8,)
    np.testing.assert_array_almost_equal(result["agent_pos"][:7], joints)
    assert result["agent_pos"][7] == gripper[0]

    canonical = canonical_observation(result)
    assert set(canonical) == {"observation.images.camera1", "observation.images.camera2", "observation.state"}


def test_convert_obs_array_format():
    """_convert_obs also handles non-list (direct array) obs."""
    env = RoboMMEGymEnv.__new__(RoboMMEGymEnv)

    front = np.zeros((256, 256, 3), dtype=np.uint8)
    obs_raw = {
        "front_rgb_list": front,
        "wrist_rgb_list": front,
        "joint_state_list": np.zeros(7, dtype=np.float32),
        "gripper_state_list": np.zeros(2, dtype=np.float32),
    }
    result = env._convert_obs(obs_raw)
    assert result["pixels"]["camera1"].shape == (256, 256, 3)
    assert result["pixels"]["camera2"].shape == (256, 256, 3)
    assert result["agent_pos"].shape == (8,)


# ---------------------------------------------------------------------------
# env_fns (factories only, no sim)
# ---------------------------------------------------------------------------


def test_robomme_env_fns_returns_correct_structure():
    """Single task -> {task_name: {task_id: [factory, ...]}} with one entry per task_id."""
    result = env_fns(task="PickXtimes", n_envs=2, task_ids=[0, 1])

    assert list(result) == ["PickXtimes"] and list(result["PickXtimes"]) == [0, 1]
    assert all(len(factories) == 2 for factories in result["PickXtimes"].values())


def test_robomme_env_fns_multi_task():
    """Comma-separated task list produces one suite per task."""
    result = env_fns(task="PickXtimes,BinFill,StopCube", n_envs=1)

    assert set(result.keys()) == {"PickXtimes", "BinFill", "StopCube"}


def test_step_before_reset_or_after_close_raises_runtime_error(robomme_stub):
    env = RoboMMEGymEnv(task="PickXtimes")
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(8, dtype=np.float32))

    env.reset()
    env.close()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(8, dtype=np.float32))


def test_reset_failure_closes_newly_created_simulator(monkeypatch):
    import sys

    class FailingResetBuilder:
        def __init__(self, **kwargs):
            self.created = []

        def make_env_for_episode(self, episode_idx: int, max_steps: int):
            sim = MagicMock()
            sim.reset.side_effect = RuntimeError("sapien reset failed")
            self.created.append(sim)
            return sim

    stub = ModuleType("robomme")
    wstub = ModuleType("robomme.env_record_wrapper")
    builder = FailingResetBuilder()
    wstub.BenchmarkEnvBuilder = lambda **kw: builder
    stub.env_record_wrapper = wstub
    monkeypatch.setitem(sys.modules, "robomme", stub)
    monkeypatch.setitem(sys.modules, "robomme.env_record_wrapper", wstub)

    env = RoboMMEGymEnv(task="PickXtimes")
    with pytest.raises(RuntimeError, match="sapien reset failed"):
        env.reset()
    assert len(builder.created) == 1
    builder.created[0].close.assert_called_once_with()
    assert env._env is None


def test_render_handles_empty_front_rgb_list():
    env = RoboMMEGymEnv.__new__(RoboMMEGymEnv)
    env._last_raw_obs = {"front_rgb_list": []}
    frame = env.render()
    assert frame.shape == (256, 256, 3)
    assert frame.dtype == np.uint8
    assert np.all(frame == 0)


@pytest.mark.parametrize("bad_n_envs", [0, -1, True, False])
def test_env_fns_rejects_invalid_n_envs_and_empty_task(bad_n_envs):
    with pytest.raises(ValueError, match="n_envs"):
        env_fns(task="PickXtimes", n_envs=bad_n_envs)

    with pytest.raises(ValueError, match="task"):
        env_fns(task="   ", n_envs=1)
    with pytest.raises(ValueError, match="task_ids"):
        env_fns(task="PickXtimes", n_envs=1, task_ids=[])
    with pytest.raises(ValueError, match="episode_length"):
        env_fns(task="PickXtimes", n_envs=1, episode_length=0)
