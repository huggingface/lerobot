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

"""The ABC integration on a stand-in for abc_sim, MuJoCo's renderer and the YAM kinematics (MuJoCo and mink)."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from lerobot.sim.integrations.abc import STATE_NAMES, pose_state

TIMESTEP = 0.01


def _rotation(axis, angle):
    """Return the rotation of `angle` radians about `axis` (Rodrigues)."""
    k = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


class FakeWorld:
    """abc_sim's env for one task: grippers read 1 = open, success from the 12th physics tick on."""

    def __init__(self, task, **kwargs):
        self.task, self.kwargs = task, kwargs
        self.model = SimpleNamespace(
            opt=SimpleNamespace(timestep=TIMESTEP),
            vis=SimpleNamespace(quality=SimpleNamespace(offsamples=0)),
            light_castshadow=np.ones(2, dtype=bool),
        )
        self.data = SimpleNamespace()
        self.prompt = "find the boxed food"
        self.resets, self.commands, self.closed = [], [], False

    def forget_arm_state(self):
        pass

    def reset(self, seed=None, randomize=True):
        self.resets.append(seed)
        self.commands = []

    def get_state(self):
        state = np.zeros(14)
        state[[6, 13]] = 1.0
        return state

    def step(self, command, render_obs=False):
        self.commands.append(np.asarray(command).copy())
        if len(self.commands) == 6:
            # A task runtime advancing its instruction mid-episode (multi-drawer search).
            self.prompt = "find the measuring cup"
        success = len(self.commands) >= 12
        return None, float(success), success, False, {"task_success": success}

    def close(self):
        self.closed = True


class Kinematics:
    """Stand-in for MuJoCo FK and mink IK: an arm's position is its first three joints, its rotation fixed."""

    def __init__(self, arm_xml):
        self.arm_xml = arm_xml

    def bounds(self):
        bounds = np.tile([-np.pi, np.pi], (14, 1))
        bounds[[6, 13]] = [0.0, 1.0]
        return bounds

    def forward(self, joints):
        rotation = _rotation([1, 2, 3], 0.3)
        positions = np.stack([joints[0:3], joints[7:10]])
        return pose_state(positions, np.stack([rotation, rotation]), joints[[6, 13]])

    def inverse(self, target, seed):
        knot = seed.copy()
        knot[0:3], knot[7:10], knot[[6, 13]] = target[0:3], target[10:13], target[[9, 19]]
        return knot


class Renderer:
    def __init__(self, model, height, width):
        self.model, self.shape = model, (height, width, 3)

    def update_scene(self, data, camera):
        self.camera = camera

    def render(self):
        return np.full(self.shape, ("top", "left", "right").index(self.camera), np.uint8)

    def close(self):
        pass


@pytest.fixture
def worlds(monkeypatch):
    """Import the integration fresh against stand-ins for abc_sim and MuJoCo; return the worlds it builds."""
    built = []

    def make_env(task, **kwargs):
        built.append(FakeWorld(task, **kwargs))
        return built[-1]

    abc_sim = ModuleType("abc_sim")
    abc_sim.__file__ = "/abc_sim/__init__.py"
    abc_sim.make_env = make_env
    abc_sim.resolve_task = lambda name: SimpleNamespace(env_task=name)
    mujoco = ModuleType("mujoco")
    mujoco.Renderer = Renderer
    mujoco.MjData = lambda model: SimpleNamespace()
    mujoco.mj_copyData = lambda destination, model, source: None
    mujoco.mj_forward = lambda model, data: None
    monkeypatch.setitem(sys.modules, "abc_sim", abc_sim)
    monkeypatch.setitem(sys.modules, "mujoco", mujoco)
    monkeypatch.delitem(sys.modules, "lerobot.sim.integrations.abc", raising=False)
    integration = importlib.import_module("lerobot.sim.integrations.abc")
    monkeypatch.setattr(integration, "YamKinematics", Kinematics)
    return built


def test_abc_state_layout_and_rotation_decoding():
    integration = importlib.import_module("lerobot.sim.integrations.abc")
    left, right = _rotation([1, 2, 3], 0.7), _rotation([-2, 0.5, 1], 2.1)
    state = integration.pose_state(
        np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]), np.stack([left, right]), np.array([0.25, 0.75])
    )
    named = dict(zip(integration.STATE_NAMES, state.tolist(), strict=True))
    assert (
        len(state) == 20
        and named["left_eef.z"] == pytest.approx(0.3)
        and named["right_eef.x"] == pytest.approx(0.4)
    )
    # Rot6D is the first two rotation columns, column-stacked: r10 is row 1 of column 0.
    assert named["left_eef.r10"] == pytest.approx(left[1, 0]) and named["right_eef.r01"] == pytest.approx(
        right[0, 1]
    )
    assert (named["left_gripper.closure"], named["right_gripper.closure"]) == (0.25, 0.75)
    # Decoding keeps the first column's direction and orthonormalizes the second (Gram-Schmidt).
    np.testing.assert_allclose(integration.rot6d_to_matrix(state[13:19].astype(np.float64)), right, atol=1e-6)
    skewed = np.concatenate([2.0 * left[:, 0], left[:, 1] + 0.3 * left[:, 0]])
    np.testing.assert_allclose(integration.rot6d_to_matrix(skewed), left, atol=1e-12)
    with pytest.raises(ValueError, match="independent"):
        integration.rot6d_to_matrix(np.concatenate([left[:, 0], -left[:, 0]]))

    # The suite's budgets, and Ora's start ramp: one period, or longer to reach a far first target.
    assert integration.episode_steps("put_relative") == 3840
    assert integration.episode_steps("sort_lego_blocks") == 11520
    start = np.zeros(14)
    assert integration.start_ramp_duration(start, start, 1 / 30) == 1 / 30
    far = start.copy()
    far[2] = 3.0
    assert integration.start_ramp_duration(start, far, 1 / 30) == pytest.approx(1.875 * 3.0 / 6.0)
    assert (integration.minimum_jerk(0.0), integration.minimum_jerk(0.5), integration.minimum_jerk(1.0)) == (
        0.0,
        0.5,
        1.0,
    )


def test_abc_tasks_run_as_lerobot_vector_envs(worlds):
    from lerobot.envs.configs import AbcEnvConfig
    from lerobot.sim import SimSettings
    from lerobot.sim.local_vector_env import LocalVectorEnv

    with pytest.raises(ValueError, match="Unknown ABC tasks"):
        LocalVectorEnv(SimSettings(**AbcEnvConfig(task="make_coffee").sim_settings()))
    config = AbcEnvConfig(task="multi_drawer_search", observation_height=4, observation_width=6)
    env = LocalVectorEnv(SimSettings(**config.sim_settings()), num_envs=2)
    try:
        descriptor = env.descriptor
        assert descriptor.tasks == {"multi_drawer_search": [0]}
        assert (descriptor.fps, descriptor.control_mode, descriptor.robot_type) == (
            30,
            "eef_pose",
            "bi_yam_follower",
        )
        assert {f.name: f.shape for f in descriptor.features} == {
            **{f"observation.images.{name}": (4, 6, 3) for name in ("top", "left", "right")},
            "observation.state": (20,),
        }
        assert tuple(descriptor.action_feature.names) == STATE_NAMES
        assert env.call("_max_episode_steps") == (11520, 11520)

        obs, info = env.reset(seed=[3, 4])
        assert [world.resets for world in worlds] == [[3], [4]]
        assert info["task"] == ("find the boxed food",) * 2
        # Each camera renders with Ora's settings; sim grippers (1 = open) read as closure 0.
        assert worlds[0].model.vis.quality.offsamples == 2 and not worlds[0].model.light_castshadow.any()
        np.testing.assert_array_equal(obs["observation.images.right"], np.full((2, 4, 6, 3), 2, np.uint8))
        np.testing.assert_allclose(obs["observation.state"][:, [9, 19]], 0.0)

        target = obs["observation.state"].copy()
        target[:, 0] += 0.01
        for _ in range(3):
            obs, reward, terminated, truncated, info = env.step(target)
        world = worlds[0]
        # Three 30 Hz periods are 0.1 s of physics: 4 + 3 + 3 ticks at 0.01 s. Once the target holds, the
        # command is its IK solution, with the gripper sent as the sim's opening (closure 0 = opening 1).
        assert len(world.commands) == 10
        assert world.commands[-1][0] == pytest.approx(0.01)
        assert world.commands[-1][6] == 1.0
        assert info["task"] == ("find the measuring cup",) * 2
        assert not terminated.any() and not info["is_success"].any()

        obs, reward, terminated, truncated, info = env.step(target)
        assert terminated.all() and info["is_success"].all()
        np.testing.assert_allclose(info["metrics"]["task_reward"], 1.0)
        # The period ends at the successful tick, and a finished env is not stepped again.
        env.step(target)
        assert len(world.commands) == 12
    finally:
        env.close()
    assert all(world.closed for world in worlds)
