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

"""The RoboWild integration on a stand-in for RoboWild's Isaac Lab env: Isaac Sim needs an RTX GPU."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

CAMERAS = ("mid_cam", "wrist_cam_fl", "wrist_cam_fr")
ARM_LEFT = [f"fl_joint{i}" for i in range(1, 7)]
ARM_RIGHT = [f"fr_joint{i}" for i in range(1, 7)]
JOINTS = [*ARM_LEFT, "fl_joint7", "fl_joint8", *ARM_RIGHT, "fr_joint7", "fr_joint8"]


class JointPositionAction:
    def __init__(self, joint_names, num_envs, scale=1.0, offset=0.0):
        self._joint_names = joint_names
        self._joint_ids = [JOINTS.index(name) for name in joint_names]
        self._scale = torch.tensor(scale)
        self._offset = torch.tensor(offset)
        self.action_dim = len(joint_names)
        self.processed_actions = torch.zeros(num_envs, self.action_dim)


class GripperClosureAction:
    """Closure 0 drives both fingers to 0.04 m, closure 1 to 0."""

    def __init__(self, joint_names, num_envs):
        self._joint_ids = [JOINTS.index(name) for name in joint_names]
        self._open_command = torch.tensor([0.04, 0.04])
        self._close_command = torch.zeros(2)
        self.action_dim = 1
        self.num_envs = num_envs

    def hold_command(self):
        return torch.full((self.num_envs, 1), 0.25)


class PlanarBasePoseAction:
    action_dim = 3

    def __init__(self, num_envs):
        self.odometry_pose = torch.tensor([[0.5, -0.5, 0.1]]).repeat(num_envs, 1)


class Scene(dict):
    """Isaac Lab's ``InteractiveScene``: assets by name, plus the stage attributes RoboWild reads."""

    stage = None
    env_prim_paths = ()


class FakeWorld:
    """RoboWild's ``ManipulationTaskEnv`` for an ALOHA, with a scripted evaluator.

    Env 0 succeeds from its second step on; env 1 succeeds at its third step only, then at its last.
    """

    def __init__(self, cfg):
        n = self.num_envs = cfg.num_envs
        self.cfg = cfg
        self.device = "cpu"
        self.instruction = "Throw the paper coffee cup into the trash bin"
        terms = {
            "arm_action_left": JointPositionAction(ARM_LEFT, n),
            "gripper_action_left": GripperClosureAction(["fl_joint7", "fl_joint8"], n),
            "arm_action_right": JointPositionAction(ARM_RIGHT, n),
            "gripper_action_right": GripperClosureAction(["fr_joint7", "fr_joint8"], n),
            "base_action": PlanarBasePoseAction(n),
        }
        self.action_manager = SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__)
        self.observation_manager = SimpleNamespace(active_terms={"rgb_camera": list(CAMERAS)})
        joint_pos = torch.arange(len(JOINTS), dtype=torch.float32).repeat(n, 1)
        joint_pos[:, [6, 7, 14, 15]] = 0.01  # fingers three quarters closed
        robot = SimpleNamespace(
            joint_names=JOINTS, data=SimpleNamespace(joint_pos=joint_pos, joint_pos_target=joint_pos.clone())
        )
        self.scene = Scene(
            robot=robot,
            **{name: SimpleNamespace(cfg=SimpleNamespace(height=8, width=12)) for name in CAMERAS},
        )
        self.sim = SimpleNamespace(render=lambda: None)
        self.resets, self.actions, self.active, self.evaluated = [], [], [], []
        self.steps = torch.zeros(n, dtype=torch.long)
        self.closed = False

    def _obs(self):
        return {
            "rgb_camera": {
                name: torch.full((self.num_envs, 8, 12, 4), 7, dtype=torch.uint8) for name in CAMERAS
            }
        }

    def reset(self, seed=None, env_ids=None):
        self.resets.append((seed, env_ids))
        return self._obs(), {}

    def begin_evaluation_episode(self):
        self.steps[:] = 0
        self.actions.clear()

    def step(self, action, active_env_ids=None):
        self.actions.append(action.clone())
        if active_env_ids is not None:
            self.active.append(active_env_ids.tolist())
            self.steps[active_env_ids] += 1
        return self._obs(), torch.zeros(self.num_envs), None, None, {}

    def evaluate(self, env_ids=None):
        self.evaluated.append(env_ids.tolist())
        steps = self.steps[env_ids]
        success = torch.where(env_ids == 0, steps >= 2, (steps == 3) | (steps == 12))
        return {"success": success}

    def close(self):
        self.closed = True


def _install(monkeypatch, attributes):
    """Put stand-in modules (and their parents) in ``sys.modules`` for this test."""
    for name, values in attributes.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            module_name = ".".join(parts[:depth])
            if module_name not in sys.modules or depth == len(parts):
                monkeypatch.setitem(
                    sys.modules, module_name, sys.modules.get(module_name, ModuleType(module_name))
                )
            if depth > 1:
                monkeypatch.setattr(
                    sys.modules[".".join(parts[: depth - 1])],
                    parts[depth - 1],
                    sys.modules[module_name],
                    raising=False,
                )
        for key, value in values.items():
            monkeypatch.setattr(sys.modules[name], key, value, raising=False)


@pytest.fixture
def robowild(monkeypatch):
    """Stand in for RoboWild, Isaac Lab and Kit; return the worlds RoboWild creates."""
    worlds = []
    tasks = [SimpleNamespace(task_id=task_id) for task_id in ("01-01", "34-01")]

    def make_env(prepared, cfg):
        assert cfg.terminations.time_out is None and cfg.recorders is None
        worlds.append(FakeWorld(cfg))
        return worlds[-1]

    _install(
        monkeypatch,
        {
            "robowild.tasks": {
                "list_tasks": lambda group: tasks,
                "load_task": lambda group, task_id: SimpleNamespace(task_id=task_id),
                "prepare_task": lambda task: SimpleNamespace(
                    task=SimpleNamespace(instruction="Throw the cup away")
                ),
                "make_env_cfg": lambda prepared, **kwargs: SimpleNamespace(
                    num_envs=kwargs["num_envs"],
                    control_mode=kwargs["control_mode"],
                    terminations=SimpleNamespace(time_out=object()),
                    recorders=object(),
                    robot_root_pose_joint_names=(),
                    sim=SimpleNamespace(dt=1 / 240),
                    decimation=48,
                ),
                "make_env": make_env,
            },
            "robowild.bench.env.isaaclab_env": {"_deactivate_asset_dome_lights": lambda stage, paths: None},
            "robowild.envs.actions": {
                "GripperClosureAction": GripperClosureAction,
                "PlanarBasePoseAction": PlanarBasePoseAction,
            },
            "robowild.utils.isaaclab_compat": {"as_torch": lambda value, device=None: value},
            "robowild.utils.extensions": {"ROBOWILD_EXTENSION_KIT_ARGS": ()},
            "isaaclab.app": {"AppLauncher": None},
            "robowild.robots.support_height": {"height_joint_id": lambda names, root_names: None},
            "isaaclab.envs.mdp.actions.joint_actions": {"JointPositionAction": JointPositionAction},
            "isaaclab.sim": {"SimulationContext": SimpleNamespace(instance=lambda: None)},
            "isaaclab.sim.utils.stage": {"create_new_stage": lambda: None},
            "omni.kit.app": {"get_app": lambda: SimpleNamespace(update=lambda: None)},
        },
    )
    # Import the integration fresh, against these stand-ins, and drop it again after the test.
    monkeypatch.delitem(sys.modules, "lerobot.sim.integrations.robowild", raising=False)
    integration = importlib.import_module("lerobot.sim.integrations.robowild")
    monkeypatch.setattr(integration, "_launch_app", lambda: None)
    monkeypatch.setattr(integration.RoboWildVectorEnv, "close", lambda self, **kwargs: self.env.close())
    monkeypatch.setenv("ASSETS_DIR", "/robowild_assets")
    return worlds


def test_robowild_tasks_run_as_lerobot_vector_envs(robowild):
    from lerobot.envs.configs import RoboWildEnvConfig
    from lerobot.sim import SimSettings
    from lerobot.sim.local_vector_env import LocalVectorEnv

    with pytest.raises(ValueError, match="Unknown RoboWild tasks"):
        LocalVectorEnv(SimSettings(**RoboWildEnvConfig(task="99-99", robot="Aloha").sim_settings()))
    with pytest.raises(ValueError, match="Unknown RoboWild robot"):
        LocalVectorEnv(SimSettings(**RoboWildEnvConfig(task="34-01", robot="G1Dex3").sim_settings()))
    with pytest.raises(ValueError, match="has no cameras"):
        LocalVectorEnv(
            SimSettings(**RoboWildEnvConfig(task="34-01", robot="Aloha", cameras="head_cam").sim_settings())
        )
    config = RoboWildEnvConfig(
        task="34-01", robot="Aloha", observation_height=4, observation_width=6, episode_length=12
    )
    env = LocalVectorEnv(SimSettings(**config.sim_settings()), num_envs=2)
    try:
        descriptor = env.descriptor
        assert descriptor.tasks == {"34-01": [0]}
        assert (descriptor.fps, descriptor.control_mode, descriptor.robot_type) == (5, "position", "Aloha")
        assert sys.modules["lerobot.sim.integrations.robowild"].sim_settings("03-01")["fps"] == 2.5
        assert descriptor.config["setup_timeout_s"] == 300
        assert {f.name: f.shape for f in descriptor.features} == {
            **{f"observation.images.{name}": (4, 6, 3) for name in CAMERAS},
            "observation.state": (17,),
        }
        names = descriptor.action_feature.names
        assert names[6] == "gripper_left.pos" and tuple(names[-3:]) == ("base.x", "base.y", "base.yaw")
        assert env.call("_max_episode_steps") == (12, 12)

        obs, info = env.reset(seed=[3, 4])
        world = robowild[-1]
        assert world.resets == [(3, [0]), (4, [1])]  # one seed per env
        assert info["task"] == ("Throw the cup away",) * 2
        # The state is the action terms read back: joints, gripper closure, then the base's odometry pose.
        state = obs["observation.state"][0]
        np.testing.assert_allclose(state[:6], range(6))
        np.testing.assert_allclose(state[[6, 13]], 0.75)
        np.testing.assert_allclose(state[-3:], [0.5, -0.5, 0.1])
        # Images lose their alpha channel and are resized on the GPU.
        np.testing.assert_array_equal(obs["observation.images.mid_cam"], np.full((2, 4, 6, 3), 7, np.uint8))

        results = []
        for step in range(13):
            actions = np.full((2, 17), step, np.float32)
            _, _, terminated, truncated, info = env.step(actions)
            results.append((terminated.tolist(), truncated.tolist(), info["is_success"].tolist()))
        # Env 0 succeeds from step 2: ten successes in a row end it at step 11. Env 1's one-step success at step 3
        # doesn't count; it times out at step 12, a success there.
        assert results[9] == ([False, False], [False, False], [False, False])
        assert results[10] == ([True, False], [False, False], [True, False])
        assert results[11] == ([True, False], [False, True], [True, True])
        # Once finished, env 0 holds its last command and is no longer evaluated.
        assert world.actions[11][0, 0] == 10 and world.actions[11][1, 0] == 11
        assert world.active[11] == [1] and world.evaluated[11] == [1]

        env.reset(seed=0)
        _, _, terminated, _, info = env.step(np.zeros((2, 17), np.float32))
        assert not terminated.any() and not info["is_success"].any()
    finally:
        env.close()
    assert world.closed
