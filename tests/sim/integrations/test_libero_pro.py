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

"""LIBERO-PRO factory contracts without simulator dependencies or an EGL context."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.envs import make_env_config
from lerobot.sim import SimSettings
from tests.utils import import_without_simulator, resolve_without_simulator


def test_libero_pro_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_env_config("libero_pro", task_ids=[1], control_mode="absolute")
    settings = SimSettings(**config.sim_settings())
    assert settings.type == "libero_pro"
    assert settings.task == "libero_spatial_task"
    assert settings.kwargs["gym_kwargs"]["task_ids"] == [1]
    assert not settings.kwargs["is_libero_plus"]
    resolved = resolve_without_simulator(settings, monkeypatch, "libero_spatial_task")
    assert resolved.control_mode == "eef_pose"
    assert resolved.fps == 20


def test_libero_pro_instructions_and_states(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pro = import_without_simulator("libero_pro", monkeypatch)
    libero = import_without_simulator("libero", monkeypatch)
    groups = {"libero_goal_task": "open the bottom drawer", "libero_10_lan": "pull the drawer open"}

    def suite(name: str) -> SimpleNamespace:
        task = SimpleNamespace(
            name="open_the_middle_drawer",
            language="open the middle drawer",
            problem_folder=name,
            bddl_file="drawer.bddl",
            init_states_file="drawer.pruned_init",
        )
        tasks = [None, task]
        return SimpleNamespace(tasks=tasks, get_task=tasks.__getitem__)

    for i, (name, instruction) in enumerate(groups.items()):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "drawer.bddl").write_text(instruction)
        np.save(folder / "drawer.pruned_init.npy", np.full((2, 3), i))

    registry = {name: lambda name=name: suite(name) for name in groups}
    monkeypatch.setattr(libero, "benchmark", SimpleNamespace(get_benchmark_dict=lambda: registry))
    monkeypatch.setattr(libero, "get_libero_path", lambda key: str(tmp_path))
    monkeypatch.setattr(
        pro, "get_problem_info", lambda path: {"language_instruction": Path(path).read_text()}
    )

    factories = pro.env_fns(task=", ".join(groups), n_envs=2, gym_kwargs={"task_ids": [1]})
    assert list(factories) == list(groups)
    for i, (name, instruction) in enumerate(groups.items()):
        assert list(factories[name]) == [1]
        first, second = (make() for make in factories[name][1])
        assert first.task_description == second.task_description == instruction
        assert first._max_episode_steps == (300, 520)[i]
        assert (first.init_state_id, second.init_state_id) == (0, 1)
        assert first._reset_stride == 2
        np.testing.assert_array_equal(first._init_states, np.full((2, 3), i))
        assert first._env is None

    (tmp_path / "libero_goal_task" / "drawer.bddl").write_text(" ")
    with pytest.raises(ValueError, match="Missing LIBERO-PRO instruction"):
        factories["libero_goal_task"][1][0]()


@pytest.mark.parametrize("base,steps", [("spatial", 220), ("object", 280), ("goal", 300), ("10", 520)])
def test_libero_pro_variants(monkeypatch: pytest.MonkeyPatch, base: str, steps: int) -> None:
    pro = import_without_simulator("libero_pro", monkeypatch)
    limits = {}

    def record(task: str, n_envs: int, episode_length: int) -> dict:
        limits[task] = episode_length
        return {task: {}}

    monkeypatch.setattr(pro, "_env_fns", record)
    names = [f"libero_{base}_{variant}" for variant in ("lan", "object", "swap", "task")]
    pro.env_fns(task=",".join(names), n_envs=1)
    assert limits == dict.fromkeys(names, steps)
    pro.env_fns(task=names[0], n_envs=1, episode_length=15)
    assert limits[names[0]] == 15


@pytest.mark.parametrize("task", ["", "libero_goal", "libero_goal_env", "libero_spatial_temp", "other_task"])
def test_libero_pro_rejects_unavailable_suites(monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    pro = import_without_simulator("libero_pro", monkeypatch)
    with pytest.raises(ValueError, match="LIBERO-PRO suite"):
        pro.env_fns(task=task, n_envs=1)


def test_libero_pro_rejects_plus(monkeypatch: pytest.MonkeyPatch) -> None:
    pro = import_without_simulator("libero_pro", monkeypatch)
    with pytest.raises(ValueError, match="LIBERO-plus"):
        pro.env_fns(task="libero_goal_lan", n_envs=1, is_libero_plus=True)
