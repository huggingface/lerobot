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

import json
import sys
from pathlib import Path

import pytest

from lerobot.scripts import lerobot_benchmark


def test_benchmark_compares_checkpoints_with_the_same_eval_options(tmp_path, monkeypatch, capsys):
    output_dir = tmp_path / "comparison"
    commands = []

    def run_eval(command, *, check):
        assert check
        commands.append(command)
        result_dir = Path(
            next(arg.removeprefix("--output_dir=") for arg in command if arg.startswith("--output_dir="))
        )
        result_dir.mkdir()
        (result_dir / "eval_info.json").write_text(
            json.dumps(
                {
                    "overall": {"pc_success": 25.0 * len(commands), "n_episodes": 4},
                    "profile": {"mean_select_action_ms": 1.5, "peak_cuda_memory_bytes": None},
                }
            )
        )

    monkeypatch.setattr(lerobot_benchmark.subprocess, "run", run_eval)
    lerobot_benchmark.main(
        [
            "--policy",
            "checkpoints/local model",
            "--policy",
            "org/hub-model",
            "--output-dir",
            str(output_dir),
            "--",
            "--env.type=pusht",
            "--eval.n_episodes=4",
            "--seed=1000",
            "--policy.device=cpu",
        ]
    )

    for index, (command, policy) in enumerate(
        zip(commands, ["checkpoints/local model", "org/hub-model"], strict=True)
    ):
        assert command[:3] == [sys.executable, "-m", "lerobot.scripts.lerobot_eval"]
        assert f"--policy.path={policy}" in command
        assert f"--output_dir={output_dir / f'policy-{index + 1}'}" in command
        assert "--eval.profile=true" in command
        assert "--env.max_parallel_tasks=1" in command
        assert "--env.type=pusht" in command
        assert "--seed=1000" in command
    results = json.loads((output_dir / "comparison.json").read_text())
    assert [result["pc_success"] for result in results] == [25.0, 50.0]
    assert all(result["n_episodes"] == 4 for result in results)
    assert "org/hub-model" in capsys.readouterr().out


@pytest.mark.parametrize("option", ["--policy.path=other", "--output_dir=shared", "--eval.profile=false"])
def test_benchmark_rejects_eval_options_owned_by_the_comparison(tmp_path, option):
    with pytest.raises(SystemExit, match="2"):
        lerobot_benchmark.main(
            ["--policy", "org/a", "--policy", "org/b", "--output-dir", str(tmp_path / "out"), "--", option]
        )


def test_benchmark_compares_every_policy_for_each_eval_recipe(tmp_path, monkeypatch):
    recipes = [tmp_path / "a.yaml", tmp_path / "b.yaml"]
    for recipe in recipes:
        recipe.touch()
    output_dir = tmp_path / "result"
    seen = []

    def run_eval(command, *, check):
        assert check
        recipe = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--config_path="))
        policy = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--policy.path="))
        seen.append((recipe, policy))
        result_dir = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--output_dir=")))
        result_dir.mkdir(parents=True)
        (result_dir / "eval_info.json").write_text(
            json.dumps(
                {
                    "overall": {"pc_success": 25.0, "n_episodes": 4},
                    "profile": {"mean_select_action_ms": 1.0, "peak_cuda_memory_bytes": 2**20},
                }
            )
        )

    monkeypatch.setattr(lerobot_benchmark.subprocess, "run", run_eval)
    lerobot_benchmark.main(
        [
            "--policy",
            "org/a",
            "--policy",
            "org/b",
            "--eval-config",
            str(recipes[0]),
            "--eval-config",
            str(recipes[1]),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert seen == [(str(recipe), policy) for recipe in recipes for policy in ("org/a", "org/b")]
    results = json.loads((output_dir / "comparison.json").read_text())
    assert [result["eval_config"] for result in results] == [recipe for recipe, _ in seen]
    assert len({result["eval_info"] for result in results}) == 4
