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

import __future__

import ast
import inspect
from pathlib import Path
from unittest.mock import Mock


def test_actor_process_arguments_bind_to_run_actor(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[2] / "examples/tutorial/rl/hilserl_example.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    actor = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_actor")
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    process = next(
        node
        for node in main.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "actor_process" for target in node.targets)
    )

    # Execute the real process construction without importing hardware dependencies or running main().
    # Keep the real actor signature, but never execute its body or start a child process.
    inputs = {
        name: object()
        for name in (
            "transitions_queue",
            "parameters_queue",
            "shutdown_event",
            "policy_actor",
            "reward_classifier",
            "env_cfg",
        )
    }
    mp = Mock()
    namespace = {**inputs, "mp": mp, "output_directory": tmp_path}
    module = ast.Module(body=[actor, process], type_ignores=[])
    exec(compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace)

    mp.Process.assert_called_once()
    call = mp.Process.call_args.kwargs
    assert call["target"] is namespace["run_actor"]
    bound = inspect.signature(call["target"]).bind(*call["args"], **call["kwargs"])
    assert bound.arguments == {**inputs, "device": "cpu", "output_directory": tmp_path}
