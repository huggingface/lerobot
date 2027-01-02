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

import ast
from pathlib import Path

EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "examples" / "tutorial" / "rl" / "hilserl_example.py"


def _find_main_calls(func_name: str) -> list[ast.Call]:
    tree = ast.parse(EXAMPLE_PATH.read_text(encoding="utf-8"), filename=str(EXAMPLE_PATH))
    main_fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    return [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == func_name
    ]


def test_hilserl_example_converts_features_to_policy_features() -> None:
    calls = _find_main_calls("GaussianActorConfig")
    assert len(calls) == 1
    keywords = {kw.arg: kw.value for kw in calls[0].keywords}

    for arg_name in ("input_features", "output_features"):
        assert arg_name in keywords
        value = keywords[arg_name]
        assert isinstance(value, ast.Call)
        assert isinstance(value.func, ast.Name)
        assert value.func.id == "dataset_to_policy_features"


def test_hilserl_example_passes_online_buffer_capacity() -> None:
    calls = _find_main_calls("ReplayBuffer")
    assert len(calls) == 1
    keywords = {kw.arg: kw.value for kw in calls[0].keywords}

    assert "capacity" in keywords
    assert isinstance(keywords["capacity"], ast.Attribute)
    assert isinstance(keywords["capacity"].value, ast.Name)
    assert keywords["capacity"].value.id == "policy_cfg"
    assert keywords["capacity"].attr == "online_buffer_capacity"
