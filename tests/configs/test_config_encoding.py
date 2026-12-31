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
"""Hand-written configs and recipes are UTF-8, whatever the platform's default encoding is."""

import builtins
import json

import pytest
import yaml

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.recipe import load_recipe

# In cp1252, the bytes of "maçã" decode to the wrong letters and the ones of "Á" do not decode at all.
TASKS = ["Pegue a maçã", "Encha o copo com Água"]


@pytest.fixture(autouse=True)
def windows_default_encoding(monkeypatch):
    """Make `open` fall back to cp1252, as on a Western European or Brazilian Windows."""
    real_open = builtins.open

    def cp1252_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return real_open(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", cp1252_open)
    monkeypatch.setattr(parser, "_config_path_args", {})
    monkeypatch.setattr(parser, "_config_yaml_overrides", {})


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_config_with_policy_path_keeps_non_ascii_text(tmp_path, suffix, task):
    config = {"policy": {"path": "user/policy"}, "dataset": {"single_task": task}}
    text = (
        json.dumps(config, ensure_ascii=False) if suffix == ".json" else yaml.dump(config, allow_unicode=True)
    )
    path = tmp_path / f"config{suffix}"
    path.write_text(text, encoding="utf-8")

    cleaned_path = parser.extract_path_fields_from_config(str(path), ["policy"])

    assert cleaned_path != str(path)
    with open(cleaned_path, encoding="utf-8") as f:
        assert yaml.safe_load(f) == {"dataset": {"single_task": task}}


@pytest.mark.parametrize("task", TASKS)
def test_train_config_keeps_non_ascii_text(tmp_path, task):
    # The legacy key makes `from_pretrained` rewrite the file, so the text goes through its own read.
    config = {"dataset": {"repo_id": "user/dataset"}, "job_name": task, "use_rabc": False}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    assert TrainPipelineConfig.from_pretrained(path).job_name == task


@pytest.mark.parametrize("task", TASKS)
def test_recipe_keeps_non_ascii_text(tmp_path, task):
    recipe = {
        "messages": [
            {"role": "user", "content": task, "stream": "high_level"},
            {"role": "assistant", "content": "${subtask}", "stream": "high_level", "target": True},
        ]
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.dump(recipe, allow_unicode=True), encoding="utf-8")

    assert load_recipe(path).messages[0].content == task
