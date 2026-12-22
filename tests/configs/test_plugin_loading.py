#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import importlib
import json
import sys
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

from lerobot.configs.default import DatasetConfig
from lerobot.configs.parser import PluginLoadError, load_plugin, parse_plugin_args, wrap
from lerobot.envs.configs import EnvConfig
from lerobot.transforms import DatasetTransform
from lerobot.utils.import_utils import register_third_party_plugins


def create_plugin_code(*, base_class: str = "EnvConfig", plugin_name: str = "test_env") -> str:
    """Creates a dummy plugin module that implements its own EnvConfig subclass."""
    return f"""
from dataclasses import dataclass
from lerobot.envs.configs import {base_class}

@{base_class}.register_subclass("{plugin_name}")
@dataclass
class TestPluginConfig:
    value: int = 42
    """


@pytest.fixture
def plugin_dir(tmp_path: Path) -> Generator[Path, None, None]:
    """Creates a temporary plugin package structure."""
    plugin_pkg = tmp_path / "test_plugin"
    plugin_pkg.mkdir()
    (plugin_pkg / "__init__.py").touch()

    with open(plugin_pkg / "my_plugin.py", "w") as f:
        f.write(create_plugin_code())

    # Add tmp_path to Python path so we can import from it
    sys.path.insert(0, str(tmp_path))
    yield plugin_pkg
    sys.path.pop(0)


def test_parse_plugin_args():
    cli_args = [
        "--env.type=test",
        "--model.discover_packages_path=some.package",
        "--env.discover_packages_path=other.package",
    ]
    plugin_args = parse_plugin_args("discover_packages_path", cli_args)
    assert plugin_args == {
        "model.discover_packages_path": "some.package",
        "env.discover_packages_path": "other.package",
    }


def test_load_plugin_success(plugin_dir: Path):
    # Import should work and register the plugin with the real EnvConfig
    load_plugin("test_plugin")

    assert "test_env" in EnvConfig.get_known_choices()
    plugin_cls = EnvConfig.get_choice_class("test_env")
    plugin_instance = plugin_cls()
    assert plugin_instance.value == 42


def test_load_plugin_failure():
    with pytest.raises(PluginLoadError) as exc_info:
        load_plugin("nonexistent_plugin")
    assert "Failed to load plugin 'nonexistent_plugin'" in str(exc_info.value)


def test_wrap_with_plugin(plugin_dir: Path):
    @dataclass
    class Config:
        env: EnvConfig

    @wrap()
    def dummy_func(cfg: Config):
        return cfg

    # Test loading plugin via CLI args
    sys.argv = [
        "dummy_script.py",
        "--env.discover_packages_path=test_plugin",
        "--env.type=test_env",
    ]

    cfg = dummy_func()
    assert isinstance(cfg, Config)
    assert isinstance(cfg.env, EnvConfig.get_choice_class("test_env"))
    assert cfg.env.value == 42


@pytest.fixture
def strategy_plugin_dir(tmp_path: Path) -> Generator[Path, None, None]:
    """A single-module rollout-strategy plugin: config and implementation side by side."""
    pytest.importorskip("datasets", reason="lerobot.rollout requires lerobot[dataset]")
    plugin_pkg = tmp_path / "lerobot_strategy_test"
    plugin_pkg.mkdir()
    (plugin_pkg / "__init__.py").touch()
    (plugin_pkg / "strategy.py").write_text(
        """
from dataclasses import dataclass

from lerobot.rollout import RolloutStrategy, RolloutStrategyConfig


@RolloutStrategyConfig.register_subclass("test_strategy")
@dataclass
class TestStrategyConfig(RolloutStrategyConfig):
    gain: float = 1.0


class TestStrategy(RolloutStrategy):
    def run(self, ctx):
        pass

    def teardown(self, ctx):
        pass
"""
    )

    sys.path.insert(0, str(tmp_path))
    yield plugin_pkg
    sys.path.pop(0)

    from lerobot.rollout import RolloutStrategyConfig

    RolloutStrategyConfig.get_known_choices().pop("test_strategy", None)
    for name in [n for n in sys.modules if n.split(".")[0] == "lerobot_strategy_test"]:
        del sys.modules[name]


@pytest.mark.dataset
def test_wrap_and_create_strategy_with_plugin(strategy_plugin_dir: Path):
    from lerobot.rollout import RolloutStrategyConfig, create_strategy

    @dataclass
    class Config:
        strategy: RolloutStrategyConfig

    @wrap()
    def dummy_func(cfg: Config):
        return cfg

    sys.argv = [
        "dummy_script.py",
        "--strategy.discover_packages_path=lerobot_strategy_test",
        "--strategy.type=test_strategy",
        "--strategy.gain=2.5",
    ]

    cfg = dummy_func()
    strategy = create_strategy(cfg.strategy)

    assert cfg.strategy.gain == 2.5
    assert type(strategy).__name__ == "TestStrategy"
    assert strategy.config is cfg.strategy


def _transform_plugin_source(choice_name: str) -> str:
    return f"""
from dataclasses import dataclass
from typing import Any

from lerobot.transforms import DatasetTransform


@DatasetTransform.register_subclass("{choice_name}")
@dataclass
class CustomScaleTransform(DatasetTransform):
    factor: float = 2.0

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        return {{**item, "value": item["value"] * self.factor}}
"""


@pytest.mark.parametrize(
    ("module_path", "rel_file", "choice_name"),
    [
        ("single_file_transform_plugin", "single_file_transform_plugin.py", "test_single_file_transform"),
        ("dotted_transform_pkg.transforms", "dotted_transform_pkg/transforms.py", "test_dotted_transform"),
    ],
)
def test_load_plugin_and_wrap_support_single_module_and_dotted_submodule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_path: str,
    rel_file: str,
    choice_name: str,
) -> None:
    target_file = tmp_path / rel_file
    target_file.parent.mkdir(parents=True, exist_ok=True)
    if target_file.parent != tmp_path:
        (target_file.parent / "__init__.py").touch()
    target_file.write_text(_transform_plugin_source(choice_name))

    config_file = tmp_path / "dataset_cfg.json"
    config_file.write_text(
        json.dumps(
            {
                "dataset": {
                    "repo_id": "user/repo",
                    "transforms": [{"type": choice_name, "factor": 3.5}],
                }
            }
        )
    )

    top_level_pkg = module_path.split(".")[0]
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    try:
        load_plugin(module_path)
        assert choice_name in DatasetTransform.get_known_choices()
        plugin_cls = DatasetTransform.get_choice_class(choice_name)
        assert plugin_cls(factor=3.0)({"value": 4.0}) == {"value": 12.0}

        # Reset module and registry state so @wrap() loads the plugin from scratch via CLI.
        DatasetTransform._choice_registry.pop(choice_name, None)
        for name in [n for n in sys.modules if n == top_level_pkg or n.startswith(f"{top_level_pkg}.")]:
            del sys.modules[name]
        assert choice_name not in DatasetTransform.get_known_choices()

        @dataclass
        class Config:
            dataset: DatasetConfig

        @wrap()
        def parse_cfg(cfg: Config) -> Config:
            return cfg

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "dummy_script.py",
                f"--dataset.discover_packages_path={module_path}",
                f"--config_path={config_file}",
            ],
        )

        cfg = parse_cfg()
        assert len(cfg.dataset.transforms) == 1
        tf = cfg.dataset.transforms[0]
        assert isinstance(tf, DatasetTransform)
        assert tf.factor == 3.5
        assert tf({"value": 2.0}) == {"value": 7.0}
    finally:
        DatasetTransform._choice_registry.pop(choice_name, None)
        for name in [n for n in sys.modules if n == top_level_pkg or n.startswith(f"{top_level_pkg}.")]:
            del sys.modules[name]
    assert choice_name not in DatasetTransform.get_known_choices()


def test_register_third_party_plugins_discovers_lerobot_transform_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg_name = "lerobot_transform_demo_plugin"
    choice_name = "test_third_party_demo_transform"

    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(_transform_plugin_source(choice_name))

    dist_info = tmp_path / f"{pkg_name}-0.1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {pkg_name}\nVersion: 0.1.0\n")

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    try:
        assert choice_name not in DatasetTransform.get_known_choices()
        register_third_party_plugins()
        assert choice_name in DatasetTransform.get_known_choices()
        tf = DatasetTransform.get_choice_class(choice_name)(factor=5.0)
        assert tf({"value": 3.0}) == {"value": 15.0}
    finally:
        DatasetTransform._choice_registry.pop(choice_name, None)
        for name in [n for n in sys.modules if n == pkg_name or n.startswith(f"{pkg_name}.")]:
            del sys.modules[name]
    assert choice_name not in DatasetTransform.get_known_choices()
