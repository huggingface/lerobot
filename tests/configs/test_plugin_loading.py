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

import sys
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

from lerobot.configs.parser import PluginLoadError, load_plugin, parse_plugin_args, wrap
from lerobot.envs.configs import EnvConfig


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
def plugin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path, None, None]:
    """Creates a temporary plugin package structure and isolates its registrations."""
    plugin_pkg = tmp_path / "test_plugin"
    plugin_pkg.mkdir()
    (plugin_pkg / "__init__.py").touch()

    with open(plugin_pkg / "my_plugin.py", "w") as f:
        f.write(create_plugin_code())

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(EnvConfig, "_choice_registry", EnvConfig.get_known_choices().copy())
    try:
        yield plugin_pkg
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "test_plugin"]:
            del sys.modules[name]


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


@pytest.mark.parametrize("separator", ["=", " "])
@pytest.mark.parametrize(
    "key, matches",
    [
        ("discover_packages_path", True),
        ("env.discover_packages_path", True),
        ("robot.discover_packages_path", True),
        ("a.b.discover_packages_path", True),
        ("not_discover_packages_path", False),
        ("env.my_discover_packages_path", False),
        ("discover_packages_path_extra", False),
    ],
)
def test_parse_plugin_args_matches_suffix(key: str, matches: bool, separator: str) -> None:
    cli_args = f"--{key}{separator}some.package".split()
    plugin_args = parse_plugin_args("discover_packages_path", cli_args)
    assert plugin_args == ({key: "some.package"} if matches else {})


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


@pytest.mark.parametrize("separator", ["=", " "])
def test_wrap_preserves_plugin_like_config_fields(
    plugin_dir: Path, monkeypatch: pytest.MonkeyPatch, separator: str
) -> None:
    @dataclass
    class Config:
        env: EnvConfig
        not_discover_packages_path: str = ""
        discover_packages_path_extra: str = ""

    @wrap()
    def parse(cfg: Config) -> Config:
        return cfg

    values = [
        ("env.discover_packages_path", "test_plugin"),
        ("env.type", "test_env"),
        ("not_discover_packages_path", "ordinary_directory"),
        ("discover_packages_path_extra", "another_directory"),
    ]
    argv = ["test"]
    for key, value in values:
        argv.extend([f"--{key}={value}"] if separator == "=" else [f"--{key}", value])
    monkeypatch.setattr(sys, "argv", argv)

    cfg = parse()
    assert cfg.not_discover_packages_path == "ordinary_directory"
    assert cfg.discover_packages_path_extra == "another_directory"
    assert isinstance(cfg.env, EnvConfig.get_choice_class("test_env"))
    assert cfg.env.value == 42
    assert (
        Path(sys.modules["test_plugin.my_plugin"].__file__).resolve()
        == (plugin_dir / "my_plugin.py").resolve()
    )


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
