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

"""Selecting a controller from the command line, a saved config and Python.

`--robot.controller.type=<type>` is the form to use. `--robot.controller=<ClassName>`, the form the
G1 took when it ran its controllers itself, still loads, with a deprecation warning.
"""

import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import draccus
import pytest

from lerobot.configs import parser
from lerobot.controllers import (
    ControllerConfig,
    GrootLocomotionConfig,
    HolosomaLocomotionConfig,
    SonicWholeBodyConfig,
    controller_config_from_legacy_name,
)
from lerobot.robots import RobotConfig
from lerobot.robots.unitree_g1 import UnitreeG1Config

LEGACY = [
    ("GrootLocomotionController", GrootLocomotionConfig),
    ("HolosomaLocomotionController", HolosomaLocomotionConfig),
    ("SonicWholeBodyController", SonicWholeBodyConfig),
]


@dataclass
class ScriptConfig:
    """The part of a script config (lerobot-teleoperate, lerobot-record, ...) that selects the robot."""

    robot: RobotConfig


def parse(*args: str, config_path: Path | None = None) -> RobotConfig:
    return draccus.parse(ScriptConfig, config_path=config_path, args=["--robot.type=unitree_g1", *args]).robot


class TestCommandLine:
    def test_type_form_selects_the_controller_and_its_options(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            robot = parse(
                "--robot.controller.type=sonic_whole_body",
                "--robot.controller.policy_type=low_latency",
                "--robot.controller.command_timeout_s=0.5",
            )
        assert robot.controller == SonicWholeBodyConfig(policy_type="low_latency", command_timeout_s=0.5)

    def test_no_controller_by_default(self) -> None:
        assert parse().controller is None

    @pytest.mark.parametrize("name,config_cls", LEGACY)
    def test_legacy_class_name_still_selects_the_controller(
        self, name: str, config_cls: type[ControllerConfig]
    ) -> None:
        with pytest.warns(FutureWarning, match=f"--robot.controller.type={config_cls().type}"):
            robot = parse(f"--robot.controller={name}")
        assert robot.controller == config_cls()

    def test_unknown_name_points_to_the_type_form(self) -> None:
        with pytest.raises(draccus.utils.ParsingError) as err:
            parse("--robot.controller=Nope")
        cause = str(err.value.__cause__)
        assert "Unknown controller 'Nope'" in cause
        assert "--robot.controller.type=<type>" in cause and "sonic_whole_body" in cause

    def test_legacy_form_goes_through_a_script_entry_point(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The path every `lerobot-*` command takes: `parser.wrap()` over `sys.argv`."""
        monkeypatch.setattr(
            sys,
            "argv",
            ["lerobot-teleoperate", "--robot.type=unitree_g1", "--robot.controller=SonicWholeBodyController"],
        )
        seen: list[ScriptConfig] = []

        @parser.wrap()
        def main(cfg: ScriptConfig) -> None:
            seen.append(cfg)

        with pytest.warns(FutureWarning, match="deprecated"):
            main()
        assert seen[0].robot.controller == SonicWholeBodyConfig()


class TestSavedConfig:
    @pytest.mark.parametrize("name,config_cls", LEGACY)
    def test_config_saved_by_an_earlier_release_loads(
        self, tmp_path: Path, name: str, config_cls: type[ControllerConfig]
    ) -> None:
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"robot": {"type": "unitree_g1", "controller": name}}))

        with pytest.warns(FutureWarning, match=f'"type": "{config_cls().type}"'):
            robot = draccus.parse(ScriptConfig, config_path=path, args=[]).robot

        assert robot.controller == config_cls()

    def test_saved_config_round_trips_in_the_type_form(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        with pytest.warns(FutureWarning):
            config = ScriptConfig(robot=UnitreeG1Config(controller="SonicWholeBodyController"))
        with open(path, "w") as f, draccus.config_type("json"):
            draccus.dump(config, f)

        assert json.loads(path.read_text())["robot"]["controller"]["type"] == "sonic_whole_body"
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # What is saved now is no longer the deprecated form.
            loaded = draccus.parse(ScriptConfig, config_path=path, args=[])
        assert loaded.robot.controller == SonicWholeBodyConfig()

    def test_command_line_overrides_a_legacy_saved_controller(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps({"robot": {"type": "unitree_g1", "controller": "SonicWholeBodyController"}})
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            robot = parse("--robot.controller.type=holosoma_locomotion", config_path=path)

        assert robot.controller == HolosomaLocomotionConfig()


class TestPython:
    @pytest.mark.parametrize("name,config_cls", LEGACY)
    def test_legacy_name_becomes_a_config_when_the_robot_config_is_built(
        self, name: str, config_cls: type[ControllerConfig]
    ) -> None:
        with pytest.warns(FutureWarning, match=f"controller={config_cls.__name__}\\(\\)"):
            config = UnitreeG1Config(controller=name)
        assert config.controller == config_cls()

    def test_config_instance_is_kept_as_given(self) -> None:
        controller = SonicWholeBodyConfig(policy_type="low_latency")
        assert UnitreeG1Config(controller=controller).controller is controller

    def test_type_name_is_not_a_legacy_name(self) -> None:
        with pytest.raises(ValueError, match="Unknown controller 'sonic_whole_body'"):
            controller_config_from_legacy_name("sonic_whole_body")
