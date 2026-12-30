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

"""Selecting a controller: the config registry, the factory and what each of them imports."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lerobot.controllers import (
    ControllerConfig,
    GrootLocomotionConfig,
    HolosomaLocomotionConfig,
    SonicWholeBodyConfig,
    hub,
    make_controller,
)
from lerobot.utils import import_utils

BUILTIN = [
    (GrootLocomotionConfig, "gr00t_locomotion", "GrootLocomotionController"),
    (HolosomaLocomotionConfig, "holosoma_locomotion", "HolosomaLocomotionController"),
    (SonicWholeBodyConfig, "sonic_whole_body", "SonicWholeBodyController"),
]


@pytest.mark.parametrize("config_cls,choice,class_name", BUILTIN)
def test_builtin_config_resolves_its_class(
    monkeypatch: pytest.MonkeyPatch, config_cls: type[ControllerConfig], choice: str, class_name: str
) -> None:
    """The factory imports only the module of the selected type, and hands the class its config."""
    import lerobot.controllers.factory as factory_module

    config = config_cls()
    assert config.type == choice
    assert ControllerConfig.get_choice_class(choice) is config_cls
    built = MagicMock()
    module = SimpleNamespace(**{class_name: MagicMock(return_value=built)})
    imported: list[str] = []
    monkeypatch.setattr(
        factory_module.importlib, "import_module", lambda path: imported.append(path) or module
    )

    assert make_controller(config) is built
    assert imported == [f"lerobot.controllers.unitree_g1.{choice}"]
    getattr(module, class_name).assert_called_once_with(config)


def test_importing_one_controller_needs_neither_onnxruntime_nor_the_others() -> None:
    """A controller module imports without ONNX Runtime, and without importing its siblings.

    Run in a fresh interpreter: the modules are already imported in this one, and ONNX Runtime
    has to be missing before the first import.
    """
    code = """
import sys

sys.modules["onnxruntime"] = None  # importing it now raises ImportError
sys.modules["onnx"] = None

import lerobot.controllers
from lerobot.controllers.unitree_g1 import SonicWholeBodyController
from lerobot.robots import make_robot_from_config

siblings = [f"lerobot.controllers.unitree_g1.{name}" for name in ("gr00t_locomotion", "holosoma_locomotion")]
assert not [name for name in siblings if name in sys.modules], "imported a sibling controller"
assert "lerobot.controllers.controlled_robot" not in sys.modules, "ControlledRobot is not lazy"
assert lerobot.controllers.ControlledRobot.__name__ == "ControlledRobot"
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)  # nosec B603
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("runtime", "metadata", "package"),
    [(False, False, "onnxruntime"), (False, True, "onnxruntime"), (True, False, "onnx")],
)
def test_loading_a_checkpoint_names_the_missing_extra(
    monkeypatch: pytest.MonkeyPatch, runtime: bool, metadata: bool, package: str
) -> None:
    monkeypatch.setitem(import_utils._require_package_cache, "onnxruntime", runtime)
    monkeypatch.setitem(import_utils._require_package_cache, "onnx", metadata)
    download = MagicMock()
    monkeypatch.setattr(hub, "hf_hub_download", download)

    with pytest.raises(ImportError, match=rf"'{package}' is required.*lerobot\[unitree_g1\]"):
        hub.load_onnx_policy("some/repo", "policy.onnx", metadata_keys=("kp",))
    download.assert_not_called()
