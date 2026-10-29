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

"""The drivers outside `_NEED_TORCH` and three programs load no PyTorch."""

import subprocess
import sys

import pytest

# These import the simulation environments or the processor package, which need PyTorch.
_NEED_TORCH = (
    "lerobot.robots.sim_robot",
    "lerobot.robots.unitree_g1",
    "lerobot.teleoperators.composite",
    "lerobot.teleoperators.unitree_g1",
)

_LOAD = f"""
import importlib, pkgutil
import lerobot.robots, lerobot.teleoperators
for package in (lerobot.robots, lerobot.teleoperators):
    for module in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
        if module.name not in {_NEED_TORCH}:
            importlib.import_module(module.name)
            assert "torch" not in sys.modules, module.name + " loads PyTorch"
import lerobot.scripts.lerobot_find_joint_limits, lerobot.scripts.lerobot_setup_motors
"""

_MAKE_A_ROBOT = """
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower import SO101FollowerConfig
from lerobot.utils.robot_utils import policy_hw_features

# Not the user's calibration files, which this test does not check.
config = SO101FollowerConfig(port="/dev/null", calibration_dir=Path(sys.argv[1]))
with patch("lerobot.robots.so_follower.so_follower.SerialMotorsBus", side_effect=SimpleNamespace):
    policy_hw_features(make_robot_from_config(config), None)
"""


@pytest.mark.parametrize(
    ("code", "package"),
    [(_LOAD, None), ("import lerobot.robots.lekiwi.lekiwi_host", "zmq"), (_MAKE_A_ROBOT, None)],
    ids=["load", "lekiwi_host", "make_a_robot"],
)
def test_runs_without_torch(code, package, tmp_path):
    if package:
        pytest.importorskip(package)
    code = f"import sys\n{code}\nassert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
