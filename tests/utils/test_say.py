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

import base64
import platform
import shutil
import subprocess
from unittest.mock import patch

import pytest

from lerobot.utils.utils import say


def _windows_speech_script(text: str) -> str:
    with (
        patch("lerobot.utils.utils.platform.system", return_value="Windows"),
        patch("lerobot.utils.utils.subprocess.run") as run,
    ):
        say(text, blocking=True)
    return run.call_args.args[0][-1]


@pytest.mark.parametrize(
    ("text", "escaped"),
    [
        ("Stop recording", "Stop recording"),
        ("the robot's cube", "the robot''s cube"),
        ("the robot\u2019s cube", "the robot\u2019\u2019s cube"),
        ("\u2018a\u201a b\u201b", "\u2018\u2018a\u201a\u201a b\u201b\u201b"),
    ],
)
def test_say_escapes_single_quotes_on_windows(text, escaped):
    assert _windows_speech_script(text).endswith(f".Speak('{escaped}')")


@pytest.mark.skipif(platform.system() != "Windows", reason="Needs PowerShell quoting rules")
@pytest.mark.parametrize(
    "text",
    [
        "Pick up the robot's cube",
        "the robot\u2019s \u2018red\u2019 cube",
        'a "quoted" $name',
        "'); Write-Output ('injected",
    ],
)
def test_say_text_reaches_powershell_unchanged(text):
    # Keep the generated script, but have PowerShell return the string instead of speaking it.
    literal = _windows_speech_script(text).partition(".Speak(")[2].removesuffix(")")
    check = f"[Console]::Write([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes({literal})))"
    result = subprocess.run(
        [shutil.which("PowerShell"), "-Command", check], capture_output=True, text=True, check=True
    )

    assert base64.b64decode(result.stdout).decode() == text
