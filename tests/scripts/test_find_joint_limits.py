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

import lerobot.scripts.lerobot_find_joint_limits as find_joint_limits


def test_main_registers_plugins_before_parsing(monkeypatch):
    # Plugin robots and teleoperators register their config types on import: before draccus parses `--robot.type`.
    calls = []
    monkeypatch.setattr(find_joint_limits, "register_third_party_plugins", lambda: calls.append("register"))
    monkeypatch.setattr(find_joint_limits, "find_joint_and_ee_bounds", lambda: calls.append("parse"))

    find_joint_limits.main()

    assert calls == ["register", "parse"]
