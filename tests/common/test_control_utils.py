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

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lerobot.common.control_utils import get_teleop_action, sanity_check_dataset_name
from lerobot.teleoperators.composite import CompositeTeleoperator
from tests.mocks.mock_teleop import MockRemoteTeleop


def test_local_repo_id_without_slash_is_valid():
    sanity_check_dataset_name("test_20260918_090318", None)


def test_hub_repo_id_is_valid():
    sanity_check_dataset_name("user/my_dataset", None)


def test_eval_prefix_requires_policy_for_local_and_hub_ids():
    with pytest.raises(ValueError, match="eval_"):
        sanity_check_dataset_name("eval_my_dataset", None)
    with pytest.raises(ValueError, match="eval_"):
        sanity_check_dataset_name("user/eval_my_dataset", None)


def test_policy_requires_eval_prefix_for_local_and_hub_ids():
    policy = SimpleNamespace(type="act")
    with pytest.raises(ValueError, match="eval_"):
        sanity_check_dataset_name("my_dataset", policy)
    with pytest.raises(ValueError, match="eval_"):
        sanity_check_dataset_name("user/my_dataset", policy)
    sanity_check_dataset_name("eval_my_dataset", policy)
    sanity_check_dataset_name("user/eval_my_dataset", policy)


def test_remote_receives_the_original_timestamp_without_joint_positions() -> None:
    teleop = MagicMock(
        spec=MockRemoteTeleop,
        feedback_features={"wireless_remote": bytes, "wireless_remote_received_at": float},
    )
    packet = {"wireless_remote": b"\x05", "wireless_remote_received_at": 1.0}
    get_teleop_action(teleop, {**packet, "m.pos": 2.0})
    teleop.send_feedback.assert_called_once_with(packet)


@pytest.mark.parametrize("feedback_features", [{"m.pos": float}, {"m.pos": float, "wireless_remote": bytes}])
def test_actuated_leader_never_receives_the_observation(feedback_features: dict[str, type]) -> None:
    leader = MagicMock(feedback_features=feedback_features)  # Has enable_torque / disable_torque.
    get_teleop_action(leader, {"wireless_remote": b"\x05", "m.pos": 1.0})
    leader.send_feedback.assert_not_called()


def test_composite_forwards_the_remote_but_not_joint_positions_to_its_leader() -> None:
    remote = MockRemoteTeleop()
    leader = MagicMock(feedback_features={"m.pos": float})
    leader.get_action.return_value = {"m.pos": 1.0}
    teleop = CompositeTeleoperator([(remote, ""), (leader, "arm_")])
    get_teleop_action(teleop, {"wireless_remote": b"\x05", "arm_m.pos": 1.0})
    assert remote.get_action() == {"m.pos": 5.0}
    leader.send_feedback.assert_not_called()
