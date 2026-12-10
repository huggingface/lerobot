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

"""Exercise the policy contract against a local lightnav-serve protocol double."""

import base64
import json
import math
import threading
import time
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

pytest.importorskip("websockets")
from websockets.sync.server import serve  # noqa: E402

from lerobot.policies import (  # noqa: E402
    LightNavConfig,
    PreTrainedPolicy,
    get_policy_class,
    make_pre_post_processors,
)
from lerobot.policies.lightnav.modeling_lightnav import (  # noqa: E402
    LightNavPolicy,
    limit_velocity,
    waypoint_velocity,
)
from lerobot.teleoperators import TeleoperatorConfig  # noqa: E402

INSTRUCTION = "Go to the chair on your right and stop."
CAMERA = "observation.images.front"


class FakeLightNavServer:
    """Answer login/reset with ok and every prediction request with ``reply(request_data)``."""

    def __init__(self, reply):
        self.reply = reply
        self.requests: list[dict] = []
        self.drop = threading.Event()
        self._server = serve(self._handle, "127.0.0.1", 0, max_size=None)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"ws://127.0.0.1:{self._server.socket.getsockname()[1]}"

    def _handle(self, websocket):
        for message in websocket:
            request = json.loads(message)
            self.requests.append(request)
            if self.drop.is_set():
                websocket.close()
                return
            action, data = request["action"], request["data"]
            reply = {"rc": 0, "seq": data["seq"], **self.reply(data)} if action == "next" else {"rc": 0}
            websocket.send(json.dumps({"action": action, "data": reply}))

    def actions(self) -> list[str]:
        return [request["action"] for request in self.requests]

    def close(self):
        self._server.shutdown()
        self._thread.join()


def prediction(*waypoints, stop=False):
    return {"actions": {"step": 1, "actions": [list(w) for w in waypoints]}, "stop": stop, "latency_ms": 5.0}


def wait_until(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.005)


def red_frame():
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[..., 0] = 255
    return frame


def test_first_segment_is_divided_by_the_row_duration():
    velocity = waypoint_velocity(np.array([[0.2, 0.1, 0.1], [0.4, 0.2, 0.2]]), 0.05, 0.1)
    assert velocity == pytest.approx((2.0, 1.0, 1.0))


def test_later_segments_are_expressed_in_their_start_pose():
    # Turn left by 90 degrees, then move along the original +y axis: that is straight ahead.
    waypoints = np.array([[0.0, 0.0, math.pi / 2], [0.0, 0.3, math.pi / 2]])
    assert waypoint_velocity(waypoints, 0.15, 0.1) == pytest.approx((3.0, 0.0, 0.0))


def test_exhausted_chunk_returns_none_and_clock_skew_uses_the_first_row():
    waypoints = np.array([[0.1, 0.0, 0.0]])
    assert waypoint_velocity(waypoints, 0.1, 0.1) is None
    assert waypoint_velocity(waypoints, -0.01, 0.1) == pytest.approx((1.0, 0.0, 0.0))


def test_speed_limits_scale_the_command_uniformly():
    assert limit_velocity(0.6, 0.0, 30.0, 0.3, 90.0) == pytest.approx((0.3, 0.0, 15.0))
    assert limit_velocity(0.1, 0.1, 180.0, 0.3, 90.0) == pytest.approx((0.05, 0.05, 90.0))
    assert limit_velocity(0.1, 0.0, -10.0, 0.3, 90.0) == (0.1, 0.0, -10.0)


@pytest.fixture
def server():
    server = FakeLightNavServer(lambda data: prediction((0.2, 0.1, 0.1)))
    yield server
    server.close()


@pytest.fixture
def policy(server):
    policy = LightNavPolicy(LightNavConfig(server_url=server.url, waypoint_dt_s=1.0))
    yield policy
    policy.close()


def batch(task: str = INSTRUCTION, value: float = 0.5) -> dict[str, Any]:
    return {CAMERA: torch.full((1, 3, 48, 64), value), "task": [task]}


def test_registered_as_policy_only() -> None:
    assert get_policy_class("lightnav") is LightNavPolicy
    assert issubclass(LightNavPolicy, PreTrainedPolicy)
    assert "lightnav" not in TeleoperatorConfig.get_known_choices()


@pytest.mark.parametrize(
    "overrides",
    [
        {"server_url": "https://bad"},
        {"waypoint_dt_s": 0},
        {"max_linear_speed": float("nan")},
        {"response_timeout_s": -1},
        {"jpeg_quality": 101},
        {"n_obs_steps": 2},
    ],
)
def test_invalid_config(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        LightNavConfig(**overrides)


def test_tensor_actions_and_wire_protocol(policy, server) -> None:
    assert torch.equal(policy.select_action(batch()), torch.zeros(1, 3))
    wait_until(lambda: policy.last_prediction is not None)
    action = policy.select_action(batch())
    assert action.shape == (1, 3)
    assert action[0].tolist() == pytest.approx([0.2, 0.1, math.degrees(0.1)])
    request = next(r for r in server.requests if r["action"] == "next")
    assert request["data"]["instruction"] == INSTRUCTION
    jpeg = cv2.imdecode(np.frombuffer(base64.b64decode(request["data"]["image"]), np.uint8), cv2.IMREAD_COLOR)
    assert jpeg.shape == (48, 64, 3)
    assert server.actions()[0] == "login"
    assert "reset" in server.actions()


def test_non_holonomic_policy(server) -> None:
    policy = LightNavPolicy(LightNavConfig(server_url=server.url, holonomic=False, waypoint_dt_s=1))
    try:
        policy.select_action(batch())
        wait_until(lambda: policy.last_prediction is not None)
        assert policy.select_action(batch())[0, 1] == 0
    finally:
        policy.close()


def test_newest_frame_and_nonblocking_action_selection(policy, server) -> None:
    entered, release = threading.Event(), threading.Event()

    def reply(data):
        entered.set()
        assert release.wait(5)
        return prediction((0.1, 0, 0))

    server.reply = reply
    try:
        policy.select_action(batch(value=0.1))
        assert entered.wait(5)
        policy.select_action(batch(value=0.2))
        policy.select_action(batch(value=0.8))
        assert server.actions().count("next") == 1
    finally:
        release.set()
    wait_until(lambda: server.actions().count("next") == 2)
    request = [r for r in server.requests if r["action"] == "next"][-1]
    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(request["data"]["image"]), np.uint8), cv2.IMREAD_COLOR
    )
    assert image.mean() == pytest.approx(204, abs=2)


def test_arrival_latches_until_reset(policy, server) -> None:
    server.reply = lambda data: prediction((0.2, 0, 0), stop=True)
    policy.select_action(batch())
    wait_until(lambda: policy.arrived)
    assert not policy.select_action(batch()).any()
    server.reply = lambda data: prediction((0.2, 0, 0))
    policy.reset()
    assert not policy.arrived
    policy.select_action(batch())
    wait_until(lambda: policy.last_prediction is not None)
    assert policy.select_action(batch())[0, 0] > 0


def test_expired_prediction_stops(policy, server) -> None:
    policy.config.waypoint_dt_s = 0.01
    policy.select_action(batch())
    wait_until(lambda: policy.last_prediction is not None)
    time.sleep(0.02)
    assert not policy.select_action(batch()).any()


def test_disconnect_stops_without_reconnecting(policy, server) -> None:
    policy.select_action(batch())
    wait_until(lambda: policy.last_prediction is not None)
    server.drop.set()
    policy.select_action(batch())
    wait_until(lambda: not policy.is_connected)
    assert not policy.select_action(batch()).any()
    assert server.actions().count("login") == 1


def test_response_timeout_clears_motion(policy, server) -> None:
    policy.config.response_timeout_s = 0.05
    policy.select_action(batch())
    wait_until(lambda: policy.last_prediction is not None)
    release = threading.Event()
    server.reply = lambda data: (release.wait(1), prediction((0.2, 0, 0)))[1]
    try:
        policy.select_action(batch())
        wait_until(lambda: not policy.is_connected)
        assert not policy.select_action(batch()).any()
    finally:
        release.set()


def test_task_change_discards_inflight_reply(policy, server) -> None:
    entered, release = threading.Event(), threading.Event()

    def reply(data):
        if data["instruction"] == INSTRUCTION:
            entered.set()
            assert release.wait(5)
            return prediction((0.3, 0, 0), stop=True)
        return prediction((0.1, 0, 0))

    server.reply = reply
    try:
        policy.select_action(batch())
        assert entered.wait(5)
        assert not policy.select_action(batch("Turn left")).any()
    finally:
        release.set()
    wait_until(lambda: policy.last_prediction is not None)
    assert not policy.arrived
    assert policy.instruction == "Turn left"
    assert policy.select_action(batch("Turn left"))[0, 0].item() == pytest.approx(0.1)


def test_close_joins_worker_and_can_restart(policy, server) -> None:
    policy.select_action(batch())
    wait_until(lambda: policy.last_prediction is not None)
    worker = policy._worker
    policy.close()
    assert not worker.is_alive()
    policy.select_action(batch())
    wait_until(lambda: policy.last_prediction is not None)
    assert server.actions().count("login") == 2


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(3, 48, 64),
        torch.zeros(2, 3, 48, 64),
        torch.zeros(1, 3, 48, 64, dtype=torch.uint8),
        torch.full((1, 3, 48, 64), float("nan")),
        torch.full((1, 3, 48, 64), 2.0),
    ],
)
def test_rejects_bad_images(policy, image: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        policy.select_action({CAMERA: image, "task": [INSTRUCTION]})


def test_requires_task(policy) -> None:
    with pytest.raises(ValueError, match="navigation task"):
        policy.select_action(batch(""))


def test_config_only_checkpoint_roundtrip(policy, tmp_path) -> None:
    policy.save_pretrained(tmp_path)
    restored = LightNavPolicy.from_pretrained(tmp_path)
    assert restored.config.server_url == policy.config.server_url
    assert restored.config.action_feature_names == ["x.vel", "y.vel", "theta.vel"]
    pre, post = make_pre_post_processors(restored.config, pretrained_path=tmp_path)
    assert pre(batch())[CAMERA].shape == (1, 3, 48, 64)
    assert torch.equal(post(torch.zeros(1, 3)), torch.zeros(1, 3))


@pytest.mark.dataset
@pytest.mark.hardware
def test_rollout_drives_only_policy_base_and_holds_arm(policy, server, monkeypatch) -> None:
    pytest.importorskip("datasets")
    pytest.importorskip("deepdiff")
    from lerobot.lerobot_types import TransitionKey
    from lerobot.rollout import RolloutConfig, context as rollout_context
    from lerobot.rollout.strategies.core import send_next_action
    from lerobot.utils.action_interpolator import ActionInterpolator
    from tests.mocks.mock_robot import MockRobot, MockRobotConfig
    from tests.mocks.mock_teleop import MockTeleopConfig

    class MobileRobot(MockRobot):
        action_features = dict.fromkeys(["arm_motor_1.pos", "x.vel", "y.vel", "theta.vel"], float)
        observation_features = {**action_features, "front": (48, 64, 3)}

        def get_observation(self):
            return {
                "arm_motor_1.pos": 2.0,
                "x.vel": 0.0,
                "y.vel": 0.0,
                "theta.vel": 0.0,
                "front": red_frame(),
            }

        def send_action(self, action):
            self.sent = action
            return action

    robot = MobileRobot(MockRobotConfig(n_motors=1))
    monkeypatch.setattr(rollout_context, "make_robot_from_config", lambda cfg: robot)
    cfg = RolloutConfig(
        robot=robot.config,
        teleop=MockTeleopConfig(n_motors=1, random_values=False, static_values=[3.0]),
        policy=policy.config,
        task=INSTRUCTION,
        return_to_initial_position=False,
    )
    ctx = rollout_context.build_rollout_context(cfg, threading.Event())
    engine = ctx.policy.inference
    ctx.hardware.teleop.get_action = Mock(
        side_effect=AssertionError("Policy rollout must not read human commands")
    )
    entered, release = threading.Event(), threading.Event()

    def reply(data):
        entered.set()
        assert release.wait(5)
        return prediction((0.2, 0, 0))

    server.reply = reply
    try:
        engine.start()
        engine.reset()
        assert ctx.data.ordered_action_keys == ["x.vel", "y.vel", "theta.vel"]
        assert ctx.data.dataset_features["action"]["names"] == list(robot.action_features)
        interp = ActionInterpolator(multiplier=1)
        obs = robot.get_observation()
        first = send_next_action(obs, obs, ctx, interp)
        assert first[TransitionKey.ACTION]["arm_motor_1.pos"] == 2.0
        assert robot.sent["x.vel"] == 0
        assert entered.wait(5)
        obs["arm_motor_1.pos"] = 1.0  # Simulate arm sag; the held target must stay latched.
        second = send_next_action(obs, obs, ctx, interp)
        assert second[TransitionKey.ACTION]["arm_motor_1.pos"] == 2.0
        assert server.actions().count("next") == 1
        release.set()
        wait_until(lambda: ctx.policy.policy.last_prediction is not None)
        third = send_next_action(obs, obs, ctx, interp)
        assert third[TransitionKey.ACTION]["x.vel"] == pytest.approx(0.2)
        assert robot.sent["arm_motor_1.pos"] == 2.0
        engine.set_task("Turn left")
        fourth = send_next_action(obs, obs, ctx, interp)
        assert fourth[TransitionKey.ACTION]["x.vel"] == 0
        ctx.hardware.teleop.get_action.assert_not_called()
        ctx.processors.held_joint_processor.reset()
        fifth = send_next_action(obs, obs, ctx, interp)
        assert fifth[TransitionKey.ACTION]["arm_motor_1.pos"] == 1.0
        worker = ctx.policy.policy._worker
    finally:
        release.set()
        engine.stop()
        ctx.hardware.teleop.disconnect()
        robot.disconnect()
    assert not worker.is_alive()


@pytest.mark.dataset
def test_rollout_cli_registers_lightnav_policy() -> None:
    pytest.importorskip("datasets")
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_rollout",
            "--robot.type=lekiwi_client",
            "--policy.type=lightnav",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in (
        "--policy.server_url",
        "--policy.camera_key",
    ):
        assert flag in result.stdout

    assert "--teleop_action_keys" not in result.stdout
    assert "--teleop_action_prefix" not in result.stdout
