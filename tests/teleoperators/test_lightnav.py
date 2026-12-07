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

"""LightNav client against a fake lightnav-serve speaking its WebSocket protocol."""

import base64
import json
import math
import threading
import time
from dataclasses import dataclass

import cv2
import draccus
import numpy as np
import pytest

pytest.importorskip("websockets")
from websockets.sync.server import serve  # noqa: E402

from lerobot.processor import make_default_teleop_action_processor  # noqa: E402
from lerobot.teleoperators import TeleoperatorConfig  # noqa: E402
from lerobot.teleoperators.composite import CompositeTeleoperator  # noqa: E402
from lerobot.teleoperators.lightnav import LightNavTeleop, LightNavTeleopConfig  # noqa: E402
from lerobot.teleoperators.lightnav.teleop_lightnav import limit_velocity, waypoint_velocity  # noqa: E402
from lerobot.teleoperators.utils import make_teleoperator_from_config  # noqa: E402
from tests.mocks.mock_teleop import MockTeleop, MockTeleopConfig  # noqa: E402

BASE = ("x.vel", "y.vel", "theta.vel")
ARM = ("arm_shoulder.pos", "arm_gripper.pos")
STOPPED = dict.fromkeys(BASE, 0.0)
INSTRUCTION = "Go to the chair on your right and stop."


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


@pytest.fixture
def server():
    server = FakeLightNavServer(lambda data: prediction((0.2, 0.1, 0.1)))
    yield server
    server.close()


def make_teleop(server, **overrides):
    # One-second rows keep the first waypoint active for the whole test.
    config = LightNavTeleopConfig(server_url=server.url, instruction=INSTRUCTION, waypoint_dt_s=1.0)
    for key, value in overrides.items():
        setattr(config, key, value)
    return LightNavTeleop(config)


@pytest.fixture
def teleop(server):
    teleop = make_teleop(server)
    teleop.connect()
    yield teleop
    if teleop.is_connected:
        teleop.disconnect()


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


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"instruction": " "}, "instruction"),
        ({"server_url": "http://gpu:8050"}, "ws://"),
        ({"waypoint_dt_s": 0.0}, "waypoint_dt_s"),
        ({"jpeg_quality": 0}, "jpeg_quality"),
    ],
)
def test_config_rejects_invalid_values(overrides, match):
    with pytest.raises(ValueError, match=match):
        LightNavTeleopConfig(**{"instruction": INSTRUCTION, **overrides})


def test_cli_config_builds_the_teleoperator():
    @dataclass
    class _Config:
        teleop: TeleoperatorConfig

    cfg = draccus.parse(
        _Config,
        args=["--teleop.type=lightnav", f"--teleop.instruction={INSTRUCTION}", "--teleop.camera_key=front"],
    )
    teleop = make_teleoperator_from_config(cfg.teleop)
    assert isinstance(teleop, LightNavTeleop)
    assert teleop.action_features == dict.fromkeys(BASE, float)
    assert teleop.feedback_features == {}


def test_streams_frames_and_follows_the_prediction(server, teleop):
    assert server.actions() == ["login", "reset"]
    assert teleop.get_action() == STOPPED

    teleop.get_action(observation={"front": red_frame(), "arm_shoulder.pos": 0.0})
    wait_until(lambda: teleop.last_prediction is not None)

    request = server.requests[2]
    assert request["action"] == "next"
    assert request["data"]["instruction"] == INSTRUCTION
    jpeg = np.frombuffer(base64.b64decode(request["data"]["image"]), dtype=np.uint8)
    rgb = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert rgb.shape == (48, 64, 3)
    assert rgb[..., 0].mean() > 200 and rgb[..., 2].mean() < 50

    action = teleop.get_action()
    assert action == pytest.approx({"x.vel": 0.2, "y.vel": 0.1, "theta.vel": math.degrees(0.1)})
    assert all(type(value) is float for value in action.values())


def test_non_holonomic_bases_never_strafe(server):
    teleop = make_teleop(server, holonomic=False)
    teleop.connect()
    try:
        teleop.get_action(observation={"front": red_frame()})
        wait_until(lambda: teleop.last_prediction is not None)
        assert teleop.get_action() == pytest.approx(
            {"x.vel": 0.2, "y.vel": 0.0, "theta.vel": math.degrees(0.1)}
        )
    finally:
        teleop.disconnect()


def test_only_the_newest_frame_is_sent_and_one_request_is_in_flight(server):
    release = threading.Event()

    def slow_reply(data):
        release.wait(5.0)
        return prediction((0.2, 0.0, 0.0))

    server.reply = slow_reply
    teleop = make_teleop(server)
    teleop.connect()
    try:
        teleop.get_action(observation={"front": red_frame()})
        wait_until(lambda: len(server.requests) == 3)
        for _ in range(5):
            teleop.get_action(observation={"front": red_frame()})
        release.set()
        wait_until(lambda: len(server.requests) == 4)
        time.sleep(0.05)
        assert [request["data"]["seq"] for request in server.requests[2:]] == [1, 2]
    finally:
        teleop.disconnect()


def test_a_repeated_camera_array_is_sent_once(server, teleop):
    # A camera slower than the loop keeps returning its latest picture, as the same array.
    cached = red_frame()
    for _ in range(5):
        teleop.get_action(observation={"front": cached})
        time.sleep(0.02)
    assert server.actions() == ["login", "reset", "next"]

    teleop.get_action(observation={"front": red_frame()})
    wait_until(lambda: len(server.requests) == 4)
    time.sleep(0.05)
    assert server.actions() == ["login", "reset", "next", "next"]


def test_arrival_latches_a_stop_until_reset_episode(server, teleop):
    server.reply = lambda data: prediction((0.0, 0.0, 0.0), stop=True)
    teleop.get_action(observation={"front": red_frame()})
    wait_until(lambda: teleop.arrived)
    assert teleop.get_action() == STOPPED

    teleop.get_action(observation={"front": red_frame()})
    time.sleep(0.05)
    assert server.actions() == ["login", "reset", "next"]

    server.reply = lambda data: prediction((0.2, 0.0, 0.0))
    teleop.reset_episode("Walk to the leftmost TV in front")
    teleop.get_action(observation={"front": red_frame()})
    wait_until(lambda: teleop.last_prediction is not None)
    assert server.actions() == ["login", "reset", "next", "reset", "next"]
    assert server.requests[-1]["data"]["instruction"] == "Walk to the leftmost TV in front"
    assert not teleop.arrived
    assert teleop.get_action()["x.vel"] == pytest.approx(0.2)


def test_server_errors_keep_the_session(server, teleop):
    replies = iter([{"rc": 500, "msg": "decode failed"}, prediction((0.2, 0.0, 0.0))])
    server.reply = lambda data: next(replies)
    teleop.get_action(observation={"front": red_frame()})
    wait_until(lambda: len(server.requests) == 3)
    teleop.get_action(observation={"front": red_frame()})
    wait_until(lambda: teleop.last_prediction is not None)
    assert teleop.is_connected
    assert teleop.get_action()["x.vel"] == pytest.approx(0.2)


def test_missing_or_malformed_camera_frames_are_rejected(teleop):
    with pytest.raises(KeyError, match="camera_key"):
        teleop.get_action(observation={"wrist": red_frame()})
    with pytest.raises(ValueError, match="uint8"):
        teleop.get_action(observation={"front": red_frame().astype(np.float32)})


class FakeMobileRobot:
    name = "fake_mobile"
    record_sent_action: bool = False
    action_features = dict.fromkeys(ARM + BASE, float)
    observation_features = action_features


def test_drives_a_mobile_base_and_stops_it_when_the_server_goes_away(server, teleop):
    mobile = CompositeTeleoperator([(teleop, "")])
    processor = make_default_teleop_action_processor(mobile, FakeMobileRobot())
    observation = {"arm_shoulder.pos": 10.0, "arm_gripper.pos": 50.0, **STOPPED, "front": red_frame()}
    assert mobile.action_features == dict.fromkeys(BASE, float)

    mobile.get_action_with_observation(observation=observation)
    wait_until(lambda: teleop.last_prediction is not None)
    action = processor((mobile.get_action_with_observation(observation=observation), observation))
    assert action["arm_shoulder.pos"] == 10.0 and action["arm_gripper.pos"] == 50.0
    assert action["x.vel"] == pytest.approx(0.2)

    server.drop.set()
    mobile.get_action_with_observation(observation={**observation, "front": red_frame()})
    wait_until(lambda: not teleop.is_connected)
    action = processor((mobile.get_action_with_observation(observation=observation), observation))
    assert {key: action[key] for key in BASE} == STOPPED
    assert action["arm_shoulder.pos"] == 10.0 and action["arm_gripper.pos"] == 50.0


def test_leader_keeps_responding_after_lightnav_disconnects(server, teleop, tmp_path):
    leader = MockTeleop(
        MockTeleopConfig(
            n_motors=2, random_values=False, static_values=[12.0, 34.0], calibration_dir=tmp_path
        )
    )
    leader.motors = ["shoulder", "gripper"]
    leader.connect()
    mobile = CompositeTeleoperator([(teleop, ""), (leader, "arm_")])
    processor = make_default_teleop_action_processor(mobile, FakeMobileRobot())
    observation = {"arm_shoulder.pos": 10.0, "arm_gripper.pos": 50.0, **STOPPED, "front": red_frame()}
    try:
        mobile.get_action_with_observation(observation=observation)
        wait_until(lambda: teleop.last_prediction is not None)
        assert (
            processor((mobile.get_action_with_observation(observation=observation), observation))["x.vel"] > 0
        )
        server.drop.set()
        mobile.get_action_with_observation(observation={**observation, "front": red_frame()})
        wait_until(lambda: not teleop.is_connected)
        leader.config.static_values = [20.0, 40.0]
        action = processor((mobile.get_action_with_observation(observation=observation), observation))
        assert action == {**STOPPED, "arm_shoulder.pos": 20.0, "arm_gripper.pos": 40.0}
    finally:
        mobile.disconnect()


def test_response_timeout_stops_a_running_chunk(server, teleop):
    teleop.config.response_timeout_s = 0.1
    teleop.get_action_with_observation({"front": red_frame()})
    wait_until(lambda: teleop.last_prediction is not None)
    assert teleop.get_action()["x.vel"] > 0
    release = threading.Event()

    def stalled_reply(data):
        release.wait(2.0)
        return prediction((0.2, 0.0, 0.0))

    server.reply = stalled_reply
    try:
        teleop.get_action_with_observation({"front": red_frame()})
        wait_until(lambda: not teleop.is_connected)
        assert teleop.get_action() == STOPPED
    finally:
        release.set()


@pytest.mark.dataset
@pytest.mark.hardware
@pytest.mark.parametrize("command", ["teleoperate", "record"])
def test_control_loops_deliver_camera_observations(server, teleop, command):
    pytest.importorskip("datasets")
    pytest.importorskip("deepdiff")
    from lerobot.processor import make_default_processors
    from lerobot.scripts.lerobot_record import record_loop
    from lerobot.scripts.lerobot_teleoperate import teleop_loop

    class Robot(FakeMobileRobot):
        def __init__(self):
            self.sent = []
            self.frame = red_frame()

        def get_observation(self):
            return {"arm_shoulder.pos": 10.0, "arm_gripper.pos": 50.0, **STOPPED, "front": self.frame}

        def send_action(self, action):
            self.sent.append(action)
            # Synchronize with the fake server so the next control tick can exercise its prediction.
            wait_until(lambda: teleop.last_prediction is not None)
            return action

    robot = Robot()
    mobile = CompositeTeleoperator([(teleop, "")])
    processors = make_default_processors(mobile, robot)
    kwargs = {
        "robot": robot,
        "teleop": mobile,
        "fps": 30,
        "teleop_action_processor": processors[0],
        "robot_action_processor": processors[1],
        "robot_observation_processor": processors[2],
    }
    if command == "teleoperate":
        teleop_loop(**kwargs, duration=0.15)
    else:
        record_loop(**kwargs, events={"exit_early": False}, control_time_s=0.15)
    assert "next" in server.actions()
    assert any(action["x.vel"] > 0 for action in robot.sent)
    assert all(action["arm_shoulder.pos"] == 10.0 for action in robot.sent)


def test_pause_discards_a_late_reply_and_new_goal_reuses_the_latest_camera(server, teleop):
    release = threading.Event()
    replied = threading.Event()

    def slow_reply(data):
        release.wait(5)
        replied.set()
        return prediction((0.2, 0.0, 0.0))

    server.reply = slow_reply
    frame = red_frame()
    try:
        teleop.get_action_with_observation({"front": frame})
        wait_until(lambda: server.actions().count("next") == 1)
        teleop.pause()
        release.set()
        assert replied.wait(5)
        # A reset round-trip confirms the old prediction was handled and discarded.
        teleop.reset_episode("Go to the door", paused=True)
        wait_until(lambda: server.actions().count("reset") == 2)
        assert teleop.last_prediction is None
        assert teleop.get_action_with_observation({"front": frame}) == STOPPED
        assert server.actions().count("next") == 1

        server.reply = lambda data: prediction((0.1, 0.0, 0.0))
        teleop.reset_episode()
        teleop.get_action_with_observation({"front": frame})
        wait_until(lambda: teleop.last_prediction is not None)
        assert server.requests[-1]["data"]["instruction"] == "Go to the door"
        assert teleop.get_action()["x.vel"] == pytest.approx(0.1)
    finally:
        release.set()


def test_changing_goal_during_prediction_discards_the_old_action(server, teleop):
    release = threading.Event()

    def reply(data):
        if data["instruction"] == INSTRUCTION:
            release.wait(5)
            return prediction((0.2, 0.0, 0.0), stop=True)
        return prediction((0.1, 0.0, 0.0))

    server.reply = reply
    try:
        teleop.get_action_with_observation({"front": red_frame()})
        wait_until(lambda: server.actions().count("next") == 1)
        teleop.reset_episode("Go to the door")
        assert teleop.get_action_with_observation({"front": red_frame()}) == STOPPED
        release.set()
        wait_until(lambda: teleop.last_prediction is not None)
        assert not teleop.arrived
        assert teleop.get_action()["x.vel"] == pytest.approx(0.1)
        assert server.actions() == ["login", "reset", "next", "reset", "next"]
    finally:
        release.set()
