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

"""Robot server: limits, control ownership, holding, client loss, faults and episode recording."""

import math
import re
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import get_args, get_type_hints

import draccus
import numpy as np
import pytest

# The server records with LeRobotDataset: without the `dataset` extra, this module is skipped.
pytest.importorskip("datasets")

from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.envs import EnvClientConfig
from lerobot.envs.configs import HubEnvConfig
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robot_server import (
    CheckResult,
    EpisodeResult,
    EpisodeStart,
    MoveOutcome,
    MoveResult,
    MoveStatus,
    Observation,
    PolicyResult,
    RobotClient,
    RobotDescriptor,
    RunOutcome,
    StopResult,
    Verdict,
)
from lerobot.robot_server.server import JointLimit, RobotServer, RobotServerConfig
from lerobot.robots import Robot, RobotConfig
from lerobot.robots.sim_robot import SimRobotConfig
from lerobot.robots.so_follower import SO101FollowerConfig
from lerobot.transport.protocol import ErrorCode, ProtocolError
from lerobot.transport.zenoh import TransportError, ZenohConfig
from lerobot.utils.constants import SUCCESS
from tests.fixtures.arm_urdf import ARM_ACTIONS, ARM_FPS, ARM_START, ARM_URDF, arm_config
from tests.fixtures.sim_server import free_port, serve_toy
from tests.fixtures.toy_env import ToyEnvConfig

pytestmark = pytest.mark.dataset

FPS = 50
LIMITS = {
    "a.pos": JointLimit(min=-10, max=10, max_velocity=10),
    "b.pos": JointLimit(min=-10, max=10, max_velocity=20),
}


@RobotConfig.register_subclass("follower_stub")
@dataclass
class FollowerStubConfig(RobotConfig):
    # Raise on every command, like a robot whose bus stopped answering.
    fail: bool = False
    # False: each action is a position change, like in a delta-action sim.
    position_hold: bool = True
    joints: tuple[str, ...] = ("a.pos", "b.pos")
    # Range a joint can reach, like when an object is in the way.
    reach: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Added to the first joint at every command, like a joint that never settles.
    creep: float = 0.0
    # How far each joint settles short of its target, like a joint holding the arm's weight.
    sag: dict[str, float] = field(default_factory=dict)
    # False: the motors do not match the calibration file.
    calibrated: bool = True
    # Where each joint starts, like an arm left where it was switched off.
    start: dict[str, float] = field(default_factory=dict)
    # Range the driver clamps each action to, and reports as sent, like a driver with its own limits.
    clamp: dict[str, tuple[float, float]] = field(default_factory=dict)


class FollowerStub(Robot):
    """A two-joint arm that reaches each position target at once, with one tiny camera."""

    config_class = FollowerStubConfig
    name = "follower_stub"

    def __init__(self, config: FollowerStubConfig):
        super().__init__(config)
        self.config = config
        self.supports_position_hold = config.position_hold
        self.position = {**dict.fromkeys(config.joints, 0.0), **config.start}
        self.drift = 0.0
        self.sent: list[dict[str, float]] = []
        self._connected = False

    @cached_property
    def observation_features(self) -> dict:
        return {**dict.fromkeys(self.config.joints, float), "front": (4, 4, 3)}

    @cached_property
    def action_features(self) -> dict:
        return dict.fromkeys(self.config.joints, float)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        self._connected = True

    @property
    def is_calibrated(self) -> bool:
        return self.config.calibrated

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_observation(self) -> RobotObservation:
        return {**self.position, "front": np.full((4, 4, 3), 7, dtype=np.uint8)}

    def send_action(self, action: RobotAction) -> RobotAction:
        if self.config.fail:
            raise RuntimeError("bus timeout")
        for joint, (low, high) in self.config.clamp.items():
            action[joint] = min(max(action[joint], low), high)
        self.sent.append(dict(action))
        for joint, value in action.items():
            low, high = self.config.reach.get(joint, (-math.inf, math.inf))
            self.position[joint] = min(max(value, low), high) - self.config.sag.get(joint, 0.0)
        self.drift += self.config.creep
        self.position[self.config.joints[0]] += self.drift
        return action

    def disconnect(self) -> None:
        self._connected = False


@pytest.fixture
def zenoh_endpoint():
    # Live-server tests need the `remote` extra.
    pytest.importorskip("zenoh")
    pytest.importorskip("msgpack")
    return f"tcp/127.0.0.1:{free_port()}"


@contextmanager
def running(config: RobotServerConfig):
    """Serve `config` on a background thread until the block ends."""
    server = RobotServer(config)
    errors: list[BaseException] = []

    def target() -> None:
        try:
            server.serve()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=target)
    thread.start()
    assert server.ready.wait(5), errors
    try:
        yield server
    finally:
        server.stop()
        thread.join(10)
        assert not thread.is_alive()
        assert not errors, errors


# The toy sim, taking position targets at 20 Hz, with long enough episodes.
TOY = ToyEnvConfig(position=True, max_episode_steps=1000)
TOY_FPS = 20
TOY_LIMITS = {
    joint: JointLimit(min=-0.9, max=0.9, max_velocity=1.0, tolerance=0.01) for joint in ("x.pos", "y.pos")
}
# The toy sim's one task, which start_episode names to have the sim judge the attempt.
TOY_TASK = "reach/0"


def make_config(endpoint: str, **overrides) -> RobotServerConfig:
    values = {
        "robot": FollowerStubConfig(),
        "limits": dict(LIMITS),
        "fps": FPS,
        "zenoh": ZenohConfig(listen_endpoints=[endpoint]),
        "initial_presence_timeout_s": 1,
    }
    return RobotServerConfig(**{**values, **overrides})


def wait_for(condition, timeout_s: float = 3) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def test_client_import_needs_no_torch():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch'] = None; from lerobot.robot_server import RobotClient",
        ],
        check=True,
    )


def test_a_client_without_a_server_says_how_to_start_one(zenoh_endpoint):
    with pytest.raises(ConnectionError, match="start one with lerobot-robot-server"):
        RobotClient(zenoh_endpoint, timeout_s=1).connect()


@pytest.mark.parametrize(
    "limits, message",
    [
        ({"a.pos": LIMITS["a.pos"]}, "missing \\['b.pos'\\]"),
        ({**LIMITS, "c.pos": LIMITS["a.pos"]}, "unknown \\['c.pos'\\]"),
    ],
)
def test_the_server_needs_one_limit_per_action(zenoh_endpoint, limits, message):
    server = RobotServer(make_config(zenoh_endpoint, limits=limits))
    with pytest.raises(ValueError, match=message):
        server.serve()
    assert not server.robot.is_connected


def test_the_server_rejects_a_robot_that_takes_no_position_targets(zenoh_endpoint):
    server = RobotServer(make_config(zenoh_endpoint, robot=FollowerStubConfig(position_hold=False)))
    with pytest.raises(ValueError, match="supports_position_hold"):
        server.serve()
    assert not server.robot.is_connected
    assert server.robot.sent == []


def test_an_uncalibrated_robot_is_rejected_before_serving(zenoh_endpoint):
    server = RobotServer(make_config(zenoh_endpoint, robot=FollowerStubConfig(calibrated=False)))
    with pytest.raises(RuntimeError, match="run lerobot-calibrate first"):
        server.serve()
    assert not server.robot.is_connected
    assert server.robot.sent == []


def test_the_so101_tabletop_sim_example_config_parses():
    path = Path(__file__).parents[2] / "examples" / "robot_server" / "so101_tabletop_sim.yaml"
    config = draccus.parse(RobotServerConfig, config_path=str(path), args=[])
    assert isinstance(config.robot, SimRobotConfig) and isinstance(config.robot.env, HubEnvConfig)
    assert "@" in config.robot.env.hub_path  # pinned to the revision a reader reviewed
    assert not config.robot.env.trust_remote_code  # consent is given on the command line
    joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    assert list(config.limits) == [f"{joint}.pos" for joint in joints]


def test_the_so101_follower_example_config_parses(tmp_path):
    examples = Path(__file__).parents[2] / "examples" / "robot_server"
    path = examples / "so101_follower.yaml"
    config = draccus.parse(RobotServerConfig, config_path=str(path), args=[])
    assert isinstance(config.robot, SO101FollowerConfig)
    assert config.end_effector is None  # move_to is opt-in: it needs the kinematics extra
    sim = draccus.parse(RobotServerConfig, config_path=str(examples / "so101_tabletop_sim.yaml"), args=[])
    # Same ranges and speeds as the simulation. Tolerances differ: real joints settle short under the arm's weight.
    ranges = {action: (limit.min, limit.max, limit.max_velocity) for action, limit in config.limits.items()}
    assert ranges == {
        action: (limit.min, limit.max, limit.max_velocity) for action, limit in sim.limits.items()
    }
    # The commented end_effector section is valid once uncommented.
    text = path.read_text()
    start = text.index("# end_effector:")
    uncommented = tmp_path / "so101_follower.yaml"
    uncommented.write_text(text[:start] + re.sub(r"(?m)^# ", "", text[start:]))
    config = draccus.parse(RobotServerConfig, config_path=str(uncommented), args=[])
    assert config.end_effector is not None and config.end_effector.target_frame_name == "gripper_frame_link"


@pytest.mark.parametrize(
    "joints, reach, target, outcome, reason",
    [
        # Within the default tolerance of 2.
        (("a.pos", "b.pos"), {"a.pos": (-10, 3)}, {"a.pos": 4.0}, MoveOutcome.REACHED, ""),
        (("a.pos", "b.pos"), {"a.pos": (-10, 0.5)}, {"a.pos": 4.0}, MoveOutcome.BLOCKED, "a.pos stopped 3.5"),
        (
            ("a.pos", "gripper.pos"),
            {"gripper.pos": (-10, 0.5)},
            {"gripper.pos": 4.0},
            MoveOutcome.CONTACT,
            "",
        ),
        # A joint limit in the stub can produce contact even without an object.
        (
            ("a.pos", "gripper.pos"),
            {"gripper.pos": (-0.5, 10)},
            {"gripper.pos": -4.0},
            MoveOutcome.CONTACT,
            "gripper.pos stopped 3.5",
        ),
        # A blocked joint is never reported as a grasp, even when the gripper stopped short too.
        (
            ("a.pos", "gripper.pos"),
            {"a.pos": (-10, 0.5), "gripper.pos": (-10, 0.5)},
            {"a.pos": 4.0, "gripper.pos": 4.0},
            MoveOutcome.BLOCKED,
            "a.pos stopped 3.5",
        ),
    ],
)
def test_a_move_answers_once_the_robot_settles_and_says_where(
    zenoh_endpoint, joints, reach, target, outcome, reason
):
    limits = {joint: JointLimit(min=-10, max=10, max_velocity=10) for joint in joints}
    config = make_config(zenoh_endpoint, robot=FollowerStubConfig(joints=joints, reach=reach), limits=limits)
    with running(config), RobotClient(zenoh_endpoint) as client:
        result = client.move_joints(target, timeout_s=2)
    assert result["status"] == MoveStatus.COMPLETED
    assert result["outcome"] == outcome
    assert reason in result["reason"]


def test_a_robot_still_moving_when_the_move_runs_out_of_time_times_out(zenoh_endpoint):
    config = make_config(zenoh_endpoint, robot=FollowerStubConfig(creep=0.05))
    with running(config), RobotClient(zenoh_endpoint) as client:
        started = time.monotonic()
        result = client.move_joints({"b.pos": 1.0}, timeout_s=0.5)
        elapsed = time.monotonic() - started
    assert result["status"] == MoveStatus.COMPLETED
    assert result["outcome"] == MoveOutcome.TIMED_OUT
    assert "a.pos" in result["reason"]
    assert 0.5 <= elapsed < 1.5


def test_limits_must_be_a_range_with_a_positive_speed():
    with pytest.raises(ValueError, match="min < max"):
        RobotServerConfig(robot=FollowerStubConfig(), limits={"a.pos": JointLimit(1, 0, 1)})
    with pytest.raises(ValueError, match="min < max"):
        RobotServerConfig(robot=FollowerStubConfig(), limits={"a.pos": JointLimit(0, 1, 0)})
    with pytest.raises(ValueError, match="positive tolerance"):
        RobotServerConfig(robot=FollowerStubConfig(), limits={"a.pos": JointLimit(0, 1, 1, tolerance=0)})


def test_a_move_stays_under_the_max_velocities_and_holds_its_target(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        descriptor = client.descriptor
        assert descriptor.keys() == RobotDescriptor.__required_keys__
        assert descriptor["protocol_version"] == 3
        assert descriptor["joints"] == ["a.pos", "b.pos"]
        assert descriptor["cameras"] == {"front": [4, 4, 3]}
        assert descriptor["limits"]["a.pos"] == {"min": -10, "max": 10, "max_velocity": 10, "tolerance": 2.0}

        result = client.move_joints({"a.pos": 1.0, "b.pos": -1.0}, timeout_s=2)
        assert result["status"] == MoveStatus.COMPLETED
        assert result["outcome"] == MoveOutcome.REACHED
        assert MoveResult.__required_keys__ <= result.keys() <= MoveResult.__annotations__.keys()
        assert result["state"] == {"a.pos": 1.0, "b.pos": -1.0}
        # a.pos needs 0.1 s at 10 units/s, so both joints move together over five steps at 50 Hz.
        sent = np.array([[action["a.pos"], action["b.pos"]] for action in server.robot.sent])
        steps = np.abs(np.diff(sent, axis=0))
        assert steps.max(axis=0) == pytest.approx([10 / FPS, 1 / 5], abs=1e-9)
        assert (steps <= np.array([10, 20]) / FPS + 1e-9).all()

        # Between calls the robot keeps receiving the last target.
        count = len(server.robot.sent)
        wait_for(lambda: len(server.robot.sent) > count + 5)
        assert server.robot.sent[-1] == {"a.pos": 1.0, "b.pos": -1.0}

        obs = client.observe()
        assert obs["state"] == {"a.pos": 1.0, "b.pos": -1.0}
        assert Observation.__required_keys__ <= obs.keys() <= Observation.__annotations__.keys()
        assert obs["images"]["front"].shape == (4, 4, 3)
        assert client.observe(cameras=[])["images"] == {}
        with pytest.raises(ProtocolError) as error:
            client.observe(cameras=["wrist"])
        assert error.value.code is ErrorCode.INCOMPATIBLE


@pytest.mark.parametrize(
    "target, timeout_s, reason",
    [
        ({"a.pos": 11.0}, 2, "a.pos target 11 is outside its limit \\[-10, 10\\]"),
        ({"c.pos": 0.0}, 2, "Unknown action 'c.pos'"),
        ({"a.pos": "up"}, 2, "must be a finite number"),
        ({"a.pos": 10.0}, 0.5, "takes 1.00 s at the speed limits"),
    ],
)
def test_a_rejected_move_names_its_reason_and_moves_nothing(zenoh_endpoint, target, timeout_s, reason):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        result = client.move_joints(target, timeout_s=timeout_s)
        assert result["status"] == MoveStatus.REJECTED
        assert re.search(reason, result["reason"]), result["reason"]
        assert all(action == {"a.pos": 0.0, "b.pos": 0.0} for action in server.robot.sent)


def test_one_client_holds_the_robot_until_it_closes(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)):
        first = RobotClient(zenoh_endpoint)
        first.connect()
        second = RobotClient(zenoh_endpoint)
        with pytest.raises(ProtocolError) as error:
            second.connect()
        assert error.value.code is ErrorCode.BUSY
        # A rejected client closes its own connection: `with RobotClient()` never reaches close().
        with pytest.raises(TransportError):
            _ = second.transport.session
        first.close()
        with RobotClient(zenoh_endpoint) as third:
            assert third.observe(cameras=[])["state"] == {"a.pos": 0.0, "b.pos": 0.0}


def test_stop_ends_a_move_and_the_robot_holds_the_last_trajectory_point(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        results = []
        mover = threading.Thread(
            target=lambda: results.append(client.move_joints({"a.pos": 10.0}, timeout_s=5))
        )
        mover.start()
        wait_for(lambda: len(server.robot.sent) > 0 and server.robot.sent[-1]["a.pos"] > 0.5)
        assert client.stop()["cancelled"] is True
        mover.join(5)
        assert results[0]["status"] == MoveStatus.CANCELLED
        held = results[0]["target"]
        assert 0 < held["a.pos"] < 10
        count = len(server.robot.sent)
        wait_for(lambda: len(server.robot.sent) > count + 5)
        assert server.robot.sent[-1] == held
        assert client.stop()["cancelled"] is False


def test_a_lost_client_frees_the_robot_and_it_stops_receiving_commands(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server:
        lost = RobotClient(zenoh_endpoint)
        lost.connect()
        wait_for(lambda: len(server.robot.sent) > 3)
        # The client goes away without closing its session.
        lost.transport.close()
        wait_for(lambda: not server._session_id)
        count = len(server.robot.sent)
        time.sleep(0.2)
        assert len(server.robot.sent) == count
        with RobotClient(zenoh_endpoint) as client:
            assert client.session_id


def test_a_client_lost_during_a_move_stops_the_robot_where_it_is(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "attempts"
    dataset = DatasetRecordConfig(
        repo_id="local/attempts", root=root, video=False, push_to_hub=False, no_stamp=True
    )
    # a.pos at 2 units/s: the move to 10 takes 5 s.
    limits = {**LIMITS, "a.pos": JointLimit(min=-10, max=10, max_velocity=2)}
    with running(make_config(zenoh_endpoint, limits=limits, dataset=dataset)) as server:
        lost = RobotClient(zenoh_endpoint)
        lost.connect()
        lost.start_episode("reach")

        def move() -> None:
            with suppress(Exception):  # the client's connection closes under its request
                lost.move_joints({"a.pos": 10.0}, timeout_s=10)

        mover = threading.Thread(target=move)
        mover.start()
        wait_for(lambda: len(server.robot.sent) > 0 and server.robot.sent[-1]["a.pos"] > 0.5)
        # The agent's machine sleeps or crashes mid-move.
        lost.transport.close()
        wait_for(lambda: not server._session_id)
        mover.join(15)
        count, held = len(server.robot.sent), server.robot.sent[-1]
        time.sleep(0.2)
        assert len(server.robot.sent) == count  # nothing more is sent: the motors keep the last target
        assert 0 < held["a.pos"] < 10

    recorded = LeRobotDataset("local/attempts", root=root)
    assert recorded.num_episodes == 1  # kept as an attempt
    assert SUCCESS not in recorded.meta.features  # a real robot has no checker


def test_a_robot_fault_stops_commands_and_is_reported(zenoh_endpoint):
    with (
        running(make_config(zenoh_endpoint, robot=FollowerStubConfig(fail=True))) as server,
        RobotClient(zenoh_endpoint) as client,
    ):
        wait_for(lambda: server.fault is not None)
        result = client.move_joints({"a.pos": 1.0}, timeout_s=2)
        assert result["status"] == MoveStatus.FAULT
        assert "bus timeout" in result["reason"]
        with pytest.raises(ProtocolError) as error:
            client.observe()
        assert error.value.code is ErrorCode.EXECUTION


def test_wire_values_match_the_action_types():
    move = get_type_hints(MoveResult)
    policy = get_type_hints(PolicyResult)
    assert set(get_args(move["status"])) == set(MoveStatus)
    assert set(get_args(move["outcome"])) == set(MoveOutcome)
    assert set(get_args(policy["outcome"])) == set(RunOutcome)


def test_stop_invalidates_the_observation_and_the_episode_result_can_be_replayed(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        started = client.start_episode("reach")
        assert started.keys() == EpisodeStart.__required_keys__
        old = client.observe(cameras=[])
        stopped = client.stop()
        assert stopped.keys() == StopResult.__required_keys__
        assert stopped["observation_id"] > old["observation_id"]
        rejected = client.move_joints({"a.pos": 1.0}, observation_id=old["observation_id"])
        assert rejected.keys() == MoveResult.__required_keys__
        assert rejected["status"] == MoveStatus.REJECTED
        checked = client.check()
        assert checked.keys() == CheckResult.__required_keys__
        ended = client.end_episode(claim=True)
        assert ended.keys() == EpisodeResult.__required_keys__
        assert ended["verdict"].keys() == Verdict.__required_keys__
        assert ended["verdict"] == checked["verdict"]
        assert ended["claim"] is True and ended["verdict"]["success"] is None
        assert client.end_episode(episode_id=started["episode_id"], claim=True) == ended


def test_without_a_dataset_episodes_record_nothing(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        started = client.start_episode("reach")
        assert started == {
            "episode_id": started["episode_id"],
            "episode_index": None,
            "recording": False,
            "reset": True,
            "scene": None,
            "task": "reach",
            "task_id": None,
        }
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach")
        assert error.value.code is ErrorCode.BUSY
        # A real robot has no checker: the verdict is unknown.
        assert client.end_episode() == {
            "episode_id": started["episode_id"],
            "episode_index": None,
            "frames": 0,
            "verdict": {"success": None, "progress": None, "source": "unverified"},
            "claim": None,
            "ended_by": "client",
            "save_error": None,
        }


def test_episodes_are_recorded_at_the_control_rate_with_their_verdict(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "attempts"
    dataset = DatasetRecordConfig(
        repo_id="local/attempts", root=root, video=False, push_to_hub=False, no_stamp=True
    )
    with running(make_config(zenoh_endpoint, dataset=dataset)), RobotClient(zenoh_endpoint) as client:
        assert client.descriptor["records_episodes"]
        started = client.start_episode("reach")
        assert started == {
            "episode_id": started["episode_id"],
            "episode_index": 0,
            "recording": True,
            "reset": True,
            "scene": None,
            "task": "reach",
            "task_id": None,
        }
        moved = client.move_joints({"a.pos": 1.0}, timeout_s=2)
        assert moved["frame_index"] is not None
        # Thinking pauses are recorded too.
        time.sleep(0.1)
        first = client.end_episode(claim=True)
        # A real robot has no checker: the claim is kept beside an unknown verdict.
        assert (
            first["verdict"] == {"success": None, "progress": None, "source": "unverified"}
            and first["claim"] is True
        )
        assert first["episode_index"] == 0
        assert first["frames"] >= 5 + 0.1 * FPS / 2
        client.start_episode("reach")
        client.move_joints({"b.pos": 1.0}, timeout_s=2)
        # A session that closes during an episode keeps it as a failed attempt.

    recorded = LeRobotDataset("local/attempts", root=root)
    assert recorded.num_episodes == 2
    assert recorded.meta.features["action"]["names"] == ["a.pos", "b.pos"]
    frames = [recorded[i] for i in range(recorded.num_frames)]
    by_episode: dict[int, list] = {}
    for frame in frames:
        by_episode.setdefault(int(frame["episode_index"]), []).append(frame)
    assert len(by_episode[0]) == first["frames"]
    assert SUCCESS not in recorded.meta.features  # unknown is never written as a failure
    for episode in (0, 1):
        assert by_episode[episode][0]["task"] == "reach"
    # The action recorded is the target sent, so the first episode ends holding a.pos = 1.
    assert float(by_episode[0][-1]["action"][0]) == pytest.approx(1.0)
    # A reply's frame_index is the frame its observation was saved as.
    state = by_episode[0][moved["frame_index"]]["observation.state"]
    assert state.tolist() == pytest.approx([moved["state"]["a.pos"], moved["state"]["b.pos"]])


def test_end_episode_waits_for_a_save_longer_than_other_requests(zenoh_endpoint, tmp_path, monkeypatch):
    dataset = DatasetRecordConfig(
        repo_id="local/attempts", root=tmp_path / "attempts", video=False, push_to_hub=False, no_stamp=True
    )
    with (
        running(make_config(zenoh_endpoint, dataset=dataset)) as server,
        RobotClient(zenoh_endpoint, timeout_s=1) as client,
    ):
        save = server.dataset.save_episode

        def slow_save() -> None:  # Encoding a long episode's videos takes this long.
            time.sleep(1.5)
            save()

        monkeypatch.setattr(server.dataset, "save_episode", slow_save)
        client.start_episode("reach")
        client.move_joints({"a.pos": 1.0}, timeout_s=2)
        assert client.end_episode(claim=True)["episode_index"] == 0
        client.start_episode("reach")
        with pytest.raises(TimeoutError):
            client.end_episode(timeout_s=0.5)


def hold_still(server: RobotServer, monkeypatch, step_s: float = 0.0) -> None:
    """Give `server` a policy that holds the target, on a robot whose every step takes `step_s` longer."""
    server.policy = SimpleNamespace(reset=lambda: None, set_task=lambda task: None)
    monkeypatch.setattr(server, "_policy_target", lambda: dict(server._target))
    send = server.robot.send_action

    def slow_send(action: RobotAction) -> RobotAction:
        time.sleep(step_s)
        return send(action)

    monkeypatch.setattr(server.robot, "send_action", slow_send)


def test_a_run_slower_than_real_time_answers_within_its_reply_budget(zenoh_endpoint, monkeypatch):
    # The server keeps a request 0.1 s past max_move_s, less than the run below takes.
    monkeypatch.setattr("lerobot.robot_server.server._MOVE_REPLY_MARGIN_S", 0.1)
    with (
        running(make_config(zenoh_endpoint, max_move_s=0.4)) as server,
        RobotClient(zenoh_endpoint, timeout_s=0.5) as client,
    ):
        # 0.4 s of control steps take 2 s, like a sim that records its cameras.
        hold_still(server, monkeypatch, step_s=5 / FPS)
        with pytest.raises(TimeoutError):
            client.run_policy("hold", max_s=0.4)  # waits max_s + timeout_s by default
        stopped = client.stop()
        result = client.run_policy("hold", max_s=0.4, reply_timeout_s=10)

    assert stopped["cancelled"] is True
    assert result["status"] == MoveStatus.COMPLETED and result["outcome"] == RunOutcome.TIME_LIMIT
    assert result["steps"] == 0.4 * FPS


def test_a_lost_reply_times_out_at_its_reply_budget_and_the_robot_is_stopped(zenoh_endpoint, monkeypatch):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        hold_still(server, monkeypatch)
        send = server._send

        def lose_runs(pending, reply) -> None:  # The network drops every run's reply.
            if pending.key.endswith("/run_policy"):
                pending.drop()
            else:
                send(pending, reply)

        monkeypatch.setattr(server, "_send", lose_runs)
        client.start_episode("hold")
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            client.run_policy(max_s=20, reply_timeout_s=0.5)
        waited = time.monotonic() - started
        stopped = client.stop()
        sent = len(server.robot.sent)
        time.sleep(0.1)
        ended = client.end_episode()

    # The budget bounds the wait, not max_s plus the client's 10 s.
    assert 0.5 <= waited < 3
    assert stopped["cancelled"] is True
    assert all(action == server.robot.sent[sent - 1] for action in server.robot.sent[sent:])
    assert ended["ended_by"] == "client"


def test_a_repeated_run_request_takes_over_its_reply(zenoh_endpoint, monkeypatch):
    monkeypatch.setattr("lerobot.robot_server.server._MOVE_REPLY_MARGIN_S", 0.1)
    with (
        running(make_config(zenoh_endpoint, max_move_s=0.4)) as server,
        RobotClient(zenoh_endpoint, timeout_s=0.5) as client,
    ):
        hold_still(server, monkeypatch, step_s=5 / FPS)
        monkeypatch.setattr("lerobot.robot_server.client.uuid.uuid4", lambda: SimpleNamespace(hex="repeated"))
        with pytest.raises(TimeoutError):
            client.run_policy("hold", max_s=0.4, reply_timeout_s=0.2)
        result = client.run_policy("hold", max_s=0.4, reply_timeout_s=10)

    # One run, answered on the repeat, past the server's own margin.
    assert result["status"] == MoveStatus.COMPLETED and result["steps"] == 0.4 * FPS


def test_observations_are_numbered_in_capture_order(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        first = client.observe(cameras=[])
        time.sleep(0.05)
        second = client.observe(cameras=[])
        assert second["observation_id"] > first["observation_id"] > 0
        assert second["timestamp"] > first["timestamp"]
        assert first["frame_index"] is None  # not in a recorded episode
        moved = client.move_joints({"a.pos": 1.0}, timeout_s=2)
        assert moved["observation_id"] > second["observation_id"]


def test_only_a_sim_robot_takes_a_seed(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", seed=3)
        assert error.value.code is ErrorCode.INCOMPATIBLE
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", seed=-1)
        assert error.value.code is ErrorCode.MALFORMED
        assert client.start_episode("reach")["scene"] is None


def test_a_repeated_request_runs_once(zenoh_endpoint, monkeypatch):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        # A client that repeats a request sends it again under the same request ID.
        monkeypatch.setattr("lerobot.robot_server.client.uuid.uuid4", lambda: SimpleNamespace(hex="repeated"))
        first = client.move_joints({"a.pos": 1.0}, timeout_s=2)
        assert client.move_joints({"a.pos": 1.0}, timeout_s=2) == first
        wait_for(lambda: len(server.robot.sent) > 3)
        assert server.robot.position["a.pos"] == 1.0  # the repeat never moved


def test_a_request_id_reused_with_other_arguments_is_refused(zenoh_endpoint, monkeypatch):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        monkeypatch.setattr("lerobot.robot_server.client.uuid.uuid4", lambda: SimpleNamespace(hex="reused"))
        first = client.move_joints({"a.pos": 1.0}, timeout_s=2)
        with pytest.raises(ProtocolError) as error:
            client.move_joints({"a.pos": 5.0}, timeout_s=2)
        assert error.value.code is ErrorCode.MALFORMED and "other arguments" in str(error.value)
        # The refusal replaces nothing: the first request still replays its own reply.
        assert client.move_joints({"a.pos": 1.0}, timeout_s=2) == first
        wait_for(lambda: len(server.robot.sent) > 3)
        assert server.robot.position["a.pos"] == 1.0


def drive(client: RobotClient) -> dict[str, dict]:
    """One unchanged client script: a move, a second of thinking, a rejected move and a stop."""
    episode = client.start_episode("reach", seed=0, task_id=TOY_TASK)
    moved = client.move_joints({"x.pos": 0.5}, timeout_s=3)
    before = client.observe(cameras=[])
    time.sleep(1.0)
    after = client.observe(cameras=[])
    rejected = client.move_joints({"x.pos": 5.0})
    stopped = client.stop()
    saved = client.end_episode(claim=True)
    return {
        "episode": episode,
        "moved": moved,
        "before": before,
        "after": after,
        "rejected": rejected,
        "stopped": stopped,
        "saved": saved,
    }


def test_a_sim_waits_for_the_client_in_process_and_served(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    runs, states = {}, {}
    for where in ("in_process", "served"):
        with ExitStack() as stack:
            env = TOY
            if where == "served":
                _, env_endpoint = stack.enter_context(serve_toy(TOY))
                env = replace(TOY, server=EnvClientConfig(env_endpoint))
            dataset = DatasetRecordConfig(
                repo_id=f"local/{where}", root=tmp_path / where, video=False, push_to_hub=False, no_stamp=True
            )
            endpoint = f"tcp/127.0.0.1:{free_port()}"
            robot = SimRobotConfig(env=env, calibration_dir=tmp_path)
            config = make_config(endpoint, robot=robot, limits=TOY_LIMITS, fps=TOY_FPS, dataset=dataset)
            with running(config), RobotClient(endpoint) as client:
                assert client.descriptor["waits_for_client"]
                runs[where] = drive(client)
        recorded = LeRobotDataset(f"local/{where}", root=tmp_path / where)
        states[where] = np.stack(
            [recorded[i]["observation.state"].numpy() for i in range(recorded.num_frames)]
        )

    for run in runs.values():
        assert run["episode"]["scene"]["seed"] == 0
        assert run["moved"]["outcome"] == MoveOutcome.REACHED
        assert run["moved"]["state"]["x.pos"] == pytest.approx(0.5, abs=0.01)
        assert run["rejected"]["status"] == MoveStatus.REJECTED
        assert run["stopped"]["cancelled"] is False
        # The sim judges the attempt, not the client's claim.
        assert run["saved"]["verdict"] == {"success": False, "progress": 0.0, "source": "environment"}
        assert run["saved"]["claim"] is True
        # The world waited: no step, no observation and no frame while the client thought.
        assert run["after"]["observation_id"] == run["before"]["observation_id"]
    # So the record depends only on the script: same frames in-process and served.
    assert states["in_process"].shape == states["served"].shape
    np.testing.assert_array_equal(states["in_process"], states["served"])


def test_a_real_robot_keeps_running_while_the_client_thinks(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        assert not client.descriptor["waits_for_client"]
        before = client.observe(cameras=[])
        time.sleep(0.5)
        after = client.observe(cameras=[])
    # The server observed and held the robot at every control step meanwhile.
    assert after["observation_id"] - before["observation_id"] >= 5


@pytest.mark.parametrize("x, success", [(1.2, True), (0.5, False)])  # the sim succeeds once x is past 1
def test_a_sim_robot_is_judged_by_its_sim_whatever_the_client_claims(zenoh_endpoint, tmp_path, x, success):
    limits = {joint: replace(limit, min=-1.5, max=1.5) for joint, limit in TOY_LIMITS.items()}
    robot = SimRobotConfig(env=TOY, calibration_dir=tmp_path)
    config = make_config(zenoh_endpoint, robot=robot, limits=limits, fps=TOY_FPS)
    with running(config), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach", seed=0, task_id=TOY_TASK)
        client.move_joints({"x.pos": x}, timeout_s=5)
        ended = client.end_episode(claim=not success)
    assert ended["verdict"] == {"success": success, "progress": float(x >= 1), "source": "environment"}
    assert ended["claim"] is (not success)


def test_a_move_ends_when_the_sim_ends_the_episode(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    limits = {joint: replace(limit, min=-1.5, max=1.5) for joint, limit in TOY_LIMITS.items()}
    robot = SimRobotConfig(env=TOY, calibration_dir=tmp_path)
    root = tmp_path / "ended"
    dataset = DatasetRecordConfig(
        repo_id="local/ended", root=root, video=False, push_to_hub=False, no_stamp=True
    )
    config = make_config(zenoh_endpoint, robot=robot, limits=limits, fps=TOY_FPS, dataset=dataset)
    with running(config), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach", seed=0, task_id=TOY_TASK)
        # The sim succeeds and ends the episode once x is past 1, before the move reaches 1.2.
        moved = client.move_joints({"x.pos": 1.2}, timeout_s=5)
        # The sim waits while the client thinks.
        time.sleep(0.5)
        rejected = client.move_joints({"x.pos": 0.0}, timeout_s=5)
        ended = client.end_episode()

    assert moved["status"] == MoveStatus.COMPLETED
    assert moved["outcome"] == MoveOutcome.EPISODE_END
    assert rejected["status"] == MoveStatus.REJECTED and "end_episode" in rejected["reason"]
    assert ended["verdict"]["success"]
    recorded = LeRobotDataset("local/ended", root=root)
    xs = [float(recorded[i]["observation.state"][0]) for i in range(recorded.num_frames)]
    assert len(xs) == ended["frames"]
    # Nothing is recorded after the sim ends: the last frame is still on its way to 1.2.
    assert xs[-1] > xs[-2]


def arm_server(endpoint: str, tmp_path, with_end_effector: bool = True) -> RobotServerConfig:
    """The stub robot set up as the five-joint test arm, with its end effector unless told otherwise."""
    if with_end_effector:
        pytest.importorskip("placo")  # IK runs on placo, from the `kinematics` extra
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(ARM_URDF)
    return make_config(
        endpoint,
        robot=FollowerStubConfig(joints=tuple(ARM_ACTIONS)),
        limits={a: JointLimit(min=-160, max=160, max_velocity=90, tolerance=0.5) for a in ARM_ACTIONS},
        fps=ARM_FPS,
        end_effector=arm_config(urdf) if with_end_effector else None,
    )


def test_move_to_runs_on_the_server_and_reports_where_it_landed(zenoh_endpoint, tmp_path):
    with running(arm_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as robot:
        assert robot.descriptor["end_effector"]["dimensions"] == ["x", "y", "z", "pitch", "yaw", "roll"]
        robot.move_joints(ARM_START, timeout_s=10)
        start = robot.observe(cameras=[])["end_effector"]

        result = robot.move_to({"z": start["z"] - 0.03}, gripper=0.0, timeout_s=10)
        rejected = robot.move_to({"w": 1.0})
        outside = robot.move_to({"z": -1.0})

    assert result["status"] == MoveStatus.COMPLETED, result.get("reason")
    assert result["outcome"] == MoveOutcome.REACHED
    assert result["end_effector"]["z"] == pytest.approx(start["z"] - 0.03, abs=0.005)
    assert result["error_m"] < 0.005
    assert result["state"]["gripper.pos"] == pytest.approx(0.0, abs=0.5)
    assert rejected["status"] == MoveStatus.REJECTED and "Unknown dimension" in rejected["reason"]
    assert outside["status"] == MoveStatus.REJECTED and "outside end_effector_bounds" in outside["reason"]


def test_move_to_that_stops_short_of_its_target_is_blocked(zenoh_endpoint, tmp_path):
    # Like the SO-101 elbow under the arm's weight: it settles 3 degrees short, inside a joint tolerance of 4.
    config = arm_server(zenoh_endpoint, tmp_path)
    config = replace(
        config,
        robot=replace(config.robot, sag={"elbow.pos": 3.0}),
        limits={action: replace(limit, tolerance=4) for action, limit in config.limits.items()},
    )
    with running(config), RobotClient(zenoh_endpoint) as robot:
        robot.move_joints(ARM_START, timeout_s=10)
        start = robot.observe(cameras=[])["end_effector"]
        result = robot.move_to({"z": start["z"] - 0.03}, timeout_s=10)

    assert result["outcome"] == MoveOutcome.BLOCKED, result
    assert result["error_m"] > 0.005
    assert "end effector stopped" in result["reason"]


def test_move_to_is_rejected_without_an_end_effector(zenoh_endpoint, tmp_path):
    config = arm_server(zenoh_endpoint, tmp_path, with_end_effector=False)
    with running(config), RobotClient(zenoh_endpoint) as robot:
        descriptor = robot.descriptor
        result = robot.move_to({"z": 0.1})

    assert descriptor["end_effector"] is None
    assert result["status"] == MoveStatus.REJECTED and "no end_effector" in result["reason"]


@pytest.fixture(scope="module")
def policy_path(tmp_path_factory) -> Path:
    """A tiny ACT for the stub robot, saved with its processors. Its actions are about 100 for every joint."""
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    path = tmp_path_factory.mktemp("policy")
    config = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 4, 4)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        chunk_size=5,
        n_action_steps=5,
        dim_model=8,
        n_heads=1,
        dim_feedforward=16,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        pretrained_backbone_weights=None,
        device="cpu",
    )
    ACTPolicy(config).save_pretrained(path)
    unit = {"mean": np.zeros(2), "std": np.ones(2)}
    stats = {
        "observation.state": unit,
        "observation.images.front": {"mean": np.full((3, 1, 1), 0.5), "std": np.full((3, 1, 1), 0.5)},
        # With a spread this small, every action lands near the mean, whatever the random weights.
        "action": {"mean": np.full(2, 100.0), "std": np.full(2, 1e-4)},
    }
    for processor in make_pre_post_processors(config, dataset_stats=stats):
        processor.save_pretrained(path)
    return path


def policy_config(path: Path):
    from lerobot.configs import PreTrainedConfig

    return PreTrainedConfig.from_pretrained(path)


def test_run_policy_sends_its_actions_within_the_limits_for_max_s(zenoh_endpoint, policy_path):
    config = make_config(zenoh_endpoint, policy=policy_config(policy_path))
    with running(config) as server, RobotClient(zenoh_endpoint) as client:
        descriptor = client.descriptor
        client.start_episode("reach far")
        result = client.run_policy(max_s=0.5)
        task = server.policy.task
        sent = list(server.robot.sent)

    assert descriptor["policy"] == {"type": "act", "path": str(policy_path), "revision": None}
    assert result["status"] == MoveStatus.COMPLETED and result["outcome"] == RunOutcome.TIME_LIMIT
    assert PolicyResult.__required_keys__ <= result.keys() <= PolicyResult.__annotations__.keys()
    assert result["steps"] == 0.5 * FPS
    # The policy asks for about 100: each joint ramps at its max_velocity and stops at its limit.
    assert result["target"] == {"a.pos": pytest.approx(5.0), "b.pos": pytest.approx(10.0)}
    for previous, action in zip(sent, sent[1:], strict=False):
        for joint, limit in LIMITS.items():
            assert abs(action[joint] - previous[joint]) <= limit.max_velocity / FPS + 1e-9
            assert limit.min <= action[joint] <= limit.max
    assert task == "reach far"  # the episode's task, as no instruction was given


def test_stop_ends_a_policy_run_and_each_run_starts_fresh(zenoh_endpoint, policy_path, monkeypatch):
    from lerobot.inference import SyncInferenceEngine

    resets = []
    reset = SyncInferenceEngine.reset
    monkeypatch.setattr(SyncInferenceEngine, "reset", lambda engine: resets.append(1) or reset(engine))
    config = make_config(zenoh_endpoint, policy=policy_config(policy_path))
    with running(config) as server, RobotClient(zenoh_endpoint) as client:
        results: list[dict] = []
        run = threading.Thread(target=lambda: results.append(client.run_policy("reach", max_s=10)))
        run.start()
        wait_for(lambda: len(server.robot.sent) > 5)
        busy = client.move_joints({"a.pos": 0.0})
        stopped = client.stop()
        run.join(5)
        held = server.robot.sent[-1]
        time.sleep(0.1)
        again = client.run_policy("reach", max_s=0.1)

    assert busy["status"] == MoveStatus.REJECTED and "policy run is executing" in busy["reason"]
    assert stopped["cancelled"] is True
    assert results[0]["status"] == MoveStatus.CANCELLED and results[0]["steps"] < 10 * FPS
    assert results[0]["target"] == held
    assert again["status"] == MoveStatus.COMPLETED and len(resets) == 2


def test_run_policy_is_rejected_without_a_policy_or_with_a_bad_bound(zenoh_endpoint, policy_path):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        descriptor = client.descriptor
        no_policy = client.run_policy("reach", max_s=1)
    config = make_config(zenoh_endpoint, policy=policy_config(policy_path))
    with running(config), RobotClient(zenoh_endpoint) as client:
        too_long = client.run_policy("reach", max_s=1000)
        no_task = client.run_policy(max_s=1)

    assert descriptor["policy"] is None
    assert no_policy["status"] == MoveStatus.REJECTED and "no policy" in no_policy["reason"]
    assert too_long["status"] == MoveStatus.REJECTED and "max_s must be in" in too_long["reason"]
    assert no_task["status"] == MoveStatus.REJECTED and "instruction" in no_task["reason"]


def test_a_policy_for_another_robot_is_rejected_before_the_robot_connects(zenoh_endpoint, policy_path):
    config = make_config(
        zenoh_endpoint,
        robot=FollowerStubConfig(joints=("a.pos", "b.pos", "c.pos")),
        limits={**LIMITS, "c.pos": JointLimit(min=-10, max=10, max_velocity=10)},
        policy=policy_config(policy_path),
    )
    server = RobotServer(config)

    with pytest.raises(ValueError, match="observation.state has shape"):
        server.serve()
    assert not server.robot.is_connected


def recording(root: Path) -> DatasetRecordConfig:
    return DatasetRecordConfig(
        repo_id="local/attempts", root=root, video=False, push_to_hub=False, no_stamp=True
    )


def test_an_episode_a_fault_ended_still_gives_its_result(zenoh_endpoint, tmp_path):
    with (
        running(make_config(zenoh_endpoint, dataset=recording(tmp_path / "attempts"))) as server,
        RobotClient(zenoh_endpoint) as client,
    ):
        started = client.start_episode("reach")
        client.move_joints({"a.pos": 1.0}, timeout_s=2)
        server.robot.config.fail = True
        assert client.move_joints({"a.pos": 2.0}, timeout_s=2)["status"] == MoveStatus.FAULT
        # The server ended the episode when the robot failed; ending it again returns that result.
        ended = client.end_episode(claim=True)
        assert ended["episode_id"] == started["episode_id"]
        assert ended["ended_by"] == "fault" and ended["claim"] is None
        assert ended["episode_index"] == 0 and ended["save_error"] is None
        assert client.end_episode(claim=True) == ended


def test_ending_an_episode_twice_returns_the_same_result_and_saves_once(
    zenoh_endpoint, tmp_path, monkeypatch
):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "attempts"
    with running(make_config(zenoh_endpoint, dataset=recording(root))), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach")
        client.move_joints({"a.pos": 1.0}, timeout_s=2)
        # The reply to end_episode is lost and the client sends the same request again.
        with monkeypatch.context() as patch:
            patch.setattr("lerobot.robot_server.client.uuid.uuid4", lambda: SimpleNamespace(hex="end"))
            ended = client.end_episode(claim=True)
            assert client.end_episode(claim=True) == ended
        # A new request for the same episode gets the stored result too.
        assert client.end_episode(claim=False) == ended
    assert LeRobotDataset("local/attempts", root=root).num_episodes == 1


def test_only_the_active_or_last_ended_episode_of_this_session_can_be_ended(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)):
        with RobotClient(zenoh_endpoint) as client:
            first = client.start_episode("reach")["episode_id"]
            client.end_episode()
            second = client.start_episode("reach")["episode_id"]
            for episode_id in (first, "unknown"):
                with pytest.raises(ProtocolError) as error:
                    client.end_episode(episode_id=episode_id)
                assert error.value.code is ErrorCode.INCOMPATIBLE
            ended = client.end_episode()
            assert ended["episode_id"] == second
        # A new session cannot read the result of an episode the last session ended.
        with RobotClient(zenoh_endpoint) as client:
            with pytest.raises(ProtocolError) as error:
                client.end_episode(episode_id=second)
            assert error.value.code is ErrorCode.INCOMPATIBLE
            assert client.start_episode("reach")["episode_id"] not in (first, second)


def test_a_failed_save_is_reported_and_the_next_episode_saves(zenoh_endpoint, tmp_path, monkeypatch):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "attempts"
    with (
        running(make_config(zenoh_endpoint, dataset=recording(root))) as server,
        RobotClient(zenoh_endpoint) as client,
    ):
        save = server.dataset.save_episode

        def full_disk() -> None:
            raise OSError("No space left on device")

        monkeypatch.setattr(server.dataset, "save_episode", full_disk)
        client.start_episode("reach")
        client.move_joints({"a.pos": 1.0}, timeout_s=2)
        failed = client.end_episode(claim=True)
        assert failed["episode_index"] is None and "No space left" in failed["save_error"]
        assert failed["verdict"]["source"] == "unverified"
        assert client.end_episode(claim=True) == failed

        monkeypatch.setattr(server.dataset, "save_episode", save)
        client.start_episode("reach")
        client.move_joints({"b.pos": 1.0}, timeout_s=2)
        saved = client.end_episode(claim=True)
        assert saved["episode_index"] == 0 and saved["save_error"] is None

    recorded = LeRobotDataset("local/attempts", root=root)
    assert recorded.num_episodes == 1
    assert recorded.num_frames == saved["frames"]


def test_a_robot_outside_its_limits_is_not_opened_and_never_moved(zenoh_endpoint):
    # Past the limit by more than the joint's tolerance of 2.
    config = make_config(zenoh_endpoint, robot=FollowerStubConfig(start={"a.pos": 12.5}))
    with running(config) as server:
        client = RobotClient(zenoh_endpoint)
        try:
            with pytest.raises(ProtocolError) as error:
                client.connect()
        finally:
            client.close()
        sent = list(server.robot.sent)

    assert error.value.code is ErrorCode.INCOMPATIBLE
    assert "a.pos is at 12.5" in str(error.value) and "[-10, 10]" in str(error.value)
    assert sent == []  # holding it would have pulled it back inside at full speed


def test_an_episode_does_not_start_while_the_robot_is_outside_its_limits(zenoh_endpoint):
    # The arm sags 13 below its target, so holding a.pos at 0 leaves it at -13: past its tolerance of 2.
    config = make_config(zenoh_endpoint, robot=FollowerStubConfig(sag={"a.pos": 13.0}))
    with running(config) as server, RobotClient(zenoh_endpoint) as client:
        wait_for(lambda: server.robot.position["a.pos"] == -13.0)
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach")

    assert error.value.code is ErrorCode.INCOMPATIBLE and "a.pos is at -13" in str(error.value)


def test_a_joint_settled_just_past_its_limit_is_held_at_the_limit(zenoh_endpoint):
    # A joint sent to its limit can settle a little past it, within its tolerance of 2.
    config = make_config(zenoh_endpoint, robot=FollowerStubConfig(start={"a.pos": 10.5}))
    with running(config) as server, RobotClient(zenoh_endpoint) as client:
        observed = client.observe(cameras=[])
        client.start_episode("reach")
        moved = client.move_joints({"b.pos": 1.0}, timeout_s=2)
        sent = list(server.robot.sent)

    assert observed["state"]["a.pos"] == 10.5 and observed["target"]["a.pos"] == 10.0
    assert moved["status"] == MoveStatus.COMPLETED
    assert sent and all(-10 <= action["a.pos"] <= 10 for action in sent)


def test_move_to_rejects_a_gripper_outside_its_limit_before_planning(zenoh_endpoint, tmp_path):
    with running(arm_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as robot:
        robot.move_joints(ARM_START, timeout_s=10)
        result = robot.move_to({}, gripper=500.0)

    assert result["status"] == MoveStatus.REJECTED
    assert result["reason"] == "gripper target 500 is outside its limit [-160, 160]"


def test_a_move_longer_than_its_timeout_is_rejected_before_its_trajectory_is_built(zenoh_endpoint):
    # At this speed the move needs 5e8 steps: building them first would take minutes and gigabytes.
    limits = {**LIMITS, "a.pos": JointLimit(min=-10, max=10, max_velocity=1e-6)}
    with (
        running(make_config(zenoh_endpoint, limits=limits)),
        RobotClient(zenoh_endpoint, timeout_s=2) as client,
    ):
        started = time.monotonic()
        result = client.move_joints({"a.pos": 10.0}, timeout_s=2)

    assert result["status"] == MoveStatus.REJECTED and "more than timeout_s" in result["reason"]
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_policy_action_that_is_not_finite_is_never_sent(zenoh_endpoint, policy_path, value):
    config = make_config(zenoh_endpoint, policy=policy_config(policy_path))
    with running(config) as server, RobotClient(zenoh_endpoint) as client:
        get_action = server.policy.get_action

        def broken(frame):
            action = get_action(frame).clone()  # an inference tensor cannot be changed in place
            action[..., 0] = value
            return action

        server.policy.get_action = broken
        result = client.run_policy("reach", max_s=0.5)
        sent = list(server.robot.sent)

    assert result["status"] == MoveStatus.FAULT and f"a.pos is {value}" in result["reason"]
    assert all(math.isfinite(action["a.pos"]) for action in sent)


def test_a_target_that_jumps_too_far_in_one_step_is_never_sent(zenoh_endpoint, tmp_path, monkeypatch):
    joint = ARM_ACTIONS[0]
    step = 90 / ARM_FPS  # max_velocity of the test arm, per control step
    with running(arm_server(zenoh_endpoint, tmp_path)) as server, RobotClient(zenoh_endpoint) as robot:
        robot.move_joints(ARM_START, timeout_s=10)

        def jumps(start, *args, **kwargs):  # a planner bug: within the limits, but 10 steps at once
            return [dict(start), {**start, joint: start[joint] + 10 * step}]

        monkeypatch.setattr(server.planner, "plan_cartesian_path", jumps)
        result = robot.move_to({"z": 0.1})
        sent = list(server.robot.sent)

    assert result["status"] == MoveStatus.FAULT and "one control step" in result["reason"]
    for previous, action in zip(sent, sent[1:], strict=False):
        assert abs(action[joint] - previous[joint]) <= step + 1e-9


def test_a_driver_that_clamps_keeps_requested_sent_and_measured_apart(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "attempts"
    dataset = DatasetRecordConfig(
        repo_id="local/attempts", root=root, video=False, push_to_hub=False, no_stamp=True
    )
    config = make_config(
        zenoh_endpoint, robot=FollowerStubConfig(clamp={"a.pos": (-1.0, 1.0)}), dataset=dataset
    )
    with running(config), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach")
        moved = client.move_joints({"a.pos": 5.0}, timeout_s=2)
        observed = client.observe(cameras=[])
        client.end_episode()

    for reply in (moved, observed):
        assert reply["target"]["a.pos"] == 5.0  # what the server asked for
        assert reply["sent"]["a.pos"] == 1.0  # what the driver sent
        assert reply["state"]["a.pos"] == 1.0  # where the joint is
    recorded = LeRobotDataset("local/attempts", root=root)
    assert float(recorded[recorded.num_frames - 1]["action"][0]) == 1.0


def toy_server(endpoint: str, tmp_path, max_episode_steps: int = 1000) -> RobotServerConfig:
    """The toy sim, taking position targets, with limits past x = 1, where it succeeds and ends the episode."""
    limits = {joint: replace(limit, min=-1.5, max=1.5) for joint, limit in TOY_LIMITS.items()}
    env = replace(TOY, max_episode_steps=max_episode_steps)
    robot = SimRobotConfig(env=env, calibration_dir=tmp_path)
    return make_config(endpoint, robot=robot, limits=limits, fps=TOY_FPS)


# Where the toy starts for seed 0, and the steps of one control tick at the toy's max_velocity of 1.
TOY_START = np.random.default_rng(0).uniform(-0.1, 0.1, 2).astype(np.float32)
TOY_TICK = 1.0 / TOY_FPS


def ramp(goal: float) -> list[float]:
    """x targets from the toy's start to `goal`, one tick at most apart, ending exactly on it."""
    steps = math.ceil((goal - float(TOY_START[0])) / TOY_TICK)
    return [float(x) for x in np.linspace(float(TOY_START[0]), goal, steps + 1)[1:]]


@pytest.mark.parametrize(
    "goal, max_episode_steps, outcome",
    [
        (1.0, 1000, RunOutcome.EPISODE_END),  # the last action succeeds
        (0.5, len(ramp(0.5)), RunOutcome.EPISODE_END),  # the last action hits the episode's step limit
        (0.5, 1000, RunOutcome.TIME_LIMIT),  # the last action ends nothing
    ],
)
def test_the_last_action_of_a_policy_run_decides_its_outcome_and_state(
    zenoh_endpoint, tmp_path, goal, max_episode_steps, outcome
):
    targets = ramp(goal)
    with (
        running(toy_server(zenoh_endpoint, tmp_path, max_episode_steps)) as server,
        RobotClient(zenoh_endpoint) as client,
    ):
        client.start_episode("reach", seed=0, task_id=TOY_TASK)
        # A policy whose run ends with its last action on `goal`.
        queue = [{"x.pos": x, "y.pos": float(TOY_START[1])} for x in targets]
        server.policy = SimpleNamespace(reset=lambda: None, set_task=lambda task: None)
        server._policy_target = lambda: queue.pop(0)
        result = client.run_policy("reach", max_s=len(targets) / TOY_FPS)
        ended = client.end_episode()

    assert result["status"] == MoveStatus.COMPLETED and result["outcome"] == outcome
    assert result["steps"] == len(targets)
    # The reply describes the state after the last action, not the one before it.
    assert result["state"]["x.pos"] == pytest.approx(goal)
    assert ended["verdict"]["success"] is (goal >= 1.0)


@pytest.mark.parametrize(
    "goal, max_episode_steps, outcome",
    [
        (1.0, 1000, MoveOutcome.EPISODE_END),  # the last trajectory point succeeds
        (0.5, len(ramp(0.5)), MoveOutcome.EPISODE_END),  # the last trajectory point hits the step limit
        (0.5, 1000, MoveOutcome.REACHED),
    ],
)
def test_the_last_action_of_a_move_decides_its_outcome_and_state(
    zenoh_endpoint, tmp_path, goal, max_episode_steps, outcome
):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "attempts"
    dataset = DatasetRecordConfig(
        repo_id="local/attempts", root=root, video=False, push_to_hub=False, no_stamp=True
    )
    config = replace(toy_server(zenoh_endpoint, tmp_path, max_episode_steps), dataset=dataset)
    with running(config), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach", seed=0, task_id=TOY_TASK)
        moved = client.move_joints({"x.pos": goal}, timeout_s=5)
        ended = client.end_episode()

    assert moved["status"] == MoveStatus.COMPLETED and moved["outcome"] == outcome
    assert moved["state"]["x.pos"] == pytest.approx(goal)
    if outcome == MoveOutcome.EPISODE_END:
        # The final observation is not a training frame: each frame pairs an observation with the action after it.
        assert moved["frame_index"] is None
        assert ended["frames"] == len(ramp(goal))
        xs = [float(frame["observation.state"][0]) for frame in LeRobotDataset("local/attempts", root=root)]
        assert xs[-1] < goal


def test_a_sim_judges_only_its_own_task(zenoh_endpoint, tmp_path):
    with running(toy_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as client:
        assert client.descriptor["task_id"] == TOY_TASK
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", seed=0, task_id="reach/1")
        assert error.value.code is ErrorCode.INCOMPATIBLE
        # Free text: nothing checks the attempt, even when the sim's own task succeeds. The server never reads it.
        free = client.start_episode("reach", seed=0)
        client.move_joints({"x.pos": 1.2}, timeout_s=5)
        free_ended = client.end_episode(claim=True)
        checked = client.start_episode("touch the right wall", seed=0, task_id=TOY_TASK)
        client.move_joints({"x.pos": 1.2}, timeout_s=5)
        checked_ended = client.end_episode(claim=False)

    assert free["task_id"] is None and checked["task_id"] == TOY_TASK
    assert (
        free_ended["verdict"] == {"success": None, "progress": None, "source": "unverified"}
        and free_ended["claim"] is True
    )
    assert checked_ended["verdict"] == {"success": True, "progress": 1.0, "source": "environment"}
    assert checked_ended["claim"] is False


def test_a_continued_episode_keeps_the_sim_world_and_is_never_judged(zenoh_endpoint, tmp_path):
    with running(toy_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as client:
        first = client.start_episode("reach", seed=0)
        client.move_joints({"x.pos": 0.5}, timeout_s=5)
        client.end_episode()
        continued = client.start_episode("reach further", reset=False)
        kept = client.observe(cameras=[])["state"]["x.pos"]
        client.move_joints({"x.pos": 1.2}, timeout_s=5)  # the sim's own task succeeds
        ended = client.end_episode(claim=True)
        reset = client.start_episode("reach", seed=0)
        back = client.observe(cameras=[])["state"]["x.pos"]

    assert first["reset"] and reset["reset"] and not continued["reset"]
    assert continued["scene"] is None and continued["task_id"] is None
    assert kept == pytest.approx(0.5, abs=0.02) and back == pytest.approx(float(TOY_START[0]), abs=0.02)
    # The sim judges its task from a reset only.
    assert ended["verdict"] == {"success": None, "progress": None, "source": "unverified"}


@pytest.mark.parametrize(
    "kwargs, code, message",
    [
        ({"seed": 0}, ErrorCode.INCOMPATIBLE, "keeps the scene"),
        ({"task_id": TOY_TASK}, ErrorCode.INCOMPATIBLE, "from a reset"),
        ({"reset": "no"}, ErrorCode.MALFORMED, "reset must be"),
    ],
)
def test_a_continued_episode_takes_no_seed_or_task_id(zenoh_endpoint, tmp_path, kwargs, code, message):
    with (
        running(toy_server(zenoh_endpoint, tmp_path)),
        RobotClient(zenoh_endpoint) as client,
        pytest.raises(ProtocolError) as error,
    ):
        client.start_episode("reach", **{"reset": False, **kwargs})

    assert error.value.code is code and message in str(error.value)
    assert error.value.details is None


def test_a_sim_continues_only_until_it_ends_its_episode(zenoh_endpoint, tmp_path):
    with running(toy_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach", seed=0)
        moved = client.move_joints({"x.pos": 1.2}, timeout_s=5)  # the sim succeeds and ends its episode
        client.end_episode()
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach further", reset=False)
        restarted = client.start_episode("reach", seed=0)

    assert moved["outcome"] == MoveOutcome.EPISODE_END
    assert error.value.code is ErrorCode.INCOMPATIBLE and "start with a reset" in str(error.value)
    # Only this refusal says a reset is required, so a client resets for it and for nothing else.
    assert error.value.details == {"reason": "reset_required"}
    assert restarted["reset"]


def test_a_judged_episode_without_task_text_takes_the_sims_instruction(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "sim"
    with (
        running(replace(toy_server(zenoh_endpoint, tmp_path), dataset=recording(root))),
        RobotClient(zenoh_endpoint) as client,
    ):
        started = client.start_episode(task_id=TOY_TASK, seed=0)
        client.move_joints({"x.pos": 0.5}, timeout_s=5)
        client.end_episode()

    assert started["task"] == "Move to the target"  # the toy env's own instruction
    recorded = LeRobotDataset("local/attempts", root=root)
    assert recorded[0]["task"] == "Move to the target"


def test_an_episode_names_its_task_by_text_or_by_the_sims_task_id(zenoh_endpoint, tmp_path):
    with running(toy_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as client:
        typed = client.start_episode("reach the far side", seed=0)
        client.end_episode()
        with pytest.raises(ProtocolError) as error:
            client.start_episode()

    assert typed["task"] == "reach the far side"
    assert error.value.code is ErrorCode.MALFORMED and "task_id" in str(error.value)


def test_a_recording_sim_records_no_continued_episode(zenoh_endpoint, tmp_path):
    with (
        running(replace(toy_server(zenoh_endpoint, tmp_path), dataset=recording(tmp_path / "sim"))),
        RobotClient(zenoh_endpoint) as client,
        pytest.raises(ProtocolError) as error,
    ):
        client.start_episode("reach", reset=False)

    assert error.value.code is ErrorCode.INCOMPATIBLE and "from a reset" in str(error.value)


def test_a_real_robot_always_continues(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        reset = client.start_episode("reach")
        client.end_episode()
        continued = client.start_episode("reach", reset=False)

    # A real scene is reset by hand: the server only records which the client asked for.
    assert reset["reset"] and not continued["reset"]
    assert reset["scene"] is None and continued["scene"] is None


def test_a_move_planned_before_a_stop_never_runs(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        planned = client.observe(cameras=[])["observation_id"]
        client.stop()  # arrives before the move planned on `planned`
        stale = client.move_joints({"a.pos": 1.0}, timeout_s=2, observation_id=planned)
        held = server.robot.position["a.pos"]
        fresh = client.observe(cameras=[])["observation_id"]
        moved = client.move_joints({"a.pos": 1.0}, timeout_s=2, observation_id=fresh)

    assert stale["status"] == MoveStatus.REJECTED and "before the last stop or reset" in stale["reason"]
    assert held == 0.0
    assert fresh > planned and moved["status"] == MoveStatus.COMPLETED


def test_a_move_planned_before_a_reset_never_runs(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach")
        planned = client.observe(cameras=[])["observation_id"]
        client.end_episode()
        client.start_episode("reach")  # the scene was reset
        stale = client.move_joints({"a.pos": 1.0}, timeout_s=2, observation_id=planned)
        held = server.robot.position["a.pos"]
        client.end_episode()
        # A continued episode keeps the world, so a plan made before it still holds.
        continued_on = client.observe(cameras=[])["observation_id"]
        client.start_episode("reach", reset=False)
        kept = client.move_joints({"a.pos": 1.0}, timeout_s=2, observation_id=continued_on)

    assert stale["status"] == MoveStatus.REJECTED and "before the last stop or reset" in stale["reason"]
    assert held == 0.0 and kept["status"] == MoveStatus.COMPLETED


def test_a_move_planned_on_an_observation_not_yet_made_never_runs(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        latest = client.observe(cameras=[])["observation_id"]
        # Far ahead: a robot that does not wait for the client observes at every control step.
        future = client.move_joints({"a.pos": 1.0}, timeout_s=2, observation_id=latest + 1_000_000)
        held = server.robot.position["a.pos"]

    assert future["status"] == MoveStatus.REJECTED and "not made yet" in future["reason"]
    assert held == 0.0


@pytest.mark.parametrize("observation_id", ["3", 1.5, True, -1])
def test_a_move_names_its_observation_by_number(zenoh_endpoint, observation_id):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        moved = client.move_joints({"a.pos": 1.0}, timeout_s=2, observation_id=observation_id)
        held = server.robot.position["a.pos"]

    assert moved["status"] == MoveStatus.REJECTED and "observation_id" in moved["reason"]
    assert held == 0.0


def test_check_judges_a_live_episode_without_ending_it(zenoh_endpoint, tmp_path):
    with running(toy_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach", seed=0, task_id=TOY_TASK)
        client.move_joints({"x.pos": 0.5}, timeout_s=5)
        checked = client.check()
        moved = client.move_joints({"x.pos": 1.2}, timeout_s=5)  # the episode is still live
        ended = client.end_episode(claim=True)

    assert checked["verdict"] == {"success": False, "progress": 0.0, "source": "environment"}
    assert checked["checks"] == {"progress": pytest.approx(0.5, abs=0.02)}  # the toy's own step metrics
    assert moved["outcome"] == MoveOutcome.EPISODE_END and ended["verdict"]["success"]


def test_check_of_an_unjudged_episode_is_unverified(zenoh_endpoint, tmp_path):
    with running(toy_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as client:
        with pytest.raises(ProtocolError) as error:
            client.check()  # no episode yet
        client.start_episode("reach", seed=0)
        client.move_joints({"x.pos": 1.2}, timeout_s=5)
        checked = client.check()

    assert error.value.code is ErrorCode.INCOMPATIBLE
    assert checked == {"verdict": {"success": None, "progress": None, "source": "unverified"}, "checks": {}}


def test_a_real_robot_has_no_task_to_check(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        assert client.descriptor["task_id"] is None
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", task_id=TOY_TASK)
        assert error.value.code is ErrorCode.INCOMPATIBLE


def test_a_dataset_records_only_verdicts_a_checker_gave(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    sim_root, real_root = tmp_path / "sim", tmp_path / "real"
    with (
        running(replace(toy_server(zenoh_endpoint, tmp_path), dataset=recording(sim_root))),
        RobotClient(zenoh_endpoint) as client,
    ):
        # A recording sim judges every episode it records, so its dataset never holds an unknown.
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", seed=0)
        assert error.value.code is ErrorCode.INCOMPATIBLE
        verdicts = []
        for x in (1.2, 0.5):  # a success, then a failure
            client.start_episode("reach", seed=0, task_id=TOY_TASK)
            client.move_joints({"x.pos": x}, timeout_s=5)
            verdicts.append(client.end_episode()["verdict"]["success"])
    endpoint = f"tcp/127.0.0.1:{free_port()}"
    with running(make_config(endpoint, dataset=recording(real_root))), RobotClient(endpoint) as client:
        client.start_episode("reach")
        client.move_joints({"a.pos": 1.0}, timeout_s=2)
        unknown = client.end_episode(claim=True)["verdict"]["success"]

    assert verdicts == [True, False] and unknown is None
    sim = LeRobotDataset("local/attempts", root=sim_root)
    for episode, success in enumerate(verdicts):
        frames = [sim[i] for i in range(sim.num_frames) if int(sim[i]["episode_index"]) == episode]
        assert [bool(frame[SUCCESS]) for frame in frames] == [False] * (len(frames) - 1) + [success]
    real = LeRobotDataset("local/attempts", root=real_root)
    assert real.num_episodes == 1 and SUCCESS not in real.meta.features
