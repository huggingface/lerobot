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
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import pytest

# The server records episodes with LeRobotDataset: without the `dataset` extra this module is skipped, not an error.
pytest.importorskip("datasets")

from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.envs import EnvClientConfig
from lerobot.envs.configs import HubEnvConfig
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robot_server import Clock, MoveOutcome, MoveStatus, RobotClient, RunOutcome
from lerobot.robot_server.server import JointLimit, RobotServer, RobotServerConfig
from lerobot.robots import Robot, RobotConfig
from lerobot.robots.sim_robot import SimRobotConfig
from lerobot.transport.protocol import ErrorCode, ProtocolError
from lerobot.transport.zenoh import ZenohConfig
from tests.fixtures.arm_urdf import ARM_ACTIONS, ARM_FPS, ARM_START, ARM_URDF, arm_config
from tests.fixtures.sim_server import free_port, serve_toy
from tests.fixtures.toy_env import ToyEnvConfig

pytestmark = pytest.mark.dataset

FPS = 50
LIMITS = {
    "a.pos": JointLimit(min=-10, max=10, max_speed=10),
    "b.pos": JointLimit(min=-10, max=10, max_speed=20),
}


@RobotConfig.register_subclass("follower_stub")
@dataclass
class FollowerStubConfig(RobotConfig):
    # Raise on every command, as a robot whose bus stopped answering.
    fail: bool = False
    # False: each action is a change of position, as in a delta-action simulator.
    position_hold: bool = True
    joints: tuple[str, ...] = ("a.pos", "b.pos")
    # The range a joint can physically reach, as when an object is in its way.
    reach: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Added to the first joint at every command, as a joint that never settles.
    creep: float = 0.0


class FollowerStub(Robot):
    """A two-joint arm that reaches each position target at once, with one tiny camera."""

    config_class = FollowerStubConfig
    name = "follower_stub"

    def __init__(self, config: FollowerStubConfig):
        super().__init__(config)
        self.config = config
        self.supports_position_hold = config.position_hold
        self.position = dict.fromkeys(config.joints, 0.0)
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
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_observation(self) -> RobotObservation:
        return {**self.position, "front": np.full((4, 4, 3), 7, dtype=np.uint8)}

    def send_action(self, action: RobotAction) -> RobotAction:
        if self.config.fail:
            raise RuntimeError("bus timeout")
        self.sent.append(dict(action))
        for joint, value in action.items():
            low, high = self.config.reach.get(joint, (-math.inf, math.inf))
            self.position[joint] = min(max(value, low), high)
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


# The toy sim taking position targets, at its 20 Hz, for long enough episodes.
TOY = ToyEnvConfig(position=True, max_episode_steps=1000)
TOY_FPS = 20
TOY_LIMITS = {
    joint: JointLimit(min=-0.9, max=0.9, max_speed=1.0, tolerance=0.01) for joint in ("x.pos", "y.pos")
}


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


def test_the_server_refuses_a_robot_that_takes_no_position_targets(zenoh_endpoint):
    server = RobotServer(make_config(zenoh_endpoint, robot=FollowerStubConfig(position_hold=False)))
    with pytest.raises(ValueError, match="supports_position_hold"):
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


@pytest.mark.parametrize(
    "joints, reach, target, outcome, reason",
    [
        # Within the default tolerance of 2.
        (("a.pos", "b.pos"), {"a.pos": (-10, 3)}, {"a.pos": 4.0}, MoveOutcome.REACHED, ""),
        (("a.pos", "b.pos"), {"a.pos": (-10, 0.5)}, {"a.pos": 4.0}, MoveOutcome.STALLED, "a.pos stopped 3.5"),
        (
            ("a.pos", "gripper.pos"),
            {"gripper.pos": (-10, 0.5)},
            {"gripper.pos": 4.0},
            MoveOutcome.CONTACT,
            "",
        ),
        # A blocked joint is never reported as a grasp, even when the gripper stopped short too.
        (
            ("a.pos", "gripper.pos"),
            {"a.pos": (-10, 0.5), "gripper.pos": (-10, 0.5)},
            {"a.pos": 4.0, "gripper.pos": 4.0},
            MoveOutcome.STALLED,
            "a.pos stopped 3.5",
        ),
    ],
)
def test_a_move_answers_once_the_robot_settles_and_says_where(
    zenoh_endpoint, joints, reach, target, outcome, reason
):
    limits = {joint: JointLimit(min=-10, max=10, max_speed=10) for joint in joints}
    config = make_config(zenoh_endpoint, robot=FollowerStubConfig(joints=joints, reach=reach), limits=limits)
    with running(config), RobotClient(zenoh_endpoint) as client:
        result = client.move(target, timeout_s=2)
    assert result["status"] == MoveStatus.COMPLETED
    assert result["outcome"] == outcome
    assert reason in result["reason"]


def test_a_robot_still_moving_when_the_move_runs_out_of_time_times_out(zenoh_endpoint):
    config = make_config(zenoh_endpoint, robot=FollowerStubConfig(creep=0.05))
    with running(config), RobotClient(zenoh_endpoint) as client:
        started = time.monotonic()
        result = client.move({"b.pos": 1.0}, timeout_s=0.5)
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


def test_a_move_stays_under_the_speed_limits_and_holds_its_target(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        card = client.card
        assert card["interface_version"] == 2
        assert card["joints"] == ["a.pos", "b.pos"]
        assert card["cameras"] == {"front": [4, 4, 3]}
        assert card["limits"]["a.pos"] == {"min": -10, "max": 10, "max_speed": 10, "tolerance": 2.0}

        result = client.move({"a.pos": 1.0, "b.pos": -1.0}, timeout_s=2)
        assert result["status"] == MoveStatus.COMPLETED
        assert result["outcome"] == MoveOutcome.REACHED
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
        assert obs["images"]["front"].shape == (4, 4, 3)
        assert client.observe(cameras=[])["images"] == {}


@pytest.mark.parametrize(
    "target, timeout_s, reason",
    [
        ({"a.pos": 11.0}, 2, "a.pos target 11 is outside its limit \\[-10, 10\\]"),
        ({"c.pos": 0.0}, 2, "Unknown action 'c.pos'"),
        ({"a.pos": "up"}, 2, "must be a finite number"),
        ({"a.pos": 10.0}, 0.5, "takes 1.00 s at the speed limits"),
    ],
)
def test_a_refused_move_names_its_reason_and_moves_nothing(zenoh_endpoint, target, timeout_s, reason):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        result = client.move(target, timeout_s=timeout_s)
        assert result["status"] == MoveStatus.REFUSED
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
        second.close()
        first.close()
        with RobotClient(zenoh_endpoint) as third:
            assert third.observe(cameras=[])["state"] == {"a.pos": 0.0, "b.pos": 0.0}


def test_stop_ends_a_move_and_the_robot_holds_the_last_waypoint(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        results = []
        mover = threading.Thread(target=lambda: results.append(client.move({"a.pos": 10.0}, timeout_s=5)))
        mover.start()
        wait_for(lambda: len(server.robot.sent) > 0 and server.robot.sent[-1]["a.pos"] > 0.5)
        assert client.stop() == {"cancelled": True}
        mover.join(5)
        assert results[0]["status"] == MoveStatus.CANCELLED
        held = results[0]["target"]
        assert 0 < held["a.pos"] < 10
        count = len(server.robot.sent)
        wait_for(lambda: len(server.robot.sent) > count + 5)
        assert server.robot.sent[-1] == held
        assert client.stop() == {"cancelled": False}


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


def test_a_robot_fault_stops_commands_and_is_reported(zenoh_endpoint):
    with (
        running(make_config(zenoh_endpoint, robot=FollowerStubConfig(fail=True))) as server,
        RobotClient(zenoh_endpoint) as client,
    ):
        wait_for(lambda: server.fault is not None)
        result = client.move({"a.pos": 1.0}, timeout_s=2)
        assert result["status"] == MoveStatus.FAULT
        assert "bus timeout" in result["reason"]
        with pytest.raises(ProtocolError) as error:
            client.observe()
        assert error.value.code is ErrorCode.EXECUTION


def test_without_a_dataset_episodes_record_nothing(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        assert client.start_episode("reach") == {
            "episode_index": None,
            "recording": False,
            "scene": None,
            "clock": Clock.REAL_TIME,
        }
        with pytest.raises(ProtocolError) as error:
            client._session_request("end_episode", {"claim": "yes"})
        assert error.value.code is ErrorCode.MALFORMED
        # A real robot has no checker: without a claim, the attempt failed.
        assert client.end_episode() == {
            "episode_index": None,
            "frames": 0,
            "verdict": {"success": False, "progress": None, "source": "client"},
            "claim": None,
        }
        with pytest.raises(ProtocolError) as error:
            client.end_episode(claim=True)
        assert error.value.code is ErrorCode.INCOMPATIBLE


def test_episodes_are_recorded_at_the_control_rate_with_their_verdict(zenoh_endpoint, tmp_path):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path / "attempts"
    dataset = DatasetRecordConfig(
        repo_id="local/attempts", root=root, video=False, push_to_hub=False, no_stamp=True
    )
    with running(make_config(zenoh_endpoint, dataset=dataset)), RobotClient(zenoh_endpoint) as client:
        assert client.card["records_episodes"]
        assert client.start_episode("reach") == {
            "episode_index": 0,
            "recording": True,
            "scene": None,
            "clock": Clock.REAL_TIME,
        }
        moved = client.move({"a.pos": 1.0}, timeout_s=2)
        assert moved["frame_index"] is not None
        # Thinking pauses are recorded too.
        time.sleep(0.1)
        first = client.end_episode(claim=True)
        assert first["verdict"] == {"success": True, "progress": None, "source": "client"}
        assert first["episode_index"] == 0
        assert first["frames"] >= 5 + 0.1 * FPS / 2
        client.start_episode("reach")
        client.move({"b.pos": 1.0}, timeout_s=2)
        # A session that closes during an episode keeps it as a failed attempt.

    recorded = LeRobotDataset("local/attempts", root=root)
    assert recorded.num_episodes == 2
    assert recorded.meta.features["action"]["names"] == ["a.pos", "b.pos"]
    frames = [recorded[i] for i in range(recorded.num_frames)]
    by_episode: dict[int, list] = {}
    for frame in frames:
        by_episode.setdefault(int(frame["episode_index"]), []).append(frame)
    assert len(by_episode[0]) == first["frames"]
    for episode, verdict in ((0, True), (1, False)):
        successes = [bool(frame["next.success"]) for frame in by_episode[episode]]
        assert successes == [False] * (len(successes) - 1) + [verdict]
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
        client.move({"a.pos": 1.0}, timeout_s=2)
        assert client.end_episode(claim=True)["episode_index"] == 0
        client.start_episode("reach")
        with pytest.raises(TimeoutError):
            client.end_episode(timeout_s=0.5)


def test_observations_are_numbered_in_capture_order(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        first = client.observe(cameras=[])
        time.sleep(0.05)
        second = client.observe(cameras=[])
        assert second["observation_id"] > first["observation_id"] > 0
        assert second["timestamp"] > first["timestamp"]
        assert first["frame_index"] is None  # not in a recorded episode
        moved = client.move({"a.pos": 1.0}, timeout_s=2)
        assert moved["observation_id"] > second["observation_id"]


def test_only_a_sim_robot_takes_a_seed(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", seed=3)
        assert error.value.code is ErrorCode.INCOMPATIBLE
        for seed in (-1, True, 1.5):
            with pytest.raises(ProtocolError) as error:
                client.start_episode("reach", seed=seed)
            assert error.value.code is ErrorCode.MALFORMED
        assert client.start_episode("reach")["scene"] is None


def test_a_repeated_request_runs_once(zenoh_endpoint, monkeypatch):
    with running(make_config(zenoh_endpoint)) as server, RobotClient(zenoh_endpoint) as client:
        # A client that repeats a request sends it again under the same request ID.
        monkeypatch.setattr("lerobot.robot_server.client.uuid.uuid4", lambda: SimpleNamespace(hex="repeated"))
        first = client.move({"a.pos": 1.0}, timeout_s=2)
        again = client.move({"a.pos": 5.0}, timeout_s=2)
        assert again == first
        wait_for(lambda: len(server.robot.sent) > 3)
        assert server.robot.position["a.pos"] == 1.0  # the repeat never moved


def drive(client: RobotClient, clock: str) -> dict[str, dict]:
    """One unchanged client script: a move, a second of thinking, a refused move and a stop."""
    episode = client.start_episode("reach", seed=0, clock=clock)
    moved = client.move({"x.pos": 0.5}, timeout_s=3)
    before = client.observe(cameras=[])
    time.sleep(1.0)
    after = client.observe(cameras=[])
    refused = client.move({"x.pos": 5.0})
    stopped = client.stop()
    saved = client.end_episode(claim=True)
    return {
        "episode": episode,
        "moved": moved,
        "before": before,
        "after": after,
        "refused": refused,
        "stopped": stopped,
        "saved": saved,
    }


@pytest.mark.parametrize("clock", [Clock.STEPPED, Clock.REAL_TIME])
def test_one_client_script_sees_the_same_sim_in_process_and_served(zenoh_endpoint, tmp_path, clock):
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
                runs[where] = drive(client, clock)
        recorded = LeRobotDataset(f"local/{where}", root=tmp_path / where)
        states[where] = np.stack(
            [recorded[i]["observation.state"].numpy() for i in range(recorded.num_frames)]
        )

    for run in runs.values():
        assert run["episode"]["clock"] == clock
        assert run["moved"]["outcome"] == MoveOutcome.REACHED
        assert run["moved"]["state"]["x.pos"] == pytest.approx(0.5, abs=0.01)
        assert run["refused"]["status"] == MoveStatus.REFUSED
        assert run["stopped"] == {"cancelled": False}
        # The sim judges the attempt, not the client's claim.
        assert run["saved"]["verdict"] == {"success": False, "progress": 0.0, "source": "sim"}
        assert run["saved"]["claim"] is True
        idle_steps = run["after"]["observation_id"] - run["before"]["observation_id"]
        if clock == Clock.STEPPED:
            # The world waited: no step, no observation and no frame while the client thought.
            assert idle_steps == 0
        else:
            assert 0.75 * TOY_FPS <= idle_steps <= 1.25 * TOY_FPS
    if clock == Clock.STEPPED:
        # Stepped, the record depends only on the script: in-process and served, the same frames.
        assert states["in_process"].shape == states["served"].shape
        np.testing.assert_array_equal(states["in_process"], states["served"])


def test_a_real_robot_runs_in_real_time_only(zenoh_endpoint):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", clock=Clock.STEPPED)
        assert error.value.code is ErrorCode.INCOMPATIBLE
        with pytest.raises(ProtocolError) as error:
            client.start_episode("reach", clock="paused")
        assert error.value.code is ErrorCode.MALFORMED
        assert client.start_episode("reach")["clock"] == Clock.REAL_TIME


@pytest.mark.parametrize("x, success", [(1.2, True), (0.5, False)])  # the sim succeeds once x is past 1
def test_a_sim_robot_is_judged_by_its_sim_whatever_the_client_claims(zenoh_endpoint, tmp_path, x, success):
    limits = {joint: replace(limit, min=-1.5, max=1.5) for joint, limit in TOY_LIMITS.items()}
    robot = SimRobotConfig(env=TOY, calibration_dir=tmp_path)
    config = make_config(zenoh_endpoint, robot=robot, limits=limits, fps=TOY_FPS)
    with running(config), RobotClient(zenoh_endpoint) as client:
        client.start_episode("reach", seed=0)
        client.move({"x.pos": x}, timeout_s=5)
        ended = client.end_episode(claim=not success)
    assert ended["verdict"] == {"success": success, "progress": float(x >= 1), "source": "sim"}
    assert ended["claim"] is (not success)


def arm_server(endpoint: str, tmp_path, with_end_effector: bool = True) -> RobotServerConfig:
    """The stub robot set up as the five-joint test arm, with its end effector unless told otherwise."""
    if with_end_effector:
        pytest.importorskip("placo")  # IK runs on placo, from the `kinematics` extra
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(ARM_URDF)
    return make_config(
        endpoint,
        robot=FollowerStubConfig(joints=tuple(ARM_ACTIONS)),
        limits={a: JointLimit(min=-160, max=160, max_speed=90, tolerance=0.5) for a in ARM_ACTIONS},
        fps=ARM_FPS,
        end_effector=arm_config(urdf) if with_end_effector else None,
    )


def test_move_to_runs_on_the_server_and_reports_where_it_landed(zenoh_endpoint, tmp_path):
    with running(arm_server(zenoh_endpoint, tmp_path)), RobotClient(zenoh_endpoint) as robot:
        assert robot.card["end_effector"]["dimensions"] == ["x", "y", "z", "pitch", "roll"]
        robot.move(ARM_START, timeout_s=10)
        start = robot.observe(cameras=[])["end_effector"]

        result = robot.move_to({"z": start["z"] - 0.03}, gripper=0.0, timeout_s=10)
        refused = robot.move_to({"w": 1.0})

    assert result["status"] == MoveStatus.COMPLETED, result.get("reason")
    assert result["outcome"] == MoveOutcome.REACHED
    assert result["end_effector"]["z"] == pytest.approx(start["z"] - 0.03, abs=0.005)
    assert result["error_m"] < 0.005
    assert result["state"]["gripper.pos"] == pytest.approx(0.0, abs=0.5)
    assert refused["status"] == MoveStatus.REFUSED and "Unknown dimension" in refused["reason"]


def test_move_to_is_refused_without_an_end_effector(zenoh_endpoint, tmp_path):
    config = arm_server(zenoh_endpoint, tmp_path, with_end_effector=False)
    with running(config), RobotClient(zenoh_endpoint) as robot:
        card = robot.card
        result = robot.move_to({"z": 0.1})

    assert card["end_effector"] is None
    assert result["status"] == MoveStatus.REFUSED and "no end_effector" in result["reason"]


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
        # A spread this small makes every action land near the mean, whatever the random weights give.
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
        card = client.card
        client.start_episode("reach far")
        result = client.run_policy(max_s=0.5)
        task = server.policy.task
        sent = list(server.robot.sent)

    assert card["policy"] == {"type": "act", "path": str(policy_path), "revision": None}
    assert result["status"] == MoveStatus.COMPLETED and result["outcome"] == RunOutcome.TIME_LIMIT
    assert result["steps"] == 0.5 * FPS
    # The policy asks for about 100: each joint ramps at its max_speed and stops at its limit.
    assert result["target"] == {"a.pos": pytest.approx(5.0), "b.pos": pytest.approx(10.0)}
    for previous, action in zip(sent, sent[1:], strict=False):
        for joint, limit in LIMITS.items():
            assert abs(action[joint] - previous[joint]) <= limit.max_speed / FPS + 1e-9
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
        busy = client.move({"a.pos": 0.0})
        stopped = client.stop()
        run.join(5)
        held = server.robot.sent[-1]
        time.sleep(0.1)
        again = client.run_policy("reach", max_s=0.1)

    assert busy["status"] == MoveStatus.REFUSED and "policy run is executing" in busy["reason"]
    assert stopped == {"cancelled": True}
    assert results[0]["status"] == MoveStatus.CANCELLED and results[0]["steps"] < 10 * FPS
    assert results[0]["target"] == held
    assert again["status"] == MoveStatus.COMPLETED and len(resets) == 2


def test_run_policy_is_refused_without_a_policy_or_with_a_bad_bound(zenoh_endpoint, policy_path):
    with running(make_config(zenoh_endpoint)), RobotClient(zenoh_endpoint) as client:
        card = client.card
        no_policy = client.run_policy("reach", max_s=1)
    config = make_config(zenoh_endpoint, policy=policy_config(policy_path))
    with running(config), RobotClient(zenoh_endpoint) as client:
        too_long = client.run_policy("reach", max_s=1000)
        no_task = client.run_policy(max_s=1)

    assert card["policy"] is None
    assert no_policy["status"] == MoveStatus.REFUSED and "no policy" in no_policy["reason"]
    assert too_long["status"] == MoveStatus.REFUSED and "max_s must be in" in too_long["reason"]
    assert no_task["status"] == MoveStatus.REFUSED and "instruction" in no_task["reason"]


def test_a_policy_for_another_robot_is_refused_before_the_robot_connects(zenoh_endpoint, policy_path):
    config = make_config(
        zenoh_endpoint,
        robot=FollowerStubConfig(joints=("a.pos", "b.pos", "c.pos")),
        limits={**LIMITS, "c.pos": JointLimit(min=-10, max=10, max_speed=10)},
        policy=policy_config(policy_path),
    )
    server = RobotServer(config)

    with pytest.raises(ValueError, match="observation.state has shape"):
        server.serve()
    assert not server.robot.is_connected
