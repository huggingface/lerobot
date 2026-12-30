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

"""Tests for the SONIC whole-body controller.

No robot and no network: ``load_policy`` is stubbed with a fake ONNX session, so these
cover the parts that are easy to get silently wrong — the 994-D decoder input layout, the
IsaacLab/MuJoCo reordering, the token hold/neutral-seed logic, and the joint-target math.
"""

import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from lerobot.controllers import ControlledRobot, LowLevelState  # noqa: E402
from lerobot.controllers.unitree_g1 import sonic_whole_body as swb  # noqa: E402
from lerobot.robots.unitree_g1.g1_utils import (  # noqa: E402
    G1_POLICY_JOINTS,
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    NUM_MOTORS,
    G1_29_JointIndex,
    get_gravity_orientation,
)
from tests.mocks.mock_low_level_robot import FakeClock, FakeDriver, FakeDriverConfig  # noqa: E402

HISTORY_LEN = 10

# Offsets of each block inside the 994-D decoder input, mirroring the assembly in run_step:
# token, then 10 frames of [angular velocity, joint pos, joint vel, last action], then gravity.
TOKEN_SLICE = slice(0, swb.TOKEN_DIM)
ANG_START = swb.TOKEN_DIM
Q_START = ANG_START + HISTORY_LEN * 3
DQ_START = Q_START + HISTORY_LEN * NUM_MOTORS
ACT_START = DQ_START + HISTORY_LEN * NUM_MOTORS
GRAVITY_START = ACT_START + HISTORY_LEN * NUM_MOTORS

# Each block stores oldest -> newest, so the newest frame sits in the final slot.
NEWEST_ANG = slice(Q_START - 3, Q_START)
NEWEST_Q = slice(DQ_START - NUM_MOTORS, DQ_START)
NEWEST_DQ = slice(ACT_START - NUM_MOTORS, ACT_START)
NEWEST_ACT = slice(GRAVITY_START - NUM_MOTORS, GRAVITY_START)
NEWEST_GRAVITY = slice(swb.DECODER_INPUT_DIM - 3, swb.DECODER_INPUT_DIM)


class FakeDecoder:
    """Minimal stand-in for an ``onnxruntime.InferenceSession``."""

    def __init__(self, action: np.ndarray | None = None) -> None:
        self.action = np.zeros(NUM_MOTORS, np.float32) if action is None else action
        self.inputs: list[np.ndarray] = []
        self._ran = threading.Condition()

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="obs", shape=[1, swb.DECODER_INPUT_DIM])]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="action", shape=[1, NUM_MOTORS])]

    def run(self, _output_names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        obs = feed["obs"]
        assert obs.shape == (1, swb.DECODER_INPUT_DIM), f"unexpected decoder input {obs.shape}"
        with self._ran:
            self.inputs.append(obs[0].copy())
            self._ran.notify_all()
        return [self.action.reshape(1, NUM_MOTORS).astype(np.float32)]

    def wait_token(self, count: int = 2) -> np.ndarray:
        """Block until the decoder ran `count` more times, and return the token of the last run.

        The default of two skips a run that was already under way with an older command.
        """
        with self._ran:
            target = len(self.inputs) + count
            assert self._ran.wait_for(lambda: len(self.inputs) >= target, 2.0), "decoder stalled"
            return self.inputs[target - 1][TOKEN_SLICE]

    @property
    def last_input(self) -> np.ndarray:
        return self.inputs[-1]


# What the `make_controller` fixture is: it builds a controller over a fake decoder, and returns both.
MakeController = Callable[..., tuple[swb.SonicWholeBodyController, "FakeDecoder"]]
# What the `session` fixture yields: a connected robot running that controller, and its decoder.
Session = tuple[ControlledRobot, "FakeDecoder"]
ArrayLike = Sequence[float] | np.ndarray

KP = np.full(NUM_MOTORS, 100.0, np.float32)
KD = np.full(NUM_MOTORS, 2.0, np.float32)
DEFAULT_ANGLES = np.arange(NUM_MOTORS, dtype=np.float32) * 0.01
ACTION_SCALE = np.full(NUM_MOTORS, 0.25, np.float32)
NEUTRAL_TOKEN = np.full(swb.TOKEN_DIM, 0.5, np.float32)


@pytest.fixture
def make_controller(monkeypatch: pytest.MonkeyPatch) -> MakeController:
    """Build a controller backed by a fake decoder, bypassing the Hub download."""

    def _factory(
        action: np.ndarray | None = None, config: swb.SonicWholeBodyConfig | None = None
    ) -> tuple[swb.SonicWholeBodyController, FakeDecoder]:
        decoder = FakeDecoder(action)
        monkeypatch.setattr(
            swb,
            "load_policy",
            lambda **_kwargs: (
                decoder,
                KP.copy(),
                KD.copy(),
                DEFAULT_ANGLES.copy(),
                ACTION_SCALE.copy(),
                NEUTRAL_TOKEN.copy(),
            ),
        )
        return swb.SonicWholeBodyController(config), decoder

    return _factory


def make_lowstate(
    q: ArrayLike | None = None,
    dq: ArrayLike | None = None,
    quat: ArrayLike = (1.0, 0.0, 0.0, 0.0),
    gyro: ArrayLike = (0.0, 0.0, 0.0),
) -> LowLevelState:
    """Build the decoded state run_step reads, as a robot's read_state() returns it."""
    q = np.zeros(NUM_MOTORS, np.float32) if q is None else np.asarray(q, np.float32)
    dq = np.zeros(NUM_MOTORS, np.float32) if dq is None else np.asarray(dq, np.float32)
    quat = np.asarray(quat, np.float32)
    return LowLevelState(
        q=q,
        dq=dq,
        quat=quat,
        ang_vel=np.asarray(gyro, np.float32),
        gravity=get_gravity_orientation(quat),
        received_at=0.0,
    )


def token_action(token: np.ndarray) -> dict[str, float]:
    return {f"{swb.TOKEN_ACTION_PREFIX}.{i}.pos": float(v) for i, v in enumerate(token)}


def echoed_token(controller: swb.SonicWholeBodyController) -> list[float]:
    state = controller.observation_state()
    return [state[f"{swb.TOKEN_STATE_PREFIX}.{i}.pos"] for i in range(swb.TOKEN_DIM)]


class TestConstants:
    def test_input_dim_matches_layout(self) -> None:
        """994 = token + 10 frames of (ang, q, dq, last action) + 10 gravity vectors."""
        expected = swb.TOKEN_DIM + HISTORY_LEN * (3 + 3 * NUM_MOTORS) + HISTORY_LEN * 3
        assert expected == swb.DECODER_INPUT_DIM == 994

    def test_gravity_block_ends_the_vector(self) -> None:
        assert GRAVITY_START + HISTORY_LEN * 3 == swb.DECODER_INPUT_DIM

    def test_control_dt_is_50hz(self) -> None:
        assert swb.CONTROL_DT == 0.02
        assert swb.SonicWholeBodyController.control_dt == swb.CONTROL_DT

    def test_token_dim(self) -> None:
        assert swb.TOKEN_DIM == 64

    def test_policy_files_expose_both_decoders(self) -> None:
        assert set(swb.POLICY_FILES) == {"default", "low_latency"}


class TestFeatureSchemas:
    def test_action_features_are_the_64d_token(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        assert len(controller.action_features) == swb.TOKEN_DIM
        assert set(controller.action_features) == {
            f"{swb.TOKEN_ACTION_PREFIX}.{i}.pos" for i in range(swb.TOKEN_DIM)
        }
        assert all(v is float for v in controller.action_features.values())

    def test_observation_ft_is_token_echo(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        assert len(controller.observation_features) == swb.TOKEN_DIM
        assert set(controller.observation_features) == {
            f"{swb.TOKEN_STATE_PREFIX}.{i}.pos" for i in range(swb.TOKEN_DIM)
        }

    def test_echo_uses_action_keys(self, make_controller: MakeController) -> None:
        """Rollout holds and homes to observed values only under keys it can send back."""
        controller, _ = make_controller()
        assert set(controller.observation_features) == set(controller.action_features)

    def test_timeouts_come_from_the_config(self, make_controller: MakeController) -> None:
        config = swb.SonicWholeBodyConfig(command_timeout_s=0.3, feedback_timeout_s=0.2)
        controller, _ = make_controller(config=config)
        assert (controller.command_timeout_s, controller.feedback_timeout_s) == (0.3, 0.2)

    def test_gains_and_home_pose_are_exposed(self, make_controller: MakeController) -> None:
        """UnitreeG1.connect() reads these off the controller."""
        controller, _ = make_controller()
        assert controller.kp.shape == (NUM_MOTORS,)
        assert controller.kd.shape == (NUM_MOTORS,)
        assert controller.default_angles.shape == (NUM_MOTORS,)


class TestReset:
    def test_history_buffers_are_initialised(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        for buf, width in (
            (controller.h_q_mj, NUM_MOTORS),
            (controller.h_dq_mj, NUM_MOTORS),
            (controller.h_act_mj, NUM_MOTORS),
            (controller.h_ang, 3),
            (controller.h_quat, 4),
        ):
            assert len(buf) == HISTORY_LEN
            assert all(frame.shape == (width,) for frame in buf)

    def test_quaternion_history_starts_upright(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        for frame in controller.h_quat:
            np.testing.assert_allclose(frame, [1.0, 0.0, 0.0, 0.0])

    def test_last_action_starts_at_zero(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        np.testing.assert_allclose(controller.last_action_mj, np.zeros(NUM_MOTORS))

    def test_reset_clears_state_after_stepping(self, make_controller: MakeController) -> None:
        controller, _ = make_controller(action=np.ones(NUM_MOTORS, np.float32))
        controller.run_step(token_action(np.ones(swb.TOKEN_DIM, np.float32)), make_lowstate())

        controller.reset()
        assert echoed_token(controller) == pytest.approx(NEUTRAL_TOKEN)
        np.testing.assert_allclose(controller.last_action_mj, np.zeros(NUM_MOTORS))
        for frame in controller.h_q_mj:
            np.testing.assert_allclose(frame, np.zeros(NUM_MOTORS))


class TestTokenHandling:
    def test_first_tick_seeds_neutral(self, make_controller: MakeController) -> None:
        """With no token in the action, the decoder must still see a valid idle latent."""
        controller, decoder = make_controller()
        controller.run_step({}, make_lowstate())
        np.testing.assert_allclose(decoder.last_input[TOKEN_SLICE], NEUTRAL_TOKEN)

    def test_token_reaches_decoder(self, make_controller: MakeController) -> None:
        controller, decoder = make_controller()
        token = np.linspace(-1.0, 1.0, swb.TOKEN_DIM, dtype=np.float32)
        controller.run_step(token_action(token), make_lowstate())
        np.testing.assert_allclose(decoder.last_input[TOKEN_SLICE], token, atol=1e-6)

    def test_partial_token_is_never_spliced_into_the_latent(self, make_controller: MakeController) -> None:
        """All 64 keys are required: without them the decoder sees the neutral token, whole."""
        controller, decoder = make_controller()
        partial = token_action(np.zeros(swb.TOKEN_DIM, np.float32))
        partial.pop(f"{swb.TOKEN_ACTION_PREFIX}.7.pos")

        controller.run_step(partial, make_lowstate())

        np.testing.assert_allclose(decoder.last_input[TOKEN_SLICE], NEUTRAL_TOKEN)

    def test_no_token_is_kept_between_ticks(self, make_controller: MakeController) -> None:
        """The robot session holds the last command; a tick handed none decodes the neutral token."""
        controller, decoder = make_controller()
        controller.run_step(token_action(np.full(swb.TOKEN_DIM, 0.25, np.float32)), make_lowstate())

        controller.run_step({}, make_lowstate())

        np.testing.assert_allclose(decoder.last_input[TOKEN_SLICE], NEUTRAL_TOKEN)
        assert echoed_token(controller) == pytest.approx(NEUTRAL_TOKEN)

    def test_state_echoes_last_token(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        token = np.linspace(0.0, 1.0, swb.TOKEN_DIM, dtype=np.float32)
        controller.run_step(token_action(token), make_lowstate())

        state = controller.observation_state()
        assert len(state) == swb.TOKEN_DIM
        echoed = np.array(
            [state[f"{swb.TOKEN_STATE_PREFIX}.{i}.pos"] for i in range(swb.TOKEN_DIM)],
            dtype=np.float32,
        )
        np.testing.assert_allclose(echoed, token, atol=1e-6)

    def test_state_neutral_before_first_tick(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        state = controller.observation_state()
        echoed = [state[f"{swb.TOKEN_STATE_PREFIX}.{i}.pos"] for i in range(swb.TOKEN_DIM)]
        np.testing.assert_allclose(echoed, NEUTRAL_TOKEN)


class TestSessionToken:
    """The decoder input under a ControlledRobot, which holds the session's last command."""

    @pytest.fixture
    def session(self, make_controller: MakeController, tmp_path: Path) -> Iterator[Session]:
        controller, decoder = make_controller()
        driver = FakeDriver(
            FakeDriverConfig(id="fake", calibration_dir=tmp_path), joints=G1_POLICY_JOINTS, direct=()
        )
        robot = ControlledRobot(driver, controller)
        robot.connect()
        yield robot, decoder
        robot.disconnect()

    def test_session_starts_on_the_neutral_token(self, session: Session) -> None:
        _, decoder = session
        np.testing.assert_allclose(decoder.wait_token(), NEUTRAL_TOKEN)

    def test_a_token_is_decoded_until_the_next_one(self, session: Session) -> None:
        robot, decoder = session
        token = np.linspace(-1.0, 1.0, swb.TOKEN_DIM, dtype=np.float32)

        robot.send_action(token_action(token))

        np.testing.assert_allclose(decoder.wait_token(count=4), token, atol=1e-6)

    @pytest.mark.parametrize("dropped", [0, 7, swb.TOKEN_DIM - 1])
    def test_partial_token_is_rejected_and_the_last_whole_one_kept(
        self, session: Session, dropped: int
    ) -> None:
        robot, decoder = session
        token = np.linspace(-1.0, 1.0, swb.TOKEN_DIM, dtype=np.float32)
        robot.send_action(token_action(token))
        partial = token_action(np.zeros(swb.TOKEN_DIM, np.float32))
        partial.pop(f"{swb.TOKEN_ACTION_PREFIX}.{dropped}.pos")

        with pytest.raises(ValueError, match="64 command values together.*holds 63"):
            robot.send_action(partial)

        np.testing.assert_allclose(decoder.wait_token(), token, atol=1e-6)

    def test_reset_returns_to_the_neutral_token(self, session: Session) -> None:
        robot, decoder = session
        robot.send_action(token_action(np.ones(swb.TOKEN_DIM, np.float32)))
        decoder.wait_token()

        robot.reset()

        np.testing.assert_allclose(decoder.wait_token(), NEUTRAL_TOKEN)
        assert robot.get_observation()[f"{swb.TOKEN_STATE_PREFIX}.0.pos"] == pytest.approx(NEUTRAL_TOKEN[0])

    def test_reconnect_returns_to_the_neutral_token(self, session: Session) -> None:
        robot, decoder = session
        robot.send_action(token_action(np.ones(swb.TOKEN_DIM, np.float32)))
        decoder.wait_token()

        robot.disconnect()
        robot.connect()

        np.testing.assert_allclose(decoder.wait_token(), NEUTRAL_TOKEN)

    def test_expired_token_is_neither_reported_nor_fed_back(
        self, make_controller: MakeController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The step after a discarded one still sees the last published token and action."""
        clock = FakeClock()
        config = swb.SonicWholeBodyConfig(command_timeout_s=0.3, feedback_timeout_s=5.0)
        controller, decoder = make_controller(action=np.ones(NUM_MOTORS, np.float32), config=config)
        driver = FakeDriver(
            FakeDriverConfig(id="fake", calibration_dir=tmp_path),
            clock=clock,
            joints=G1_POLICY_JOINTS,
            direct=(),
        )
        robot = ControlledRobot(driver, controller, clock=clock)
        published = token_action(np.full(swb.TOKEN_DIM, 0.25, np.float32))
        expired = token_action(np.full(swb.TOKEN_DIM, 1.0, np.float32))
        original = decoder.run
        discarded, resumed = threading.Event(), threading.Event()
        next_input: list[np.ndarray] = []
        reported: list[dict[str, float]] = []

        def run(names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            if discarded.is_set() and not resumed.is_set():
                next_input.append(feed["obs"][0].copy())
                reported.append(robot.get_observation())
                resumed.set()
            elif feed["obs"][0][0] == 1.0:
                clock.advance(0.4)  # The token expires during inference.
                discarded.set()
                return [np.full((1, NUM_MOTORS), 9.0, np.float32)]
            return original(names, feed)

        monkeypatch.setattr(decoder, "run", run)
        robot.connect()
        try:
            robot.send_action(published)
            driver.wait_for("targets", count=2)
            robot.send_action(expired)
            assert resumed.wait(2.0), "no step followed the discarded one"
        finally:
            robot.disconnect()

        assert reported == [published]
        np.testing.assert_array_equal(next_input[0][TOKEN_SLICE], NEUTRAL_TOKEN)
        np.testing.assert_array_equal(next_input[0][NEWEST_ACT], 1.0)
        assert 9.0 not in next_input[0][ACT_START:GRAVITY_START]


class TestDeploymentProfile:
    """The maintained remote-inference profile must describe this controller's contract."""

    PROFILE = Path(__file__).parents[2] / "examples/remote_inference/unitree_g1_sonic.yaml"

    def test_profile_pins_the_token_contract(self) -> None:
        import draccus

        from lerobot.remote_inference.configs import ServerConfig

        cfg = draccus.parse(ServerConfig, config_path=str(self.PROFILE), args=[])
        token_names = tuple(f"{swb.TOKEN_ACTION_PREFIX}.{i}.pos" for i in range(swb.TOKEN_DIM))

        assert cfg.robot_type == "unitree_g1"
        assert cfg.action_feature.names == token_names
        state = next(feature for feature in cfg.features if feature.name == "observation.state")
        # The client sends the echo under the same keys, and the server checks names and order.
        assert state.names == token_names
        assert state.shape == cfg.action_feature.shape == (swb.TOKEN_DIM,)
        assert state.semantics == cfg.action_feature.semantics == cfg.semantics


class TestDecoderInputAssembly:
    def test_proprio_lands_in_newest_slot(self, make_controller: MakeController) -> None:
        controller, decoder = make_controller()
        q = np.linspace(0.1, 2.9, NUM_MOTORS, dtype=np.float32)
        dq = np.linspace(-1.0, 1.0, NUM_MOTORS, dtype=np.float32)
        gyro = (0.1, 0.2, 0.3)
        controller.run_step({}, make_lowstate(q=q, dq=dq, gyro=gyro))

        obs = decoder.last_input
        np.testing.assert_allclose(obs[NEWEST_ANG], gyro, atol=1e-6)
        np.testing.assert_allclose(
            obs[NEWEST_Q], q[MUJOCO_TO_ISAACLAB] - DEFAULT_ANGLES[MUJOCO_TO_ISAACLAB], atol=1e-6
        )
        np.testing.assert_allclose(obs[NEWEST_DQ], dq[MUJOCO_TO_ISAACLAB], atol=1e-6)

    def test_older_frames_start_empty(self, make_controller: MakeController) -> None:
        """Only the newest slot of each block is filled one tick after a reset."""
        controller, decoder = make_controller()
        q = np.full(NUM_MOTORS, 1.0, np.float32)
        controller.run_step({}, make_lowstate(q=q, dq=q, gyro=(1.0, 1.0, 1.0)))

        obs = decoder.last_input
        np.testing.assert_allclose(obs[ANG_START : Q_START - 3], 0.0)
        np.testing.assert_allclose(obs[Q_START : DQ_START - NUM_MOTORS], 0.0)
        np.testing.assert_allclose(obs[DQ_START : ACT_START - NUM_MOTORS], 0.0)

    def test_gravity_uses_imu_quaternion(self, make_controller: MakeController) -> None:
        controller, decoder = make_controller()
        quat = (np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0)  # 90 deg about x
        controller.run_step({}, make_lowstate(quat=quat))

        normalised = np.array(quat, np.float32) / (np.linalg.norm(quat) + 1e-8)
        expected = get_gravity_orientation(normalised)
        obs = decoder.last_input
        np.testing.assert_allclose(obs[NEWEST_GRAVITY], expected, atol=1e-6)
        # The nine older frames still hold the upright quaternion seeded by reset().
        np.testing.assert_allclose(obs[GRAVITY_START : GRAVITY_START + 3], [0.0, 0.0, -1.0], atol=1e-6)

    def test_previous_action_is_fed_back(self, make_controller: MakeController) -> None:
        """The decoder sees its own previous output in the action-history block."""
        action = np.linspace(-2.0, 2.0, NUM_MOTORS, dtype=np.float32)
        controller, decoder = make_controller(action=action)

        controller.run_step({}, make_lowstate())
        np.testing.assert_allclose(decoder.last_input[NEWEST_ACT], 0.0)

        controller.run_step({}, make_lowstate())
        np.testing.assert_allclose(decoder.last_input[NEWEST_ACT], action, atol=1e-6)

    def test_history_length_is_bounded(self, make_controller: MakeController) -> None:
        controller, decoder = make_controller()
        for i in range(HISTORY_LEN + 5):
            controller.run_step({}, make_lowstate(q=np.full(NUM_MOTORS, float(i), np.float32)))

        assert len(controller.h_q_mj) == HISTORY_LEN
        assert len(controller.h_quat) == HISTORY_LEN
        assert decoder.last_input.shape == (swb.DECODER_INPUT_DIM,)

    def test_input_is_finite(self, make_controller: MakeController) -> None:
        controller, decoder = make_controller(action=np.ones(NUM_MOTORS, np.float32))
        controller.run_step(token_action(np.ones(swb.TOKEN_DIM, np.float32)), make_lowstate())
        assert np.all(np.isfinite(decoder.last_input))

    def test_zero_quaternion_is_safe(self, make_controller: MakeController) -> None:
        """The 1e-8 epsilon in the normalisation guards a dropped IMU frame."""
        controller, decoder = make_controller()
        controller.run_step({}, make_lowstate(quat=(0.0, 0.0, 0.0, 0.0)))
        assert np.all(np.isfinite(decoder.last_input))


class TestJointTargets:
    def test_targets_add_scaled_residual(self, make_controller: MakeController) -> None:
        action = np.arange(NUM_MOTORS, dtype=np.float32)
        controller, _ = make_controller(action=action)

        targets = controller.run_step({}, make_lowstate())

        expected = DEFAULT_ANGLES + action[ISAACLAB_TO_MUJOCO] * ACTION_SCALE
        for joint in G1_29_JointIndex:
            assert targets[f"{joint.name}.q"] == pytest.approx(expected[joint.value], abs=1e-6)

    def test_returns_one_key_per_joint(self, make_controller: MakeController) -> None:
        controller, _ = make_controller()
        targets = controller.run_step({}, make_lowstate())
        assert set(targets) == {f"{joint.name}.q" for joint in G1_29_JointIndex}
        assert len(targets) == NUM_MOTORS

    def test_targets_are_plain_floats(self, make_controller: MakeController) -> None:
        """publish_lowcmd writes these straight into the SDK message."""
        controller, _ = make_controller(action=np.ones(NUM_MOTORS, np.float32))
        targets = controller.run_step({}, make_lowstate())
        assert all(type(v) is float for v in targets.values())

    def test_zero_residual_holds_the_home_pose(self, make_controller: MakeController) -> None:
        controller, _ = make_controller(action=np.zeros(NUM_MOTORS, np.float32))
        targets = controller.run_step({}, make_lowstate())
        for joint in G1_29_JointIndex:
            assert targets[f"{joint.name}.q"] == pytest.approx(DEFAULT_ANGLES[joint.value], abs=1e-6)

    def test_residual_is_reordered(self, make_controller: MakeController) -> None:
        """A non-identity permutation must actually be applied to the decoder output."""
        action = np.arange(NUM_MOTORS, dtype=np.float32)
        controller, _ = make_controller(action=action)
        targets = controller.run_step({}, make_lowstate())

        produced = np.array([targets[f"{j.name}.q"] for j in G1_29_JointIndex], dtype=np.float32)
        unpermuted = DEFAULT_ANGLES + action * ACTION_SCALE
        assert not np.allclose(produced, unpermuted)


class TestLoadPolicy:
    def test_unknown_policy_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown policy type"):
            swb.load_policy(policy_type="does_not_exist")
