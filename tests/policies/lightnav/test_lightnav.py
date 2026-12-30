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

"""Model-adapter contract tests without model weights, a GPU, or a server."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies import LightNavConfig, PreTrainedPolicy, get_policy_class, make_pre_post_processors
from lerobot.policies.lightnav import modeling_lightnav as modeling
from lerobot.policies.lightnav.modeling_lightnav import LightNavPolicy
from lerobot.teleoperators import TeleoperatorConfig

CAMERA = "observation.images.front"
TASK = "Go to the chair."


class FakeAgent:
    def __init__(self):
        self.H = 2
        self.engine = SimpleNamespace(
            bundle=SimpleNamespace(model=torch.nn.Linear(1, 1), video_fps=4, device="cpu")
        )
        self.waypoints = np.array([[0.2, -0.1, 0.3], [0.4, 0.6, 1.2]], dtype=np.float32)
        self.calls = []
        self.resets = []
        self.reset()

    def reset(self, instruction=""):
        self.instruction = instruction
        self.frames = []
        self.resets.append(instruction)

    def observe(self, frame):
        self.frames.append(frame.copy())

    def predict_waypoints(self, instruction, task_type="tracking"):
        assert not torch.is_grad_enabled()
        self.calls.append((instruction, task_type))
        return self.waypoints, "<act_l0_1>", 10.0


@pytest.fixture
def runtime(monkeypatch):
    agent = FakeAgent()
    build = Mock(return_value=agent)
    monkeypatch.setattr(modeling, "build_tracking_agent", build, raising=False)
    monkeypatch.setattr(modeling, "require_package", Mock())
    return agent, build


@pytest.fixture
def config(tmp_path):
    return LightNavConfig(model_path=str(tmp_path), chunk_size=2, device="cpu")


@pytest.fixture
def policy(config, runtime):
    return LightNavPolicy(config)


def batch(task=TASK, image=None):
    if image is None:
        image = torch.zeros(1, 3, 4, 5)
        image[:, 0] = 1.0
        image[:, 1] = 0.5
    return {CAMERA: image, "task": [task]}


def test_factory_loads_local_navigation_model(config, runtime):
    agent, build = runtime
    policy = get_policy_class("lightnav")(config)
    assert isinstance(policy, PreTrainedPolicy)
    assert "lightnav" not in TeleoperatorConfig.get_known_choices()
    build.assert_called_once_with(
        model_path=config.model_path, backend="hf", task_key="vlnce", max_new_tokens=64, device="cpu"
    )
    assert policy.model is agent.engine.bundle.model
    assert list(policy.parameters()) == list(policy.model.parameters())
    assert not policy.model.training
    assert policy.observation_fps == 4


def test_predict_preserves_waypoints_and_rgb_channels(policy, runtime):
    agent, _ = runtime
    actions = policy.predict_action_chunk(batch())
    torch.testing.assert_close(actions, torch.from_numpy(agent.waypoints).unsqueeze(0))
    assert actions.shape == (1, 2, 3)
    assert actions.dtype == torch.float32
    assert agent.calls == [(TASK, "vlnce_traj")]
    assert agent.frames[0].shape == (4, 5, 3)
    assert agent.frames[0].dtype == np.uint8
    np.testing.assert_array_equal(agent.frames[0][0, 0], [255, 128, 0])
    actions.zero_()
    assert agent.waypoints[0, 0] == pytest.approx(0.2)


def test_first_waypoint_uses_fresh_inference_without_playback_queue(policy, runtime):
    agent, _ = runtime
    first = policy.select_action(batch())
    agent.waypoints += 1
    second = policy.select_action(batch())
    torch.testing.assert_close(second, first + 1)
    assert len(agent.frames) == len(agent.calls) == 2


def test_history_lifetime_follows_task_and_episode(policy, runtime):
    agent, _ = runtime
    policy.predict_action_chunk(batch())
    policy.predict_action_chunk(batch())
    assert len(agent.frames) == 2
    policy.drop_queued_actions()
    assert len(agent.frames) == 2
    policy.predict_action_chunk(batch("Turn left"))
    assert agent.instruction == "Turn left"
    assert len(agent.frames) == 1
    policy.reset()
    assert agent.frames == []
    assert agent.instruction == ""
    policy.predict_action_chunk(batch("Turn left"))
    assert len(agent.frames) == 1


def test_zero_waypoints_remain_zero_without_arrival_latch(policy, runtime):
    agent, _ = runtime
    agent.waypoints.fill(0)
    assert not policy.predict_action_chunk(batch()).any()
    agent.waypoints.fill(1)
    assert policy.predict_action_chunk(batch()).all()


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(3, 4, 5),
        torch.zeros(2, 3, 4, 5),
        torch.zeros(1, 3, 0, 5),
        torch.zeros(1, 3, 4, 5, dtype=torch.uint8),
        torch.full((1, 3, 4, 5), float("nan")),
        torch.full((1, 3, 4, 5), 2.0),
    ],
)
def test_rejects_bad_images_before_observing(policy, runtime, image):
    with pytest.raises(ValueError):
        policy.predict_action_chunk(batch(image=image))
    assert not runtime[0].frames


@pytest.mark.parametrize("task", [None, "", "  ", 3])
def test_rejects_missing_instructions(policy, task):
    with pytest.raises(ValueError, match="instruction"):
        policy.predict_action_chunk(batch(task))


@pytest.mark.parametrize(
    "waypoints",
    [np.zeros((1, 3)), np.zeros((2, 4)), np.full((2, 3), float("nan")), np.full((2, 3), float("inf"))],
)
def test_rejects_bad_model_outputs(policy, runtime, waypoints):
    runtime[0].waypoints = waypoints
    with pytest.raises(ValueError, match="invalid waypoints"):
        policy.predict_action_chunk(batch())


def test_model_errors_propagate(policy, runtime):
    runtime[0].predict_waypoints = Mock(side_effect=RuntimeError("generation failed"))
    with pytest.raises(RuntimeError, match="generation failed"):
        policy.predict_action_chunk(batch())


def test_horizon_mismatch_rejected(config, runtime):
    runtime[0].H = 10
    with pytest.raises(ValueError, match="checkpoint predicts 10"):
        LightNavPolicy(config)


def test_temporal_history_is_not_advertised_as_current_frame_inference(policy):
    spec = policy.chunk_inference_spec()
    assert not spec.current_observation_only
    assert spec.retains_session_state
    assert spec.prediction_steps == 2
    with pytest.raises(ValueError, match="inference options"):
        policy.predict_action_chunk(batch(), inference_delay=1)


def test_model_device_and_processor_contract(policy, runtime):
    policy.to(dtype=torch.float64)
    pre, post = make_pre_post_processors(policy.config)
    actions = post(policy.predict_action_chunk(pre(batch())))
    assert next(policy.model.parameters()).dtype == torch.float64
    assert runtime[0].engine.bundle.device == next(policy.model.parameters()).device
    assert actions.shape == (1, 2, 3)
    torch.testing.assert_close(actions, torch.from_numpy(runtime[0].waypoints).unsqueeze(0))


def test_adapter_config_roundtrip_reloads_external_checkpoint(policy, runtime, tmp_path):
    destination = tmp_path / "adapter"
    policy.save_pretrained(destination)
    assert {p.name for p in destination.iterdir()} == {"config.json"}
    restored = LightNavPolicy.from_pretrained(destination)
    assert restored.config.model_path == policy.config.model_path
    assert runtime[1].call_count == 2
    assert restored.config.action_feature_names == ["forward_m", "lateral_m", "yaw_rad"]
    pre, post = make_pre_post_processors(restored.config, pretrained_path=destination)
    assert post(restored.predict_action_chunk(pre(batch()))).shape == (1, 2, 3)


def test_missing_runtime_explains_dependency_limitation(config, monkeypatch):
    monkeypatch.setattr(modeling, "require_package", Mock(side_effect=ImportError("not installed")))
    with pytest.raises(ImportError, match="upstream dependency pins"):
        LightNavPolicy(config)


def test_missing_model_path():
    with pytest.raises(ValueError, match="model_path"):
        LightNavPolicy(LightNavConfig())


def test_nonexistent_model_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        LightNavPolicy(LightNavConfig(model_path=str(tmp_path / "missing")))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 0},
        {"chunk_size": 1.5},
        {"chunk_size": True},
        {"max_new_tokens": 0},
        {"n_obs_steps": 2},
        {"input_features": {CAMERA: PolicyFeature(FeatureType.VISUAL, (1, 4, 5))}},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        LightNavConfig(**kwargs)


def test_real_upstream_loader_history_and_decoder_without_model_weights(tmp_path, monkeypatch):
    # Optional source-level conformance check. Only replace GPU model construction;
    # use the real loader, frame buffer, navigation prompt selection and decoder.
    upstream = pytest.importorskip("lightnav.tracking")
    centroids = np.zeros((2, 2, 3), dtype=np.float32)
    centroids[1] = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    vocab = tmp_path / "traj_vocab"
    vocab.mkdir()
    np.save(vocab / "centroids_whole_chunk_K2_h2.npy", centroids)
    (tmp_path / "eval_config.json").write_text(
        '{"tasks":{"vlnce":{"traj_vocab_path":"traj_vocab","traj_vocab_K":2,"predict_horizon":2}}}'
    )
    bundle = SimpleNamespace(
        model=torch.nn.Linear(1, 1), video_size=(4, 5), video_fps=4, num_history_frames=3
    )
    engine = SimpleNamespace(
        bundle=bundle, reset_episode_state=Mock(), generate_from_frames=Mock(return_value=("<traj_1>", 1.0))
    )
    build_engine = Mock(return_value=(engine, bundle))
    monkeypatch.setattr(upstream, "build_engine", build_engine)
    monkeypatch.setattr(modeling, "build_tracking_agent", upstream.build_tracking_agent, raising=False)
    monkeypatch.setattr(modeling, "require_package", Mock())
    policy = LightNavPolicy(LightNavConfig(model_path=str(tmp_path), chunk_size=2))
    for _ in range(4):
        result = policy.predict_action_chunk(batch())
    torch.testing.assert_close(result, torch.from_numpy(centroids[1]).unsqueeze(0))
    frames, instruction = engine.generate_from_frames.call_args.args
    assert frames.shape == (3, 3, 4, 5)
    torch.testing.assert_close(frames[-1, :, 0, 0], torch.tensor([1.0, 128 / 255 * 2 - 1, -1.0]))
    assert instruction == TASK
    assert engine.generate_from_frames.call_args.kwargs["frame_ids"] == [1, 2, 3]
    assert engine.generate_from_frames.call_args.kwargs["task_type"] == "vlnce_traj"
    assert build_engine.call_args.kwargs["task_type"] == "vlnce"
    policy.reset()
    policy.predict_action_chunk(batch())
    assert engine.generate_from_frames.call_args.kwargs["frame_ids"] == [0]
