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
"""The one chunk loop: windows from the config, chunk playback, predictions per chunk."""

from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lerobot.configs.sampling import FrameSampler
from lerobot.configs.types import FeatureType, FrameOffsets
from lerobot.inference import SyncInferenceEngine, commit_action, next_interpolated_action, policy_history
from lerobot.lerobot_types import PolicyOutput
from lerobot.policies import ExecutionMode
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.utils.action_interpolator import ActionInterpolator
from lerobot.utils.constants import ACTION, OBS_ACTION, OBS_ENV_STATE, OBS_STATE
from tests.inference.policy_helpers import ConformingPolicy, subtask_config, tiny_config
from tests.inference.rtc_helpers import Pipeline


@dataclass
class WindowConfig(ACTConfig):
    """A config whose training samples reach two frames into the past and one into the future."""

    @property
    def training_sampler(self) -> FrameSampler:
        window = (-4, -2, 0, 2)
        return FrameSampler(
            FrameOffsets(
                observation={FeatureType.STATE: window, FeatureType.ENV: window},
                action=range(self.chunk_size),
            )
        )

    @property
    def inference_frame_offsets(self) -> FrameOffsets:
        window = (-4, -2, 0)
        return FrameOffsets(observation={FeatureType.STATE: window, FeatureType.ENV: window})


def window_config(**kwargs) -> WindowConfig:
    return WindowConfig(**{**vars(tiny_config()), **kwargs})


class RecordingPolicy(ConformingPolicy):
    """Records every chunk call; returns actions encoding the call index."""

    name = "recording_sync_engine"

    def __init__(self, config, spec_changes=None):
        super().__init__(config)
        self.batches: list[dict] = []
        self.spec_changes = spec_changes or {}

    def chunk_inference_spec(self):
        return replace(super().chunk_inference_spec(), **self.spec_changes)

    def predict_action_chunk(self, batch) -> PolicyOutput:
        self.batches.append({key: value.clone() for key, value in batch.items() if torch.is_tensor(value)})
        steps = self.chunk_inference_spec().prediction_steps
        return {
            ACTION: torch.arange(steps, dtype=torch.float32).repeat(3, 1).T[None] + 100 * len(self.batches)
        }


@dataclass
class WithCommands(WindowConfig):
    @property
    def inference_frame_offsets(self) -> FrameOffsets:
        observation = {**super().inference_frame_offsets.observation, FeatureType.ACTION: (-2, -1)}
        return FrameOffsets(observation=observation)


def test_inputs_are_the_offsets_of_the_inference_frame_offsets():
    config = WithCommands(**vars(tiny_config()))
    assert config.inference_frame_offsets.of(OBS_STATE, FeatureType.STATE) == (-4, -2, 0)
    assert tiny_config().inference_frame_offsets.of(OBS_STATE, FeatureType.STATE) is None  # the current frame
    # The current frame comes with the observation: the history holds the offsets before it.
    assert policy_history(config) == {OBS_STATE: (-4, -2), OBS_ENV_STATE: (-4, -2), OBS_ACTION: (-2, -1)}


def test_a_window_reaching_the_past_must_include_the_current_frame():
    @dataclass
    class Broken(ACTConfig):
        @property
        def inference_frame_offsets(self) -> FrameOffsets:
            return FrameOffsets(observation={FeatureType.STATE: (-2, -1)})

    with pytest.raises(ValueError, match="current frame"):
        policy_history(Broken(**vars(tiny_config())))


def test_a_window_for_a_feature_the_policy_does_not_read_fails():
    @dataclass
    class Misnamed(ACTConfig):
        @property
        def inference_frame_offsets(self) -> FrameOffsets:
            return FrameOffsets(observation={"observation.images.wrist": (-2, 0)})

    with pytest.raises(ValueError, match="wrist"):
        policy_history(Misnamed(**vars(tiny_config())))


@pytest.mark.dataset
def test_chunk_batches_are_the_training_samples(tmp_path, empty_lerobot_dataset_factory):
    """At every chunk boundary the policy sees what ``LeRobotDataset[t]`` holds for its offsets ``<= 0``."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    fps, frames = 10, 14
    features = {
        OBS_STATE: {"dtype": "float32", "shape": (3,), "names": ["a", "b", "c"]},
        OBS_ENV_STATE: {"dtype": "float32", "shape": (3,), "names": ["a", "b", "c"]},
        ACTION: {"dtype": "float32", "shape": (3,), "names": ["a", "b", "c"]},
    }
    dataset = empty_lerobot_dataset_factory(
        root=tmp_path / "ds", features=features, use_videos=False, fps=fps
    )
    for t in range(frames):
        value = torch.full((3,), float(t))
        dataset.add_frame({OBS_STATE: value, OBS_ENV_STATE: -value, ACTION: value, "task": "x"})
    dataset.save_episode()
    dataset.finalize()
    config = window_config()
    loaded = LeRobotDataset(dataset.repo_id, root=dataset.root, training_sampler=config.training_sampler)

    policy = RecordingPolicy(config)
    executor = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    calls = []
    for t in range(frames):
        if not executor.queued_actions:
            calls.append(t)
        sample = loaded[t]
        executor.step(
            {OBS_STATE: sample[OBS_STATE][2:3], OBS_ENV_STATE: sample[OBS_ENV_STATE][2:3]}, float(t)
        )

    assert calls == list(range(0, frames, 3))  # n_action_steps of each 8-action chunk
    for t, batch in zip(calls, policy.batches, strict=True):
        expected = loaded[t]
        for key in (OBS_STATE, OBS_ENV_STATE):
            torch.testing.assert_close(batch[key][0], expected[key][:3])  # offsets -4, -2, 0
            assert batch[f"{key}_is_pad"][0].tolist() == expected[f"{key}_is_pad"][:3].tolist()


def test_chunks_play_back_their_execution_steps_and_predictions_ride_on_their_first_action():
    class Predicting(RecordingPolicy):
        name = "predicting_executor"

        def predict_action_chunk(self, batch) -> PolicyOutput:
            actions = super().predict_action_chunk(batch)[ACTION]
            return {ACTION: actions, "prediction.subtask": [f"chunk {len(self.batches)}"]}

    policy = Predicting(subtask_config())
    executor = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    actions, predictions = [], []
    for t in range(7):
        actions.append(
            executor.step({OBS_STATE: torch.zeros(1, 3), OBS_ENV_STATE: torch.zeros(1, 3)}, float(t))
        )
        predictions.append(executor.prediction)
    assert [a[0, 0].item() for a in actions] == [100, 101, 102, 200, 201, 202, 300]
    subtasks = [p["prediction.subtask"][0] if p else None for p in predictions]
    assert subtasks == ["chunk 1", None, None, "chunk 2", None, None, "chunk 3"]


def test_streamed_blocks_share_the_initial_batch_and_are_discarded_on_task_change():
    closed = []

    class Streaming(RecordingPolicy):
        name = "streaming"

        def iter_action_blocks(self, batch, steps):
            try:
                actions = batch[OBS_STATE][:, None].expand(-1, steps, -1)
                yield actions[:, :1]
                yield actions[:, 1:]
            finally:
                closed.append(batch["task"])

    policy = Streaming(tiny_config())
    engine = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    state = torch.arange(6.0).reshape(2, 3)
    for t, task, expected in [(0, "a", 0), (1, "a", 0), (2, "b", 2), (3, "c", 3)]:
        batch = {OBS_STATE: state + t, "task": [task, task]}
        torch.testing.assert_close(engine.step(batch, float(t)), state + expected)
        engine.record_dispatch()
    engine.stop()
    assert closed == [["a", "a"], ["b", "b"], ["c", "c"]]


@pytest.mark.parametrize("length", [0, 3])
def test_invalid_stream_cannot_supply_a_later_action(length):
    class Broken(RecordingPolicy):
        name = "broken_stream"

        def iter_action_blocks(self, batch, steps):
            yield batch[OBS_STATE][:, None]
            if length:
                yield torch.zeros(1, length, 3)

    engine = SyncInferenceEngine(Broken(tiny_config()), Pipeline(), Pipeline())
    engine.step({OBS_STATE: torch.zeros(1, 3)}, 0.0)
    with pytest.raises(ValueError, match="action block"):
        engine.step({OBS_STATE: torch.zeros(1, 3)}, 1.0)
    new = torch.ones(1, 3)
    torch.testing.assert_close(engine.step({OBS_STATE: new}, 2.0), new)
    engine.stop()


def test_a_chunk_of_the_wrong_length_is_rejected():
    policy = RecordingPolicy(tiny_config(), {"prediction_steps": 9})
    policy.predict_action_chunk = lambda batch: {ACTION: torch.zeros(1, 8, 3)}
    executor = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    with pytest.raises(ValueError, match=r"must return \[B, 9, A\]"):
        executor.step({OBS_STATE: torch.zeros(1, 3), OBS_ENV_STATE: torch.zeros(1, 3)}, 0.0)


def test_complete_execution_plays_every_returned_action_of_shorter_chunks():
    changes = {"execution_steps": 8, "modes": (ExecutionMode.CHUNK,), "complete_execution": True}
    policy = RecordingPolicy(window_config(), changes)
    lengths = iter([4, 8, 8])
    policy.predict_action_chunk = lambda batch: (
        policy.batches.append(dict(batch)) or {ACTION: torch.zeros(1, next(lengths), 3)}
    )
    executor = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    calls = []
    for t in range(13):
        if not executor.queued_actions:
            calls.append(t)
        executor.step({OBS_STATE: torch.zeros(1, 3), OBS_ENV_STATE: torch.full((1, 3), float(t))}, float(t))
        executor.record_dispatch()
    assert calls == [0, 4, 12]
    # Each call observes the result of the previous chunk's last action: its window ends there.
    assert policy.batches[1][OBS_ENV_STATE][0, :, 0].tolist() == [0.0, 2.0, 4.0]
    assert policy.batches[2][OBS_ENV_STATE][0, :, 0].tolist() == [8.0, 10.0, 12.0]


def test_dropping_queued_actions_predicts_on_the_next_tick():
    policy = RecordingPolicy(tiny_config())
    executor = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    observation = {OBS_STATE: torch.zeros(1, 3), OBS_ENV_STATE: torch.zeros(1, 3)}
    executor.step(observation, 0.0)
    executor.drop_queued_actions()
    assert executor.step(observation, 1.0)[0, 0].item() == 200
    executor.reset()
    assert policy.resets == 2 and executor.step(observation, 0.0)[0, 0].item() == 300


@pytest.mark.parametrize("failure", ["hold", "write"])
def test_failed_dispatch_keeps_the_last_successful_command(failure, monkeypatch):
    clock = SimpleNamespace(observation_time=0.0)
    policy = RecordingPolicy(WithCommands(**vars(tiny_config())))
    engine = SyncInferenceEngine(policy, Pipeline(), Pipeline(), robot_wrapper=clock)
    engine.reset()
    interpolator = ActionInterpolator()
    frame = {OBS_STATE: np.zeros(3, dtype=np.float32), OBS_ENV_STATE: np.zeros(3, dtype=np.float32)}
    send = Mock()
    assert next_interpolated_action(engine, interpolator, frame) is not None
    assert commit_action(engine, interpolator, send)
    clock.observation_time = 1.0
    assert next_interpolated_action(engine, interpolator, frame) is not None
    if failure == "hold":
        monkeypatch.setattr(engine, "hold_for_planner", lambda: True)
        assert not commit_action(engine, interpolator, send)
        send.assert_called_once()
    else:
        send.side_effect = OSError("write failed")
        with pytest.raises(OSError):
            commit_action(engine, interpolator, send)
    clock.observation_time = 2.0
    engine.get_action(frame)
    assert policy.batches[-1][OBS_ACTION][0, :, 0].tolist() == [100, 100]


def test_batch_size_and_instruction_changes_during_playback():
    policy = RecordingPolicy(tiny_config())
    engine = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    engine.reset()
    observation = {OBS_STATE: torch.zeros(1, 3), OBS_ENV_STATE: torch.zeros(1, 3)}
    assert engine.step({**observation, "task": ["a"]}, 0.0)[0, 0].item() == 100
    engine.record_dispatch()
    assert engine.step({**observation, "task": ["b"]}, 1.0)[0, 0].item() == 200
    pair = {key: value.repeat(2, 1) for key, value in observation.items()}
    with pytest.raises(ValueError, match="sizes disagree"):
        engine.step({**pair, OBS_STATE: observation[OBS_STATE]}, 2.0)
    with pytest.raises(ValueError, match="Batch size"):
        engine.step(pair, 2.0)
    engine.reset()
    # The test policy always returns one row, even when two were requested.
    with pytest.raises(ValueError, match="B = 2"):
        engine.step(pair, 0.0)


def test_interrupted_complete_chunk_restarts_the_policy():
    changes = {"execution_steps": 8, "modes": (ExecutionMode.CHUNK,), "complete_execution": True}
    policy = RecordingPolicy(window_config(), changes)
    engine = SyncInferenceEngine(policy, Pipeline(), Pipeline())
    observation = {OBS_STATE: torch.zeros(1, 3), OBS_ENV_STATE: torch.zeros(1, 3)}
    engine.step(observation, 0.0)
    initial_resets = policy.resets
    # The environment failed to apply the first action. No dispatch was confirmed.
    assert engine.step(observation, 1.0)[0, 0].item() == 200
    assert policy.resets == initial_resets + 1
