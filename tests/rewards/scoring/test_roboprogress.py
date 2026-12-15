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

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.scores import load_scores
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import PolicyProcessorPipeline, ProcessorStep
from lerobot.rewards import score_dataset
from lerobot.rewards.roboprogress import (
    ROBOPROGRESS_PROGRESS_SIGNAL,
    ROBOPROGRESS_SUBTASK_PRIMITIVES,
    ROBOPROGRESS_SUBTASK_SIGNAL,
    ROBOPROGRESS_SUCCESS_PROBABILITY_SIGNAL,
    RoboProgressConfig,
)
from lerobot.rewards.roboprogress.modeling_roboprogress import RoboProgressOutput
from lerobot.rewards.roboprogress.scoring_roboprogress import (
    RoboProgressFrameScorer,
    _nearest_fill,
    _sample_prefix_indices,
    _select_target_frames,
    make_roboprogress_frame_scorer,
)

pytestmark = pytest.mark.dataset

FAKE_VLM_CONFIG = {"model_type": "fake", "text_config": {"hidden_size": 8, "vocab_size": 108}}


@dataclass
class _FrameIdsEncoderStep(ProcessorStep):
    image_key: str = "observation.images.top"
    task_key: str = "task"
    tasks: list[str | None] = field(default_factory=list)

    def __call__(self, transition):
        self.tasks.append(transition[TransitionKey.COMPLEMENTARY_DATA].get(self.task_key))
        observation = dict(transition[TransitionKey.OBSERVATION])
        observation["observation.encoded"] = observation[self.image_key][:, :, 0, 0, 0]
        return {**transition, TransitionKey.OBSERVATION: observation}

    def transform_features(self, features):
        return features


class _FakeModel:
    def __init__(self, config: RoboProgressConfig) -> None:
        self.config = config
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self

    def predict_progress(self, batch):
        encoded = batch["observation.encoded"]
        progress = encoded.float() / 10.0
        success = (encoded.float() > 2.0).float()
        bsz, seq_len = encoded.shape
        subtask_indices = (encoded.long() % len(ROBOPROGRESS_SUBTASK_PRIMITIVES)).clamp(min=0)
        return RoboProgressOutput(
            progress=progress,
            success_probability=success,
            object_box=torch.zeros((bsz, seq_len, 4)),
            subtask_scores=torch.zeros((bsz, seq_len, len(ROBOPROGRESS_SUBTASK_PRIMITIVES))),
            subtask_indices=subtask_indices,
        )


def test_sample_prefix_indices_short_and_long():
    assert _sample_prefix_indices(2, 8).tolist() == [0, 1, 2, 2, 2, 2, 2, 2]
    long_indices = _sample_prefix_indices(14, 8)
    assert long_indices.shape == (8,)
    assert long_indices[0] == 0
    assert long_indices[-1] == 14
    assert np.all(np.diff(long_indices) >= 0)


def test_select_target_frames_and_nearest_fill():
    assert _select_target_frames(6, 1).tolist() == [0, 1, 2, 3, 4, 5]
    assert _select_target_frames(6, 2).tolist() == [0, 2, 4, 5]
    filled = _nearest_fill(
        np.array([0, 2, 4, 5], dtype=np.int64),
        np.array([1, 3, 5, 7], dtype=np.int64),
        np.arange(6, dtype=np.int64),
    )
    assert filled.tolist() == [1, 1, 3, 3, 5, 7]


def test_make_roboprogress_frame_scorer_removes_frame_cap(monkeypatch):
    import lerobot.rewards.roboprogress.scoring_roboprogress as scoring_mod

    config = RoboProgressConfig(device="cpu", vlm_config=FAKE_VLM_CONFIG)
    model = SimpleNamespace(config=config)
    preprocessor = object()
    received = {}

    def fake_make_processors(received_config):
        received["config"] = received_config
        return preprocessor, object()

    monkeypatch.setattr(scoring_mod, "make_roboprogress_pre_post_processors", fake_make_processors)
    scorer = make_roboprogress_frame_scorer(model, batch_size=4)

    assert scorer.preprocessor is preprocessor
    assert scorer.batch_size == 4
    assert received["config"].max_frames is None
    assert config.max_frames == 8


@pytest.mark.parametrize("stride", [1, 2])
def test_score_dataset_writes_roboprogress_signals(tmp_path, stride):
    dataset = LeRobotDataset.create(
        repo_id="test/roboprogress_score",
        fps=10,
        root=tmp_path / "dataset",
        features={
            "observation.images.top": {"dtype": "image", "shape": (8, 8, 3), "names": ["h", "w", "c"]},
        },
        use_videos=False,
    )
    for frame_idx in range(6):
        dataset.add_frame(
            {
                "observation.images.top": np.full((8, 8, 3), frame_idx, dtype=np.uint8),
                "task": "pick up the cube",
            }
        )
    dataset.save_episode()
    dataset.finalize()

    cfg = RoboProgressConfig(
        device="cpu",
        num_subsampled_frames=4,
        stride=stride,
        vlm_config=FAKE_VLM_CONFIG,
    )
    scorer = RoboProgressFrameScorer(
        _FakeModel(cfg),
        PolicyProcessorPipeline(steps=[_FrameIdsEncoderStep()]),
        batch_size=2,
    )
    score_dataset(dataset, scorer)

    scores = load_scores(dataset, "roboprogress")
    assert len(scores) == 6
    assert ROBOPROGRESS_PROGRESS_SIGNAL in scores.column_names
    assert ROBOPROGRESS_SUCCESS_PROBABILITY_SIGNAL in scores.column_names
    assert ROBOPROGRESS_SUBTASK_SIGNAL in scores.column_names
    assert np.allclose(scores[ROBOPROGRESS_PROGRESS_SIGNAL], np.arange(6) / 255.0 / 10.0, atol=1e-4)


def test_roboprogress_frame_scorer_rejects_invalid_batch_size():
    cfg = RoboProgressConfig(device="cpu", vlm_config=FAKE_VLM_CONFIG)
    with pytest.raises(ValueError, match="batch_size"):
        RoboProgressFrameScorer(
            _FakeModel(cfg),
            PolicyProcessorPipeline(steps=[_FrameIdsEncoderStep()]),
            batch_size=0,
        )


def test_roboprogress_frame_scorer_provenance_records_settings():
    cfg = RoboProgressConfig(
        device="cpu",
        pretrained_path="user/roboprogress-custom",
        pretrained_revision="abc123",
        num_subsampled_frames=6,
        stride=2,
        vlm_config=FAKE_VLM_CONFIG,
    )
    scorer = RoboProgressFrameScorer(
        _FakeModel(cfg),
        PolicyProcessorPipeline(steps=[_FrameIdsEncoderStep()]),
    )
    provenance = scorer.provenance
    assert provenance["model"] == {
        "type": "roboprogress",
        "id": "user/roboprogress-custom",
        "revision": "abc123",
    }
    assert provenance["scorer"]["version"] == 1
    assert provenance["scorer"]["options"]["num_subsampled_frames"] == 6
    assert provenance["scorer"]["options"]["stride"] == 2
    assert "device" not in provenance["scorer"]["options"]


@pytest.mark.parametrize("filtered", [False, True])
def test_roboprogress_frame_scorer_supports_episode_filtered_dataset_views(tmp_path, filtered):
    root = tmp_path / "dataset"
    dataset = LeRobotDataset.create(
        repo_id="test/roboprogress_filtered",
        fps=10,
        root=root,
        features={
            "observation.images.top": {"dtype": "image", "shape": (8, 8, 3), "names": ["h", "w", "c"]},
        },
        use_videos=False,
    )
    for ep in range(2):
        for frame_idx in range(4):
            dataset.add_frame(
                {
                    "observation.images.top": np.full((8, 8, 3), ep * 10 + frame_idx, dtype=np.uint8),
                    "task": f"task {ep}",
                }
            )
        dataset.save_episode()
    dataset.finalize()

    view = LeRobotDataset("test/roboprogress_filtered", root=root, episodes=[1] if filtered else None)
    cfg = RoboProgressConfig(device="cpu", num_subsampled_frames=4, vlm_config=FAKE_VLM_CONFIG)
    scorer = RoboProgressFrameScorer(
        _FakeModel(cfg),
        PolicyProcessorPipeline(steps=[_FrameIdsEncoderStep()]),
        batch_size=2,
    )
    signals = scorer.score_episode(view, episode_index=1)
    assert signals.frame_indices.tolist() == [0, 1, 2, 3]
    expected = (10.0 + np.arange(4)) / 255.0 / 10.0
    assert np.allclose(signals.signals[ROBOPROGRESS_PROGRESS_SIGNAL], expected, atol=1e-4)
