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

"""Crash safety of the replay buffer datasets that the learner writes at every checkpoint."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("grpc")

from lerobot.configs.default import DatasetConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.rl import learner
from lerobot.rl.buffer import ReplayBuffer
from lerobot.rl.train_rl import TrainRLServerPipelineConfig
from lerobot.utils.constants import ACTION, CHECKPOINTS_DIR, LAST_CHECKPOINT_LINK, OBS_STATE

pytestmark = pytest.mark.dataset

REPO_ID = "dummy/repo"


def make_buffer(value: float, num_frames: int = 3) -> ReplayBuffer:
    """A buffer of one episode whose states all equal `value`, to tell datasets apart."""
    buffer = ReplayBuffer(10, "cpu", [OBS_STATE], use_drq=False)
    for i in range(num_frames):
        state = {OBS_STATE: torch.full((1, 2), value)}
        buffer.add(state, torch.zeros(1, 2), 0.0, state, i == num_frames - 1, False)
    return buffer


@pytest.fixture
def cfg(tmp_path):
    make_buffer(value=7.0).to_lerobot_dataset(REPO_ID, root=tmp_path / "demos")
    cfg = TrainRLServerPipelineConfig(
        dataset=DatasetConfig(repo_id=REPO_ID, root=str(tmp_path / "demos")),
        policy=GaussianActorConfig(
            device="cpu",
            input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,))},
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
            online_buffer_capacity=10,
            offline_buffer_capacity=10,
        ),
        output_dir=tmp_path / "run",
    )
    cfg.output_dir.mkdir()
    cfg.resume = True
    return cfg


def resumed_states(buffer: ReplayBuffer) -> list[float]:
    return buffer.states[OBS_STATE][: len(buffer), 0].tolist() if len(buffer) else []


def dump(cfg, value: float) -> None:
    learner._atomic_dataset_dump(make_buffer(value), REPO_ID, 10, str(cfg.output_dir / "dataset"))


def fail_during_dump(self, repo_id, fps, root):
    """Stand-in for `ReplayBuffer.to_lerobot_dataset` that leaves a half-written dataset behind."""
    (Path(root) / "meta").mkdir(parents=True)
    raise OSError("No space left on device")


def test_dump_replaces_previous_dataset(cfg):
    dump(cfg, 1.0)
    dump(cfg, 2.0)

    assert os.listdir(cfg.output_dir) == ["dataset"]
    assert resumed_states(learner.initialize_replay_buffer(cfg, "cpu", "cpu")) == [2.0] * 3


def test_failed_dump_keeps_previous_dataset(cfg, monkeypatch):
    dump(cfg, 1.0)
    with monkeypatch.context() as m, pytest.raises(OSError):
        m.setattr(ReplayBuffer, "to_lerobot_dataset", fail_during_dump)
        dump(cfg, 2.0)

    assert resumed_states(learner.initialize_replay_buffer(cfg, "cpu", "cpu")) == [1.0] * 3

    # The next dump clears what the failed one left behind.
    dump(cfg, 3.0)
    assert os.listdir(cfg.output_dir) == ["dataset"]


def test_failed_swap_restores_previous_dataset(cfg, monkeypatch):
    dump(cfg, 1.0)
    rename = os.rename

    def fail_to_move_partial(src, dst):
        if src.endswith(".partial"):
            raise OSError("Input/output error")
        rename(src, dst)

    with monkeypatch.context() as m, pytest.raises(OSError):
        m.setattr(os, "rename", fail_to_move_partial)
        dump(cfg, 2.0)

    assert (cfg.output_dir / "dataset").is_dir()
    assert resumed_states(learner.initialize_replay_buffer(cfg, "cpu", "cpu")) == [1.0] * 3


@pytest.mark.parametrize("previous_dump", [False, True])
def test_interrupt_after_swap_keeps_new_dataset(cfg, monkeypatch, previous_dump):
    if previous_dump:
        dump(cfg, 1.0)
    rename = os.rename

    def interrupt_after_moving_partial(src, dst):
        rename(src, dst)
        if src.endswith(".partial"):
            raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(os, "rename", interrupt_after_moving_partial)
        dump(cfg, 2.0)

    assert resumed_states(learner.initialize_replay_buffer(cfg, "cpu", "cpu")) == [2.0] * 3


@pytest.mark.parametrize("dataset_name", ["dataset", "dataset_offline"])
def test_resume_recovers_dataset_killed_between_renames(cfg, dataset_name):
    # State on disk when the process is killed after moving the previous dataset away.
    make_buffer(1.0).to_lerobot_dataset(REPO_ID, fps=10, root=cfg.output_dir / f"{dataset_name}.old")
    make_buffer(2.0).to_lerobot_dataset(REPO_ID, fps=10, root=cfg.output_dir / f"{dataset_name}.partial")

    initialize = {
        "dataset": learner.initialize_replay_buffer,
        "dataset_offline": learner.initialize_offline_replay_buffer,
    }[dataset_name]
    assert resumed_states(initialize(cfg, "cpu", "cpu")) == [1.0] * 3


def test_resume_after_first_dump_failed(cfg, monkeypatch):
    monkeypatch.setattr(learner, "save_checkpoint", lambda **kwargs: None)
    cfg.env = SimpleNamespace(task=None)
    with monkeypatch.context() as m:
        m.setattr(ReplayBuffer, "to_lerobot_dataset", fail_during_dump)
        # The policy checkpoint is already written at this point, so this does not raise.
        learner.save_training_checkpoint(
            cfg=cfg,
            optimization_step=1,
            online_steps=10,
            interaction_message=None,
            policy=None,
            optimizers={},
            replay_buffer=make_buffer(1.0),
            offline_replay_buffer=make_buffer(7.0),
            dataset_repo_id=REPO_ID,
        )
    assert (cfg.output_dir / CHECKPOINTS_DIR / LAST_CHECKPOINT_LINK).exists()
    assert not (cfg.output_dir / "dataset").exists()

    # There is no previous dataset to go back to: restart from an empty online buffer and the demonstrations.
    online_buffer = learner.initialize_replay_buffer(cfg, "cpu", "cpu")
    offline_buffer = learner.initialize_offline_replay_buffer(cfg, "cpu", "cpu")

    assert len(online_buffer) == 0
    assert resumed_states(offline_buffer) == [7.0] * 3
