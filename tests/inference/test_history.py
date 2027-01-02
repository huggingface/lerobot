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

import numpy as np
import pytest
import torch

from lerobot.inference import ExecutionRecord
from lerobot.utils.constants import OBS_ACTION

STATE = "observation.state"
FPS = 10


def run_episode(record: ExecutionRecord, frames: int, times: list[float] | None = None) -> None:
    """Tick ``frames`` times; tick ``t`` observes ``t`` and dispatches command ``100 + t``."""
    for t in range(frames):
        record.observe(t / FPS if times is None else times[t], {STATE: np.array([t], dtype=np.float32)})
        record.dispatched(np.array([100 + t], dtype=np.float32))


def padded_command() -> np.ndarray:
    return np.array([-1], dtype=np.float32)


@pytest.mark.dataset
# Request and sampled ticks both jitter, so frames match exactly below a quarter interval each.
@pytest.mark.parametrize("jitter", [0.0, 0.2])
def test_live_history_matches_the_dataset_window(tmp_path, empty_lerobot_dataset_factory, jitter):
    """At every frame, live sampling returns the frames and padding a training batch holds."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    offsets, command_offsets = (-6, -3, 0), (-4, -2, -1)
    features = {
        STATE: {"dtype": "float32", "shape": (1,), "names": ["t"]},
        "action": {"dtype": "float32", "shape": (1,), "names": ["t"]},
    }
    dataset = empty_lerobot_dataset_factory(
        root=tmp_path / "ds", features=features, use_videos=False, fps=FPS
    )
    frames = 12
    for t in range(frames):
        dataset.add_frame(
            {STATE: torch.tensor([t], dtype=torch.float32), "action": torch.tensor([100.0 + t]), "task": "x"}
        )
    dataset.save_episode()
    dataset.finalize()
    loaded = LeRobotDataset(
        dataset.repo_id,
        root=dataset.root,
        delta_timestamps={STATE: [o / FPS for o in offsets], "action": [o / FPS for o in command_offsets]},
    )
    record = ExecutionRecord(
        {STATE: offsets[:-1], OBS_ACTION: command_offsets},
        interval=1 / FPS,
        action_padding_value=padded_command,
    )
    rng = np.random.default_rng(0)
    times = [(t + rng.uniform(-jitter, jitter)) / FPS for t in range(frames)]
    for t in range(frames):
        record.observe(times[t], {STATE: np.array([t], dtype=np.float32)})
        history = record.sample(times[t])
        expected = loaded[t]
        past = [value.item() for value in history[STATE]]
        assert past == expected[STATE].reshape(len(offsets), -1)[:-1, 0].tolist()
        assert list(history[f"pad.time.{STATE}"]) == expected[f"pad.time.{STATE}"][:-1].tolist()
        assert list(history[f"pad.time.{OBS_ACTION}"]) == expected["pad.time.action"].tolist()
        real = [
            value.item()
            for value, pad in zip(history[OBS_ACTION], history[f"pad.time.{OBS_ACTION}"], strict=True)
            if not pad
        ]
        dataset_commands = expected["action"].reshape(len(command_offsets), -1)[:, 0].tolist()
        pads = expected["pad.time.action"].tolist()
        assert real == [value for value, pad in zip(dataset_commands, pads, strict=True) if not pad]
        record.dispatched(np.array([100 + t], dtype=np.float32))


def test_a_gap_uses_the_nearest_frame():
    record = ExecutionRecord(
        {STATE: (-10, -5)},
        interval=1 / FPS,
    )
    times = [t / FPS for t in range(20) if not 7 <= t <= 13]  # a 0.7 s stall
    for time in times:
        record.observe(time, {STATE: np.array([round(time * FPS)], dtype=np.float32)})
    history = record.sample(times[-1])
    assert [v.item() for v in history[STATE]] == [6, 14]
    assert history[f"pad.time.{STATE}"] == (False, False)


def test_commands_are_the_ones_in_effect_and_exclude_the_current_tick():
    record = ExecutionRecord(
        {OBS_ACTION: (-3, -2, -1)},
        interval=1 / FPS,
        action_padding_value=padded_command,
    )
    for t in range(5):
        record.observe(t / FPS, {})
        if t != 3:  # tick 3 held: the command in effect stays tick 2's
            record.dispatched(np.array([100 + t], dtype=np.float32))
    record.observe(5 / FPS, {})
    record.dispatched(np.array([105], dtype=np.float32))
    history = record.sample(5 / FPS)
    assert [v.item() for v in history[OBS_ACTION]] == [102, 102, 104]
    assert history[f"pad.time.{OBS_ACTION}"] == (False, False, False)
    record.clear()
    record.observe(0.0, {})
    history = record.sample(0.0)
    assert history[f"pad.time.{OBS_ACTION}"] == (True, True, True)
    assert [v.item() for v in history[OBS_ACTION]] == [-1, -1, -1]


@pytest.mark.parametrize("array", [np.array, torch.tensor])
def test_history_owns_the_observation_and_command_buffers(array):
    record = ExecutionRecord({STATE: (-1,), OBS_ACTION: (-1,)}, interval=1)
    state, command = array([1]), array([2])
    record.observe(0, {STATE: state})
    record.dispatched(command)
    state[0] = command[0] = 3
    record.observe(1, {STATE: state})
    history = record.sample(1)
    assert history[STATE][0].item() == 1
    assert history[OBS_ACTION][0].item() == 2


def test_a_hold_outlives_the_history_window():
    record = ExecutionRecord({OBS_ACTION: (-2, -1)}, interval=1, action_padding_value=padded_command)
    record.observe(0, {})
    record.dispatched(np.array([10]))
    for tick in range(1, 21):
        record.observe(tick, {})
    record.dispatched(np.array([20]))
    record.observe(21, {})
    history = record.sample(21)
    assert [v.item() for v in history[OBS_ACTION]] == [10, 20]
    assert history[f"pad.time.{OBS_ACTION}"] == (False, False)
    record.clear()
    record.observe(0, {})
    assert record.sample(0)[f"pad.time.{OBS_ACTION}"] == (True, True)
