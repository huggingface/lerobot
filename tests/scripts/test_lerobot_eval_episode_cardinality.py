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

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.scripts import lerobot_eval  # noqa: E402
from lerobot.utils.constants import ACTION, DONE, OBS_STR, REWARD  # noqa: E402
from tests.fixtures.dummy_checkpoint_policy import make_dummy_policy  # noqa: E402

pytestmark = pytest.mark.dataset


def _rollout_batch(batch_size: int) -> dict:
    return {
        ACTION: torch.zeros(batch_size, 2, 1),
        "reward": torch.zeros(batch_size, 2),
        "success": torch.zeros(batch_size, 2, dtype=torch.bool),
        "done": torch.ones(batch_size, 2, dtype=torch.bool),
        OBS_STR: {
            "observation.state": torch.zeros(batch_size, 3, 1),
        },
    }


@pytest.mark.parametrize("n_episodes", range(1, 8))
def test_eval_policy_returns_exactly_requested_episode_data(monkeypatch, n_episodes):
    batch_size = 3
    n_batches = (n_episodes + batch_size - 1) // batch_size
    rollouts = iter([_rollout_batch(batch_size) for _ in range(n_batches)])

    monkeypatch.setattr(lerobot_eval, "rollout", lambda **_: next(rollouts))

    env = SimpleNamespace(
        num_envs=batch_size,
        unwrapped=SimpleNamespace(metadata={"render_fps": 10}),
    )
    policy = make_dummy_policy()

    info = lerobot_eval.eval_policy(
        env=env,
        policy=policy,
        env_preprocessor=None,
        env_postprocessor=None,
        preprocessor=None,
        postprocessor=None,
        n_episodes=n_episodes,
        return_episode_data=True,
    )

    episode_ids = torch.unique(info["episodes"]["episode_index"]).tolist()
    assert episode_ids == list(range(n_episodes))
    assert len(info["per_episode"]) == n_episodes
    assert info["aggregated"]["n_episodes"] == n_episodes
    assert info["episodes"]["index"].tolist() == list(range(2 * n_episodes))


def _unequal_rollout() -> tuple[dict, torch.Tensor]:
    done_indices = torch.tensor([0, 2, 1])
    rollout = {
        ACTION: torch.arange(9, dtype=torch.float32).reshape(3, 3, 1),
        "reward": torch.arange(9, dtype=torch.float32).reshape(3, 3),
        "success": torch.tensor([[True, False, False], [False, False, True], [False, True, False]]),
        "done": torch.arange(3)[None, :] >= done_indices[:, None],
        OBS_STR: {"observation.state": torch.arange(12, dtype=torch.float32).reshape(3, 4, 1)},
    }
    return rollout, done_indices


@pytest.mark.parametrize("n_episodes", [None, 1, 2, 3])
def test_compile_episode_data_preserves_leading_trajectories(n_episodes):
    rollout, done_indices = _unequal_rollout()
    kwargs = {"n_episodes": n_episodes} if n_episodes is not None else {}
    data = lerobot_eval._compile_episode_data(
        rollout, done_indices, start_episode_index=5, start_data_index=11, fps=10, **kwargs
    )
    count = 3 if n_episodes is None else n_episodes
    lengths = [2, 4, 3][:count]
    assert data["index"].tolist() == list(range(11, 11 + sum(lengths)))
    assert data["episode_index"].tolist() == [
        5 + slot for slot, length in enumerate(lengths) for _ in range(length)
    ]

    start = 0
    for slot, length in enumerate(lengths):
        stop = start + length
        assert data["frame_index"][start:stop].tolist() == [*range(length - 1), length - 2]
        torch.testing.assert_close(
            data["timestamp"][start:stop],
            torch.tensor([*range(length - 1), length - 2], dtype=torch.float32) / 10,
        )
        torch.testing.assert_close(
            data["observation.state"][start:stop], rollout[OBS_STR]["observation.state"][slot, :length]
        )
        for output_key, source_key in (
            (ACTION, ACTION),
            (REWARD, "reward"),
            (DONE, "done"),
            ("next.success", "success"),
        ):
            transitions = rollout[source_key][slot, : length - 1]
            torch.testing.assert_close(
                data[output_key][start:stop], torch.cat([transitions, transitions[-1:]])
            )
        start = stop


@pytest.mark.parametrize("n_episodes", [-1, 0, 4])
def test_compile_episode_data_rejects_invalid_episode_count(n_episodes):
    rollout, done_indices = _unequal_rollout()
    with pytest.raises(ValueError, match=r"n_episodes must be in"):
        lerobot_eval._compile_episode_data(
            rollout, done_indices, start_episode_index=0, start_data_index=0, fps=10, n_episodes=n_episodes
        )
