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

from queue import Queue
from threading import Event
from typing import Any

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from examples.tutorial.rl.hilserl_example import LOG_EVERY, run_learner
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac import SACAlgorithm
from lerobot.rl.buffer import ReplayBuffer
from lerobot.utils.constants import ACTION, OBS_STATE

pytestmark = pytest.mark.dataset

STATE_DIM = 4
ACTION_DIM = 2
BATCH_SIZE = 8
ONLINE, OFFLINE = 0.0, 1.0


def make_transition(value: float) -> dict[str, Any]:
    """Build a transition whose state and next state are filled with ``value``, to tell the buffers apart."""
    return {
        "state": {OBS_STATE: torch.full((1, STATE_DIM), value)},
        "action": torch.zeros(1, ACTION_DIM),
        "reward": 0.0,
        "next_state": {OBS_STATE: torch.full((1, STATE_DIM), value)},
        "done": False,
        "truncated": False,
        "complementary_info": {"is_intervention": False},
    }


@pytest.mark.timeout(60)  # the learner loops until shutdown, so fail instead of hanging if it never trains
def test_learner_trains_on_both_buffers_and_logs_critic_loss(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = GaussianActorConfig(
        device="cpu",
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        online_step_before_learning=BATCH_SIZE,
    )
    online_buffer = ReplayBuffer(capacity=BATCH_SIZE, device="cpu", state_keys=[OBS_STATE])
    offline_buffer = ReplayBuffer(capacity=BATCH_SIZE, device="cpu", state_keys=[OBS_STATE])
    for _ in range(BATCH_SIZE):
        offline_buffer.add(**make_transition(OFFLINE))

    transitions_queue: Queue[list[dict[str, Any]]] = Queue()
    transitions_queue.put([make_transition(ONLINE) for _ in range(BATCH_SIZE)])
    parameters_queue: Queue[dict[str, Any]] = Queue()
    shutdown_event = Event()

    batches = []
    critic_losses = []
    update = SACAlgorithm.update

    def recording_update(self, batch_iterator):
        batches.append(next(batch_iterator))
        stats = update(self, batch_iterator)
        critic_losses.append(stats.losses["loss_critic"])
        if len(critic_losses) == LOG_EVERY:
            shutdown_event.set()  # the learner finishes this step, then leaves its loop
        return stats

    monkeypatch.setattr(SACAlgorithm, "update", recording_update)

    run_learner(
        transitions_queue,
        parameters_queue,
        shutdown_event,
        GaussianActorPolicy(config),
        online_buffer,
        offline_buffer,
        batch_size=BATCH_SIZE,
        device="cpu",
    )

    expected = torch.tensor([ONLINE] * (BATCH_SIZE // 2) + [OFFLINE] * (BATCH_SIZE // 2))
    expected = expected.unsqueeze(1).expand(-1, STATE_DIM)
    assert len(batches) == LOG_EVERY
    for batch in batches:
        torch.testing.assert_close(batch["state"][OBS_STATE], expected)
        torch.testing.assert_close(batch["next_state"][OBS_STATE], expected)
        assert batch[ACTION].shape == (BATCH_SIZE, ACTION_DIM)
        assert batch["reward"].shape == (BATCH_SIZE,)
    assert f"Training step {LOG_EVERY}, critic_loss: {critic_losses[-1]:.4f}," in capsys.readouterr().out
    assert "policy" in parameters_queue.get_nowait()
