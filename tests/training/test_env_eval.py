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

"""Tests for the simulator evaluation inside the training loop (--env_eval_freq)."""

from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from tests.fixtures.toy_env import ToyEnvConfig
from tests.training.test_ema import make_dummy_dataset, make_train_config

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("video_paths", [[], ["eval_episode_0.mp4"]])
def test_train_logs_an_eval_video_only_if_there_is_one(tmp_path, monkeypatch, video_paths):
    pytest.importorskip("accelerate", reason="accelerate is required (install lerobot[training])")
    pytest.importorskip("diffusers", reason="diffusers is required (install lerobot[diffusion])")
    from lerobot.scripts import lerobot_train

    overall = {"eval_s": 1.0, "avg_sum_reward": 0.0, "pc_success": 0.0, "video_paths": video_paths}
    trackio_logger = MagicMock()
    monkeypatch.setattr(lerobot_train, "make_trackio_logger", lambda cfg: trackio_logger)
    monkeypatch.setattr(lerobot_train, "_make_eval_envs", lambda *args: nullcontext({}))
    monkeypatch.setattr(lerobot_train, "eval_policy_all", lambda **kwargs: {"overall": overall})

    cfg = make_train_config(make_dummy_dataset(tmp_path), tmp_path / "run", steps=1)
    cfg.env = ToyEnvConfig()
    cfg.env_eval_freq = 1
    cfg.save_checkpoint = False
    lerobot_train.train(cfg)

    assert [call.args[0] for call in trackio_logger.log_video.call_args_list] == video_paths
