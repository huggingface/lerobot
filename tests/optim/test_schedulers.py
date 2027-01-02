# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import pytest
import torch
from packaging.version import Version
from torch.optim.lr_scheduler import LambdaLR

from lerobot.optim.schedulers import (
    CosineAnnealingWithWarmupSchedulerConfig,
    CosineDecayWithWarmupSchedulerConfig,
    DiffuserSchedulerConfig,
    VQBeTSchedulerConfig,
    WarmupStableDecaySchedulerConfig,
    load_scheduler_state,
    save_scheduler_state,
)
from lerobot.utils.constants import SCHEDULER_STATE
from lerobot.utils.import_utils import is_package_available


@pytest.mark.skipif(not is_package_available("diffusers"), reason="diffusers not installed")
def test_diffuser_scheduler(optimizer):
    config = DiffuserSchedulerConfig(name="cosine", num_warmup_steps=5)
    scheduler = config.build(optimizer, num_training_steps=100)
    assert isinstance(scheduler, LambdaLR)

    optimizer.step()  # so that we don't get torch warning
    scheduler.step()
    expected_state_dict = {
        "_get_lr_called_within_step": False,
        "_last_lr": [0.0002],
        "_step_count": 2,
        "base_lrs": [0.001],
        "last_epoch": 1,
        "lr_lambdas": [None],
    }

    if Version(torch.__version__) >= Version("2.8"):
        expected_state_dict["_is_initial"] = False

    assert scheduler.state_dict() == expected_state_dict


def test_vqbet_scheduler(optimizer):
    config = VQBeTSchedulerConfig(num_warmup_steps=10, num_vqvae_training_steps=20, num_cycles=0.5)
    scheduler = config.build(optimizer, num_training_steps=100)
    assert isinstance(scheduler, LambdaLR)

    optimizer.step()
    scheduler.step()
    expected_state_dict = {
        "_get_lr_called_within_step": False,
        "_last_lr": [0.001],
        "_step_count": 2,
        "base_lrs": [0.001],
        "last_epoch": 1,
        "lr_lambdas": [None],
    }

    if Version(torch.__version__) >= Version("2.8"):
        expected_state_dict["_is_initial"] = False

    assert scheduler.state_dict() == expected_state_dict


def test_cosine_decay_with_warmup_scheduler(optimizer):
    config = CosineDecayWithWarmupSchedulerConfig(
        num_warmup_steps=10, num_decay_steps=90, peak_lr=0.01, decay_lr=0.001
    )
    scheduler = config.build(optimizer, num_training_steps=100)
    assert isinstance(scheduler, LambdaLR)

    optimizer.step()
    scheduler.step()
    expected_state_dict = {
        "_get_lr_called_within_step": False,
        "_last_lr": [0.0001818181818181819],
        "_step_count": 2,
        "base_lrs": [0.001],
        "last_epoch": 1,
        "lr_lambdas": [None],
    }

    if Version(torch.__version__) >= Version("2.8"):
        expected_state_dict["_is_initial"] = False

    assert scheduler.state_dict() == expected_state_dict


def test_warmup_stable_decay_scheduler(optimizer):
    config = WarmupStableDecaySchedulerConfig(
        num_warmup_steps=10, num_decay_steps=80, num_stable_steps=10, decay_type="linear"
    )
    scheduler = config.build(optimizer, num_training_steps=100)
    assert isinstance(scheduler, LambdaLR)

    optimizer.step()
    scheduler.step()
    expected_state_dict = {
        "_get_lr_called_within_step": False,
        "_last_lr": [0.0001],
        "_step_count": 2,
        "base_lrs": [0.001],
        "last_epoch": 1,
        "lr_lambdas": [None],
    }

    if Version(torch.__version__) >= Version("2.8"):
        expected_state_dict["_is_initial"] = False

    assert scheduler.state_dict() == expected_state_dict


def test_save_scheduler_state(scheduler, tmp_path):
    save_scheduler_state(scheduler, tmp_path)
    assert (tmp_path / SCHEDULER_STATE).is_file()


def test_save_load_scheduler_state(scheduler, tmp_path):
    save_scheduler_state(scheduler, tmp_path)
    loaded_scheduler = load_scheduler_state(scheduler, tmp_path)

    assert scheduler.state_dict() == loaded_scheduler.state_dict()


def test_cosine_annealing_with_warmup_clamps_past_training_steps(optimizer):
    config = CosineAnnealingWithWarmupSchedulerConfig(num_warmup_steps=10)
    scheduler = config.build(optimizer, num_training_steps=20)
    lr_lambda = scheduler.lr_lambdas[0]

    assert lr_lambda(0) == pytest.approx(0.0)
    assert lr_lambda(5) == pytest.approx(0.5)
    assert lr_lambda(10) == pytest.approx(1.0)
    assert lr_lambda(15) == pytest.approx(0.5)
    assert lr_lambda(20) == pytest.approx(0.0)
    # Stepping past num_training_steps must stay at 0.0 instead of rebounding toward peak LR.
    assert lr_lambda(21) == pytest.approx(0.0)
    assert lr_lambda(30) == pytest.approx(0.0)
    assert lr_lambda(100) == pytest.approx(0.0)


@pytest.mark.parametrize("decay_type", ["linear", "cosine", "1-sqrt"])
def test_warmup_stable_decay_short_training_horizon_does_not_drop_at_warmup_end(optimizer, decay_type):
    # num_training_steps < num_warmup_steps + num_decay_steps with num_stable_steps=None
    config = WarmupStableDecaySchedulerConfig(
        num_warmup_steps=10,
        num_decay_steps=20,
        num_stable_steps=None,
        decay_type=decay_type,
        min_lr_ratio=0.1,
    )
    scheduler = config.build(optimizer, num_training_steps=15)
    lr_lambda = scheduler.lr_lambdas[0]

    # At the end of warmup, decay must begin smoothly from 1.0 rather than jumping mid-decay.
    assert lr_lambda(10) == pytest.approx(1.0)
    assert lr_lambda(11) < 1.0
    assert lr_lambda(30) == pytest.approx(0.1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_warmup_steps": -1, "num_decay_steps": 10},
        {"num_warmup_steps": 10, "num_decay_steps": -1},
        {"num_warmup_steps": 10, "num_decay_steps": 10, "num_stable_steps": -1},
        {"num_warmup_steps": 10, "num_decay_steps": 10, "min_lr_ratio": -0.1},
        {"num_warmup_steps": 10, "num_decay_steps": 10, "min_lr_ratio": 1.1},
    ],
)
def test_warmup_stable_decay_validates_config_bounds(kwargs):
    with pytest.raises(ValueError):
        WarmupStableDecaySchedulerConfig(**kwargs)
