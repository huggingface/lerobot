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
"""TrainPipelineConfig integration for the distributed fields: fail-fasts + config compat."""

import logging
from types import SimpleNamespace

import draccus
import pytest

from lerobot.configs.accelerator import ActivationCheckpointingMode
from lerobot.configs.default import DatasetConfig
from lerobot.configs.parallelism import ContextParallelConfig, ParallelismConfig
from lerobot.configs.train import CheckpointFormat, TrainPipelineConfig
from lerobot.optim.optimizers import AdamConfig, MultiAdamConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.evo1.configuration_evo1 import Evo1Config


def make_cfg(**overrides) -> TrainPipelineConfig:
    cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id="lerobot/dummy"))
    for name, value in overrides.items():
        setattr(cfg, name, value)
    return cfg


def sharded() -> ParallelismConfig:
    return ParallelismConfig(dp_shard=-1)


class TestDistributedFailFasts:
    def test_defaults_pass(self):
        make_cfg()._validate_distributed()

    def test_cp_reserved(self):
        cfg = make_cfg(parallelism=ParallelismConfig(context_parallel=ContextParallelConfig(ring_degree=2)))
        with pytest.raises(ValueError, match="not implemented"):
            cfg._validate_distributed()

    def test_cfg_parallel_training_rejected(self):
        cfg = make_cfg(parallelism=ParallelismConfig(cfg_parallel=2))
        with pytest.raises(ValueError, match="inference-only"):
            cfg._validate_distributed()

    def test_compile_placeholder(self):
        cfg = make_cfg()
        cfg.accelerator.compile.enabled = True
        with pytest.raises(ValueError, match="compile"):
            cfg._validate_distributed()

    def test_activation_checkpointing_placeholder(self):
        cfg = make_cfg()
        cfg.accelerator.activation_checkpointing.mode = ActivationCheckpointingMode.FULL
        with pytest.raises(ValueError, match="activation_checkpointing"):
            cfg._validate_distributed()

    def test_dcp_format_requires_sharding(self):
        cfg = make_cfg(checkpoint_format=CheckpointFormat.DCP)
        with pytest.raises(ValueError, match="sharded"):
            cfg._validate_distributed()
        cfg.parallelism = sharded()
        cfg._validate_distributed()

    @pytest.mark.parametrize("mixed_precision", ["no", "bf16", "fp16"])
    def test_every_precision_is_allowed_when_sharded(self, mixed_precision):
        """fp16 was rejected under sharding while the GradScaler-over-DTensor path was
        unverified; accelerate builds a plain GradScaler for FSDP2 and torch reduces the
        overflow flag across the mesh, so all three precisions are now in scope."""
        cfg = make_cfg(parallelism=sharded())
        cfg.accelerator.mixed_precision = mixed_precision
        cfg._validate_distributed()

    def test_fp16_rejected_on_cpu(self):
        """accelerate skips the whole fp16 branch on CPU, so the run would silently be fp32."""
        cfg = make_cfg()
        cfg.policy = SimpleNamespace(device="cpu")
        cfg.accelerator.mixed_precision = "fp16"
        with pytest.raises(ValueError, match="fp16 requires an accelerator device"):
            cfg._validate_distributed()

        cfg.accelerator.mixed_precision = "bf16"
        cfg._validate_distributed()
        cfg.accelerator.mixed_precision = "fp16"
        cfg.policy = SimpleNamespace(device="cuda")
        cfg._validate_distributed()

    def test_env_eval_rejected_when_sharded(self):
        cfg = make_cfg(parallelism=sharded(), env_eval_freq=1000)
        cfg.env = object()  # any configured env triggers the check
        with pytest.raises(ValueError, match="environment evaluation"):
            cfg._validate_distributed()

    def test_multi_optimizer_rejected_when_sharded(self):
        cfg = make_cfg(parallelism=sharded(), optimizer=MultiAdamConfig())
        with pytest.raises(ValueError, match="Multi-optimizer"):
            cfg._validate_distributed()
        cfg.optimizer = AdamConfig()
        cfg._validate_distributed()


class TestConfigCompat:
    def test_checkpoint_format_round_trip(self):
        for checkpoint_format in CheckpointFormat:
            assert draccus.decode(CheckpointFormat, draccus.encode(checkpoint_format)) is checkpoint_format


def test_reward_model_rejected_when_sharded():
    """Sharded reward runs previously failed late (missing wrap
    units, DTensor serialization at the first checkpoint) instead of at validation."""
    cfg = make_cfg(parallelism=sharded())
    cfg.reward_model = object()  # any configured reward model triggers the check
    with pytest.raises(ValueError, match="Reward-model"):
        cfg._validate_distributed()


class TestPolicyUseAmpWarnings:
    def test_warns_when_use_amp_ignored_in_training(self, caplog, tmp_path):
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="lerobot/dummy"),
            policy=ACTConfig(use_amp=True, device="cpu", push_to_hub=False),
            output_dir=tmp_path / "run",
        )
        with caplog.at_level(logging.WARNING, logger="lerobot.configs.train"):
            caplog.clear()
            cfg.validate()
        assert len(caplog.records) == 1
        assert "--accelerator.mixed_precision=bf16" in caplog.text
        assert "_uses_amp_in_training" not in cfg.to_dict()["policy"]

    @pytest.mark.parametrize("use_amp,mixed_precision", [(False, "no"), (True, "bf16")])
    def test_silent_for_normal_policy_without_conflict(self, caplog, tmp_path, use_amp, mixed_precision):
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="lerobot/dummy"),
            policy=ACTConfig(use_amp=use_amp, device="cpu", push_to_hub=False),
            output_dir=tmp_path / "run",
        )
        cfg.accelerator.mixed_precision = mixed_precision
        with caplog.at_level(logging.WARNING, logger="lerobot.configs.train"):
            caplog.clear()
            cfg.validate()
        assert not caplog.records

    def test_self_managed_amp_policy_warns_only_on_conflict(self, caplog, tmp_path):
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="lerobot/dummy"),
            policy=Evo1Config(use_amp=True, device="cpu", push_to_hub=False),
            output_dir=tmp_path / "run",
        )
        with caplog.at_level(logging.WARNING, logger="lerobot.configs.train"):
            caplog.clear()
            cfg.validate()
        assert not caplog.records

        cfg.accelerator.mixed_precision = "bf16"
        with caplog.at_level(logging.WARNING, logger="lerobot.configs.train"):
            caplog.clear()
            cfg.validate()
        assert len(caplog.records) == 1
        assert "internal autocast" in caplog.text

    def test_suppressed_on_non_zero_rank(self, caplog, monkeypatch, tmp_path):
        monkeypatch.setenv("RANK", "1")
        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="lerobot/dummy"),
            policy=ACTConfig(use_amp=True, device="cpu", push_to_hub=False),
            output_dir=tmp_path / "run",
        )
        with caplog.at_level(logging.WARNING, logger="lerobot.configs.train"):
            caplog.clear()
            cfg.validate()
        assert not caplog.records
