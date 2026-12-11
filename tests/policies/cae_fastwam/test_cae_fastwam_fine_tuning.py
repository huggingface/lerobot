#!/usr/bin/env python

# Copyright 2026 Advanced Micro Devices, Inc. and The HuggingFace Inc. team. All rights reserved.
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

"""CPU tests of the documented fine-tuning recipes: loading a checkpoint's config with CLI overrides
(`--policy.path=...`), a VAE of another action width, and the saved processors of a fine-tune."""

import logging
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers", reason="cae_fastwam requires the `fastwam` extra (transformers)")
pytest.importorskip("diffusers", reason="cae_fastwam requires the `fastwam` extra (diffusers)")

from safetensors.torch import load_file, save_file

from lerobot.configs import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.cae_fastwam.action_vae import CAEActionVAE, save_cae_action_vae
from lerobot.policies.cae_fastwam.configuration_cae_fastwam import (
    CAE_FASTWAM_BASE_MODEL_ID,
    CAEFastWAMConfig,
)
from lerobot.policies.cae_fastwam.modeling_cae_fastwam import CAEFastWAMPolicy
from lerobot.policies.cae_fastwam.processor_cae_fastwam import make_cae_fastwam_pre_post_processors
from lerobot.policies.fastwam.processor_fastwam import FastWAMActionToggleProcessorStep
from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.policies.cae_fastwam.test_cae_fastwam_policy import (  # noqa: F401
    offline_components,
    tiny_config,
)

# A VAE of another embodiment than the checkpoint's (3-D actions, 2-D state): 4-D actions, 3-D state.
ROBOT_STATS = {
    "my_robot": {
        OBS_STATE: {"min": [0.0, -1.0, 0.0], "max": [2.0, 1.0, 4.0]},
        ACTION: {"min": [-1.0, -1.0, 0.0, 0.0], "max": [1.0, 3.0, 2.0, 1.0]},
    }
}


def released_like_checkpoint(path: Path) -> Path:
    """A checkpoint saved like the released one: several suites, no `task_suite`, no `base_model_id`, and
    processors without statistics (they come from `task_suite_stats`)."""
    cfg = tiny_config(task_suite=None, base_model_id=None, dtype=torch.float32)
    CAEFastWAMPolicy(cfg).save_pretrained(path)
    pre, post = make_cae_fastwam_pre_post_processors(cfg)
    pre.save_pretrained(path)
    post.save_pretrained(path)
    return path


def other_width_vae(path: Path, latent_dim: int = 5) -> Path:
    torch.manual_seed(0)
    vae = CAEActionVAE(
        action_dim=4,
        action_horizon=8,
        num_tokens=2,
        latent_dim=latent_dim,
        encoder_hidden_dim=8,
        decoder_hidden_dim=8,
        num_suites=1,
        variational=True,
    )
    config = {
        "action_dim": 4,
        "action_horizon": 8,
        "num_tokens": 2,
        "latent_dim": latent_dim,
        "encoder_hidden_dim": 8,
        "decoder_hidden_dim": 8,
        "variational": True,
        "task_suites": ["my_robot"],
        "normalization_mode": "MIN_MAX",
    }
    return save_cae_action_vae(path, vae, config, ROBOT_STATS)


def robot_batch(state_dim: int = 3) -> dict[str, torch.Tensor]:
    return {
        "observation.images.image": torch.rand(1, 3, 16, 16),
        "observation.images.image2": torch.rand(1, 3, 16, 16),
        OBS_STATE: torch.rand(1, state_dim),
        "context": torch.randn(1, 4, 8),
        "context_mask": torch.ones(1, 4, dtype=torch.bool),
    }


def toggle_step(pipeline) -> FastWAMActionToggleProcessorStep:
    return next(step for step in pipeline.steps if isinstance(step, FastWAMActionToggleProcessorStep))


def test_checkpoint_config_takes_a_vae_of_another_action_width(offline_components, tmp_path):  # noqa: F811
    """`--policy.path=<checkpoint> --policy.action_vae_path=<VAE of another width>`: the checkpoint's
    action and state features follow the VAE, and the policy loads and predicts at the new width."""
    ckpt = released_like_checkpoint(tmp_path / "ckpt")
    vae = other_width_vae(tmp_path / "vae")
    cfg = PreTrainedConfig.from_pretrained(ckpt, cli_overrides=[f"--action_vae_path={vae}"])
    assert (cfg.action_dim, cfg.proprio_dim) == (4, 3)
    assert cfg.output_features[ACTION].shape == (4,)
    assert cfg.input_features[OBS_STATE].shape == (3,)
    assert cfg.task_suites == ["my_robot"] and cfg.task_suite_stats == ROBOT_STATS
    policy = CAEFastWAMPolicy.from_pretrained(ckpt, config=cfg)
    base = CAEFastWAMPolicy.from_pretrained(ckpt)
    # The mixture-of-transformers comes from the checkpoint; the VAE and the proprio encoder fit the robot.
    for key, value in base.state_dict().items():
        if ".mot." in key:
            torch.testing.assert_close(policy.state_dict()[key], value, rtol=0, atol=0)
    assert policy.predict_action_chunk(robot_batch()).shape == (1, 8, 4)
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(ckpt))
    normalizer = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
    assert normalizer.stats[ACTION]["max"] == ROBOT_STATS["my_robot"][ACTION]["max"]


def test_policy_type_takes_the_state_width_of_the_vae(tmp_path):
    """`--policy.type=cae_fastwam --policy.action_vae_path=<VAE of another width>`: the state width
    comes from the VAE's statistics, and the rest still initializes from the released checkpoint."""
    vae = other_width_vae(tmp_path / "vae", latent_dim=16)
    cfg = CAEFastWAMConfig(action_vae_path=str(vae), n_action_steps=4)
    assert (cfg.action_dim, cfg.proprio_dim) == (4, 3)
    assert cfg.input_features[OBS_STATE].shape == (3,) and cfg.output_features[ACTION].shape == (4,)
    assert cfg.pretrained_path == Path(CAE_FASTWAM_BASE_MODEL_ID)


def test_checkpoint_config_honours_toggle_action_dimensions_override(tmp_path):
    """`--policy.toggle_action_dimensions='[]'` with `--policy.path`: the saved postprocessor's LIBERO
    gripper toggle (`[-1]`) follows the override, in the pipeline and once it is saved again."""
    cfg0 = tiny_config(task_suite=None, base_model_id=None)
    pre, post = make_cae_fastwam_pre_post_processors(cfg0)
    (tmp_path / "ckpt").mkdir()
    cfg0._save_pretrained(tmp_path / "ckpt")
    pre.save_pretrained(tmp_path / "ckpt")
    post.save_pretrained(tmp_path / "ckpt")
    assert toggle_step(post).toggle_dimensions == [-1]

    cfg = PreTrainedConfig.from_pretrained(
        tmp_path / "ckpt", cli_overrides=["--toggle_action_dimensions=[]", "--task_suite=suite_a"]
    )
    assert cfg.toggle_action_dimensions == []
    pre2, post2 = make_pre_post_processors(cfg, pretrained_path=str(tmp_path / "ckpt"))
    assert toggle_step(post2).toggle_dimensions == []
    # suite_a's gripper range is [0, 1]: normalized 0 is 0.5, not a toggled +-1.
    out = post2(torch.tensor([[0.0, 0.0, 0.0]]))
    torch.testing.assert_close(out, torch.tensor([[0.0, 0.0, 0.5]]), rtol=0, atol=0)
    pre2.save_pretrained(tmp_path / "trained")
    post2.save_pretrained(tmp_path / "trained")
    cfg._save_pretrained(tmp_path / "trained")
    reloaded = PreTrainedConfig.from_pretrained(tmp_path / "trained")
    _, post3 = make_pre_post_processors(reloaded, pretrained_path=str(tmp_path / "trained"))
    assert toggle_step(post3).toggle_dimensions == []
    # Without the override the checkpoint's toggle stays.
    default = PreTrainedConfig.from_pretrained(tmp_path / "ckpt", cli_overrides=["--task_suite=suite_a"])
    _, post4 = make_pre_post_processors(default, pretrained_path=str(tmp_path / "ckpt"))
    assert toggle_step(post4).toggle_dimensions == [-1]


def test_policy_type_with_another_proprio_dim_initializes_from_the_checkpoint(offline_components, tmp_path):  # noqa: F811
    """`--policy.type=cae_fastwam --policy.proprio_dim=6` still initializes from the released checkpoint;
    FastWAM's loader re-initializes only the proprio encoder, whose shape changes."""
    cfg = CAEFastWAMConfig(proprio_dim=6)
    assert cfg.pretrained_path == Path(CAE_FASTWAM_BASE_MODEL_ID)
    assert cfg.input_features[OBS_STATE].shape == (6,)
    # The load itself (tiny checkpoint, 2-D state -> 3-D state).
    ckpt = released_like_checkpoint(tmp_path / "ckpt")
    base = CAEFastWAMPolicy.from_pretrained(ckpt)
    state3 = tiny_config(
        task_suite=None,
        base_model_id=None,
        dtype=torch.float32,
        proprio_dim=3,
        input_features={
            "observation.images.image": {"type": "VISUAL", "shape": [3, 16, 16]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 16, 16]},
            OBS_STATE: {"type": "STATE", "shape": [3]},
        },
    )
    policy = CAEFastWAMPolicy.from_pretrained(ckpt, config=state3)
    changed = [
        key for key, value in base.state_dict().items() if policy.state_dict()[key].shape != value.shape
    ]
    assert changed and all("proprio" in key for key in changed)
    for key, value in base.state_dict().items():
        if key not in changed:
            torch.testing.assert_close(policy.state_dict()[key], value, rtol=0, atol=0)


def edit_saved_stats(path: Path, key: str, value: float) -> None:
    for state_file in path.glob("*normalizer_processor.safetensors"):
        state = load_file(str(state_file))
        state[key] = torch.full_like(state[key], value)
        save_file(state, str(state_file))


def fine_tune_checkpoint(path: Path) -> CAEFastWAMConfig:
    """A fine-tune saved by `lerobot-train`: a single-suite config and processors that hold its statistics."""
    cfg = tiny_config(
        task_suites=["my_robot"],
        task_suite=None,
        task_suite_stats={"my_robot": tiny_stats()},
    )
    path.mkdir(parents=True, exist_ok=True)
    cfg._save_pretrained(path)
    pre, post = make_cae_fastwam_pre_post_processors(cfg)
    pre.save_pretrained(path)
    post.save_pretrained(path)
    return cfg


def tiny_stats() -> dict[str, dict[str, list[float]]]:
    return {
        OBS_STATE: {"min": [0.0, 0.0], "max": [2.0, 2.0]},
        ACTION: {"min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 1.0]},
    }


def test_saved_processor_statistics_of_a_fine_tune_are_the_source_of_truth(tmp_path):
    """A fine-tune's saved (un)normalizer statistics are used on reload, not `config.task_suite_stats`."""
    fine_tune_checkpoint(tmp_path)
    edit_saved_stats(tmp_path, f"{ACTION}.max", 999.0)
    cfg = PreTrainedConfig.from_pretrained(tmp_path)
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(tmp_path))
    for pipeline, step_type in ((pre, NormalizerProcessorStep), (post, UnnormalizerProcessorStep)):
        step = next(step for step in pipeline.steps if isinstance(step, step_type))
        assert step.state_dict()[f"{ACTION}.max"].tolist() == [999.0, 999.0, 999.0]
    # action 1.0 in [-1, 999]: 2 * (1 + 1) / 1000 - 1 = -0.996.
    batch = pre(
        {
            "observation.images.image": torch.rand(3, 16, 16),
            "observation.images.image2": torch.rand(3, 16, 16),
            OBS_STATE: torch.tensor([1.0, 1.0]),
            ACTION: torch.tensor([1.0, 1.0, 1.0]),
        }
    )
    torch.testing.assert_close(batch[ACTION][0, 0], torch.tensor(-0.996), rtol=0, atol=1e-6)


def test_training_from_a_fine_tune_keeps_its_statistics_and_warns_only_when_they_differ(tmp_path, caplog):
    """`lerobot-train` sends the dataset statistics as overrides. The statistics the action VAE was trained
    with still win (the fine-tune's saved ones, else `task_suite_stats`), and the warning appears only when
    the dataset's differ from them."""
    cfg = fine_tune_checkpoint(tmp_path / "fine_tune")

    def load(path: Path, config: CAEFastWAMConfig, dataset_stats: dict) -> NormalizerProcessorStep:
        pre, _ = make_pre_post_processors(
            config,
            pretrained_path=str(path),
            dataset_stats=dataset_stats,
            preprocessor_overrides={"normalizer_processor": {"stats": dataset_stats}},
            postprocessor_overrides={"unnormalizer_processor": {"stats": dataset_stats}},
        )
        return next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))

    same = {key: {k: torch.tensor(v) for k, v in value.items()} for key, value in tiny_stats().items()}
    with caplog.at_level(logging.WARNING):
        step = load(tmp_path / "fine_tune", cfg, same)
    assert step.state_dict()[f"{ACTION}.max"].tolist() == [1.0, 1.0, 1.0]
    assert "statistics" not in caplog.text
    other = {**same, ACTION: {"min": torch.zeros(3), "max": torch.full((3,), 5.0)}}
    with caplog.at_level(logging.WARNING):
        step = load(tmp_path / "fine_tune", cfg, other)
    assert step.state_dict()[f"{ACTION}.max"].tolist() == [1.0, 1.0, 1.0]
    assert "statistics" in caplog.text
    # A first fine-tune with an own VAE (released-like checkpoint, processors without statistics): the
    # VAE's statistics are the dataset's, so there is nothing to warn about.
    caplog.clear()
    released_like = tmp_path / "released"
    cfg0 = tiny_config(task_suite=None, base_model_id=None)
    released_like.mkdir()
    cfg0._save_pretrained(released_like)
    for pipeline in make_cae_fastwam_pre_post_processors(cfg0):
        pipeline.save_pretrained(released_like)
    with caplog.at_level(logging.WARNING):
        step = load(released_like, cfg, same)
    assert step.state_dict()[f"{ACTION}.max"].tolist() == [1.0, 1.0, 1.0]
    assert "statistics" not in caplog.text
