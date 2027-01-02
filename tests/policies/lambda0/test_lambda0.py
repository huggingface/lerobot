# Copyright 2027 The HuggingFace Inc. team. All rights reserved.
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


"""Contract tests with an actual reduced Qwen3.5 and Lambda0 action expert."""

import copy
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

from transformers import Qwen3_5Config

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies import get_policy_class
from lerobot.policies.lambda0.configuration_lambda0 import Lambda0Config
from lerobot.policies.lambda0.configuration_lambda0_model import LAMBDA0_VARIANTS, Lambda0ModelConfig
from lerobot.policies.lambda0.modeling_lambda0 import Lambda0Policy
from lerobot.policies.lambda0.processor_lambda0 import (
    Lambda0OutputStep,
    make_lambda0_pre_post_processors,
    validate_normalization,
)


@pytest.fixture
def config(monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setitem(
        LAMBDA0_VARIANTS,
        "tiny",
        {
            "model_id": "fixture",
            "vlm_hidden_size": 32,
            "num_hidden_layers": 2,
            "expert_hidden_size": 16,
            "expert_num_heads": 2,
        },
    )
    qwen = Qwen3_5Config(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "layer_types": ["full_attention"] * 2,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [1, 1, 2],
            },
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 1,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
        },
        image_token_id=62,
        video_token_id=63,
    )
    native = Lambda0ModelConfig(qwen_config=qwen, num_domains=8, soft_prompt_length=2)
    stats = {
        "schema_version": 1,
        "method": "q01_q99",
        "release_contract": "lambda0_velocity_v1",
        "dataset_name": "fixture",
        "action_space": "robot_g1_simple_sim",
        "coordinate_contract": "psi_simple_absolute_v1",
        "normalization_contract": "quantile_q01_q99_v1",
    }
    for key, size in (("action", 36), ("proprio", 32)):
        stats[key] = {"q01": [-2.0] * size, "location": [0.0] * size, "scale": [2.0] * size}
    return Lambda0Config(
        model_config=native.to_dict(),
        normalization=stats,
        processor_name_or_path="fixture",
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (32,)),
            "observation.images.ego": PolicyFeature(FeatureType.VISUAL, (3, 8, 8)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (36,))},
        camera_keys=("observation.images.ego",),
        device="cpu",
        dtype=torch.float32,
        rtc_max_delay=0,
        action_expert_noise_samples=1,
        num_inference_steps=2,
        push_to_hub=False,
    )


class TokenFixture:
    """Isolate batch assembly from tokenizer files; real assets have a separate integration check."""

    def __call__(self, **kwargs):
        size = len(kwargs["images"])
        return {
            "input_ids": torch.tensor([[1, 2, 3, 4]]).expand(size, -1),
            "attention_mask": torch.ones(size, 4, dtype=torch.long),
            "mm_token_type_ids": torch.zeros(size, 4, dtype=torch.int32),
            "pixel_values": None,
            "image_grid_thw": None,
        }


def processed(config, *, training=True):
    pre, post = make_lambda0_pre_post_processors(config)
    pre.steps[2]._processor = TokenFixture()
    batch = {
        "observation.state": torch.full((1, 32), 6.0),
        "observation.images.ego": torch.zeros(1, 3, 8, 8),
        "task": ["pick up the box"],
        "pad.time.action": torch.tensor([[False] * 45 + [True] * 5]),
    }
    if training:
        batch["action"] = torch.randn(1, 50, 36)
    original = copy.deepcopy(batch)
    result = pre(batch)
    for key in ("observation.state", "action"):
        if key in original:
            torch.testing.assert_close(batch[key], original[key], rtol=0, atol=0)
    return result, post


def test_config_registration_and_roundtrip(config, tmp_path):
    assert get_policy_class("lambda0") is Lambda0Policy
    config.save_pretrained(tmp_path)
    restored = PreTrainedConfig.from_pretrained(tmp_path)
    assert restored.model_config == json.loads(json.dumps(config.model_config))
    assert restored.camera_keys == config.camera_keys
    assert restored.action_delta_indices == list(range(50))


@pytest.mark.parametrize(
    "override",
    [
        {"chunk_size": 40},
        {"n_obs_steps": 2},
        {"n_action_steps": 51},
        {"embodiment_id": -1},
        {"action_space_id": 999},
    ],
)
def test_invalid_contract_rejected(override):
    with pytest.raises(ValueError):
        Lambda0Config(device="cpu", **override)


def test_normalization_no_clipping_and_padding(config):
    batch, post = processed(config)
    # (6 - (-2)) / 4 * 2 - 1 = 3, beyond the usual [-1,1] range.
    torch.testing.assert_close(batch["proprio"][:, :32], torch.full((1, 32), 3.0))
    assert torch.count_nonzero(batch["proprio"][:, 32:]) == 0
    assert batch["action"].shape == (1, 50, 184)
    assert batch["action_valid_mask"][:, :, :36].all()
    assert not batch["action_valid_mask"][:, :, 36:].any()
    value = torch.full((1, 50, 36), 3.0)
    torch.testing.assert_close(post(value), torch.full_like(value, 6.0))


def test_terminal_padding_is_explicit(config):
    config.supervise_terminal_padding = False
    batch, _ = processed(config)
    assert not batch["action_valid_mask"][:, 45:].any()
    assert torch.count_nonzero(batch["action"][:, 45:]) == 0
    assert batch["action_valid_mask"][:, :45, :36].all()


def test_bad_normalization_rejected(config):
    stats = copy.deepcopy(config.normalization)
    stats["action"]["scale"][0] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_normalization(stats, 3)
    with pytest.raises(ValueError, match="action space"):
        validate_normalization(config.normalization, 5)
    stats = copy.deepcopy(config.normalization)
    stats["coordinate_contract"] = "wrong_coordinates"
    with pytest.raises(ValueError, match="coordinate contract"):
        validate_normalization(stats, 3)


def test_train_step_loss_gradient_and_weight_roundtrip(config, tmp_path):
    policy = Lambda0Policy(config)
    batch, _ = processed(config)
    torch.manual_seed(123)
    expected = policy.model(
        **policy._inputs(batch),
        action=batch["action"],
        action_valid_mask=batch["action_valid_mask"],
        rtc_max_delay=0,
        action_expert_noise_samples=1,
    )["loss"]
    expected.backward()
    reference_grad = policy.model.action_expert.context_projection.weight.grad.clone()
    policy.zero_grad(set_to_none=True)
    torch.manual_seed(123)
    loss, metrics = policy(batch)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    assert all(isinstance(value, float) for value in metrics.values())
    loss.backward()
    torch.testing.assert_close(policy.model.action_expert.context_projection.weight.grad, reference_grad)
    before = policy.model.action_expert.context_projection.weight.detach().clone()
    optimizer = config.get_optimizer_preset().build(policy.get_optim_params())
    optimizer.step()
    assert not torch.equal(before, policy.model.action_expert.context_projection.weight)
    policy.save_pretrained(tmp_path)
    loaded = Lambda0Policy.from_pretrained(tmp_path, strict=True)
    noise = torch.randn(1, 50, 184)
    torch.testing.assert_close(
        policy.predict_action_chunk(batch, noise=noise),
        loaded.predict_action_chunk(batch, noise=noise),
        rtol=0,
        atol=0,
    )


def test_action_queue_reset_and_explicit_noise(config):
    config.n_action_steps = 2
    policy = Lambda0Policy(config)
    batch, _ = processed(config, training=False)
    noise = torch.randn(1, 50, 184)
    chunk = policy.predict_action_chunk(batch, noise=noise)
    assert chunk.shape == (1, 50, 36)
    torch.testing.assert_close(policy.select_action(batch, noise=noise), chunk[:, 0])
    torch.testing.assert_close(policy.select_action(batch, noise=torch.zeros_like(noise)), chunk[:, 1])
    policy.reset()
    torch.testing.assert_close(policy.select_action(batch, noise=noise), chunk[:, 0])
    with pytest.raises(ValueError, match="noise"):
        policy.predict_action_chunk(batch, noise=torch.randn(1, 50, 36))


def test_rotary_buffers_remain_float32(config):
    config.dtype = torch.bfloat16
    policy = Lambda0Policy(config)
    rotary = [(name, buffer) for name, buffer in policy.named_buffers() if "inv_freq" in name]
    assert rotary
    assert all(buffer.dtype == torch.float32 for _, buffer in rotary)
    assert next(policy.parameters()).dtype == torch.bfloat16


def test_output_processor_roundtrip(config, tmp_path):
    _, post = make_lambda0_pre_post_processors(config)
    post.save_pretrained(tmp_path)
    # Load the pipeline itself to exercise registered-step deserialization.
    restored = type(post).from_pretrained(
        tmp_path,
        config_filename="policy_postprocessor.json",
        to_transition=post.to_transition,
        to_output=post.to_output,
    )
    value = torch.randn(2, 36)
    torch.testing.assert_close(post(value), restored(value), rtol=0, atol=0)
    assert isinstance(restored.steps[0], Lambda0OutputStep)


@pytest.mark.dataset
def test_native_training_update(config):
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    from accelerate import Accelerator

    from lerobot.scripts.lerobot_train import update_policy
    from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

    accelerator = Accelerator(cpu=True)
    policy = Lambda0Policy(config)
    optimizer = config.get_optimizer_preset().build(policy.get_optim_params())
    policy, optimizer = accelerator.prepare(policy, optimizer)
    metrics = MetricsTracker(
        1, 1, 1, {name: AverageMeter(name, ":.4f") for name in ("loss", "grad_norm", "lr", "update_s")}
    )
    initial = policy.model.action_expert.context_projection.weight.detach().clone()
    for _ in range(3):
        batch, _ = processed(config)
        metrics, _ = update_policy(metrics, policy, batch, optimizer, 1.0, accelerator)
    assert metrics.loss.count == 3
    assert torch.isfinite(torch.tensor(metrics.loss.avg))
    assert not torch.equal(initial, policy.model.action_expert.context_projection.weight)


def test_backward_compatibility_artifact(config):
    from safetensors.torch import load_file

    expected = load_file(str(Path(__file__).parents[2] / "artifacts/policies/lambda0/contract.safetensors"))
    torch.manual_seed(2027)
    policy = Lambda0Policy(config)
    batch, _ = processed(config)
    torch.manual_seed(17)
    loss, _ = policy(batch)
    loss.backward()
    noise = torch.randn(1, 50, 184, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(loss, expected["loss"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        policy.predict_action_chunk(batch, noise=noise), expected["actions"], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        policy.model.action_expert.context_projection.weight.grad,
        expected["projection_gradient"],
        atol=1e-5,
        rtol=1e-4,
    )
