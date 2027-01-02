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
"""Offline regression tests for SmolVLA action expert parameter storage."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from transformers import SmolVLMConfig  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.smolvla import smolvlm_with_expert  # noqa: E402
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402


def _tiny_vlm_config() -> SmolVLMConfig:
    return SmolVLMConfig(
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 16,
            "patch_size": 4,
        },
        text_config={
            "model_type": "llama",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 32,
            "pad_token_id": 0,
            # Mirrors the released SmolVLM config, so the expert inherits bf16 by default.
            "dtype": "bfloat16",
        },
    )


@pytest.fixture
def tiny_smolvla_config(monkeypatch: pytest.MonkeyPatch) -> SmolVLAConfig:
    monkeypatch.setattr(
        smolvlm_with_expert.AutoConfig, "from_pretrained", lambda *a, **kw: _tiny_vlm_config()
    )
    monkeypatch.setattr(
        smolvlm_with_expert.AutoProcessor,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(
            tokenizer=SimpleNamespace(fake_image_token_id=1, global_image_token_id=2)
        ),
    )

    return SmolVLAConfig(
        device="cpu",
        vlm_model_name="tiny-smolvlm",
        num_vlm_layers=2,
        num_expert_layers=2,
        chunk_size=2,
        n_action_steps=2,
        max_state_dim=4,
        max_action_dim=4,
        resize_imgs_with_padding=(16, 16),
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (4,)),
            "observation.images.camera1": PolicyFeature(FeatureType.VISUAL, (3, 16, 16)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (4,))},
    )


def test_unset_dtype_preserves_expert_initialization(tiny_smolvla_config: SmolVLAConfig) -> None:
    policy = SmolVLAPolicy(tiny_smolvla_config)
    layers = policy.model.vlm_with_expert.lm_expert.layers
    assert layers[0].self_attn.q_proj.weight.dtype is torch.bfloat16
    # Cross-attention projections are constructed separately with the default dtype.
    assert layers[1].self_attn.k_proj.weight.dtype is torch.float32


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_expert_dtype_override(tiny_smolvla_config: SmolVLAConfig, dtype: str, tmp_path: Path) -> None:
    tiny_smolvla_config.save_pretrained(tmp_path)
    config = SmolVLAConfig.from_pretrained(tmp_path, cli_overrides=[f"--dtype={dtype}"])
    policy = SmolVLAPolicy(config)
    model = policy.model.vlm_with_expert
    assert {p.dtype for p in model.lm_expert.parameters()} == {getattr(torch, dtype)}
    assert model.get_vlm_model().text_model.layers[0].self_attn.q_proj.weight.dtype is torch.bfloat16

    loss = policy.model(
        images=[torch.randn(1, 3, 16, 16)],
        img_masks=[torch.ones(1, dtype=torch.bool)],
        lang_tokens=torch.ones(1, 2, dtype=torch.long),
        lang_masks=torch.ones(1, 2, dtype=torch.bool),
        state=torch.randn(1, 4),
        actions=torch.randn(1, 2, 4),
    ).mean()
    loss.backward()
    grad = model.lm_expert.layers[0].self_attn.q_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_fp32_dtype_keeps_optimizer_moments_in_fp32(tiny_smolvla_config: SmolVLAConfig) -> None:
    """The point of the fix: the update lands in fp32 storage, so it survives."""
    tiny_smolvla_config.dtype = torch.float32
    policy = SmolVLAPolicy(tiny_smolvla_config)

    weight = policy.model.vlm_with_expert.lm_expert.layers[0].self_attn.q_proj.weight
    assert weight.dtype is torch.float32

    optimizer = policy.config.get_optimizer_preset().build(policy.get_optim_params())
    with torch.no_grad():
        weight.fill_(1.0)
    weight.grad = torch.ones_like(weight)
    optimizer.step()

    assert optimizer.state[weight]["exp_avg"].dtype is torch.float32
    assert torch.all(weight < 1.0), "a 1e-4-scale update must move a fp32 weight"
