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

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from transformers import LlamaConfig, SmolVLMConfig, SmolVLMVisionConfig  # noqa: E402

from lerobot.policies.common.vla_utils import make_att_2d_masks  # noqa: E402
from lerobot.policies.smolvla import smolvlm_with_expert  # noqa: E402
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel  # noqa: E402

NUM_VLM_LAYERS = 4


@pytest.fixture
def make_tiny_model(monkeypatch):
    """Build a SmolVLMWithExpertModel on a tiny random SmolVLM, without touching the Hub."""
    text_config = LlamaConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=NUM_VLM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    vision_config = SmolVLMVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=32,
        patch_size=8,
    )
    config = SmolVLMConfig(text_config=text_config.to_dict(), vision_config=vision_config.to_dict())
    monkeypatch.setattr(
        smolvlm_with_expert, "AutoConfig", SimpleNamespace(from_pretrained=lambda *a, **k: config)
    )
    monkeypatch.setattr(
        smolvlm_with_expert, "AutoProcessor", SimpleNamespace(from_pretrained=lambda *a, **k: None)
    )

    def make(attention_mode, num_expert_layers):
        torch.manual_seed(0)
        return SmolVLMWithExpertModel(
            model_id="tiny",
            load_vlm_weights=False,
            train_expert_only=False,
            freeze_vision_encoder=True,
            attention_mode=attention_mode,
            num_expert_layers=num_expert_layers,
            num_vlm_layers=NUM_VLM_LAYERS,
            self_attn_every_n_layers=2,
            expert_width_multiplier=0.75,
        )

    return make


def _language_model_params(model):
    """VLM parameters on the path prefix embeddings -> layers -> expert (the embeddings and vision tower are fed
    from outside in this test, so they are left out)."""
    return {
        name: param
        for name, param in model.vlm.named_parameters()
        if "text_model.layers." in name or "text_model.norm." in name or "lm_head" in name
    }


def _params_reaching_loss(model):
    """Run one training-style forward/backward with every parameter trainable. Return the language-model
    parameters that are in the autograd graph of the loss (what DDP checks) and those that get a nonzero
    gradient (what training can actually update)."""
    for param in model.parameters():
        param.requires_grad_(True)
        param.grad = None
    prefix_len, suffix_len = 5, 3
    prefix = torch.randn(1, prefix_len, model.config.text_config.hidden_size)
    suffix = torch.randn(1, suffix_len, model.expert_hidden_size)
    pad_masks = torch.ones(1, prefix_len + suffix_len, dtype=torch.bool)
    att_masks = torch.tensor([[0] * prefix_len + [1] * suffix_len])
    (_, suffix_out), _ = model.forward(
        attention_mask=make_att_2d_masks(pad_masks, att_masks),
        position_ids=torch.cumsum(pad_masks, dim=1) - 1,
        inputs_embeds=[prefix, suffix],
        use_cache=False,
    )
    suffix_out.sum().backward()
    params = _language_model_params(model)
    in_graph = {name for name, param in params.items() if param.grad is not None}
    nonzero = {name for name in in_graph if params[name].grad.abs().sum() > 0}
    return in_graph, nonzero


@pytest.mark.parametrize(
    ("attention_mode", "num_expert_layers"),
    [("cross_attn", -1), ("self_attn", -1), ("self_attn", NUM_VLM_LAYERS // 2), ("self_attn", 1)],
)
def test_partial_freeze_keeps_exactly_the_vlm_params_that_reach_the_loss(
    make_tiny_model, attention_mode, num_expert_layers
):
    model = make_tiny_model(attention_mode, num_expert_layers)
    trainable = {name for name, param in _language_model_params(model).items() if param.requires_grad}

    in_graph, nonzero = _params_reaching_loss(model)

    # Nothing trainable is left out of the loss graph (DDP's unused-parameter error) ...
    assert trainable - in_graph == set()
    # ... and nothing the loss depends on is frozen, in particular the keys/values of the last paired layer.
    assert nonzero - trainable == set()
    expert_layers = model.get_model_layers([model.get_vlm_model().text_model, model.lm_expert])[1]
    last_paired = max(i for i, layer in enumerate(expert_layers) if layer is not None)
    assert f"model.text_model.layers.{last_paired}.self_attn.k_proj.weight" in trainable
    assert f"model.text_model.layers.{last_paired}.self_attn.v_proj.weight" in trainable
