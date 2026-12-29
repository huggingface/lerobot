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
import torch.nn as nn

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    VLAFlowMatching,
)
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel


class _ToySelfAttn(nn.Module):
    def __init__(
        self, hidden_size: int, q_heads: int, kv_heads: int, head_dim: int, kv_in_dim: int | None = None
    ):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(kv_in_dim or hidden_size, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(kv_in_dim or hidden_size, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(q_heads * head_dim, hidden_size, bias=False)


class _ToyLayer(nn.Module):
    def __init__(
        self, hidden_size: int, q_heads: int, kv_heads: int, head_dim: int, kv_in_dim: int | None = None
    ):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _ToySelfAttn(hidden_size, q_heads, kv_heads, head_dim, kv_in_dim=kv_in_dim)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )


class _ToyTextModel(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        cross_kv_dim: int | None = None,
        layer_stride: int = 1,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, hidden_size)
        self.layers = nn.ModuleList(
            [
                _ToyLayer(
                    hidden_size,
                    q_heads,
                    kv_heads,
                    head_dim,
                    kv_in_dim=(
                        cross_kv_dim if (cross_kv_dim is not None and (i * layer_stride) % 2 == 1) else None
                    ),
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def get_input_embeddings(self):
        return self.embed_tokens


class _ToySmolVLMWithExpert(SmolVLMWithExpertModel):
    """Tiny offline CPU stand-in sharing the exact `SmolVLMWithExpertModel.forward()` implementation."""

    def __init__(
        self,
        *,
        attention_mode: str = "cross_attn",
        num_vlm_layers: int = 4,
        num_expert_layers: int = 4,
        train_expert_only: bool = True,
    ):
        nn.Module.__init__(self)
        hidden = 16
        expert_hidden = 12
        q_heads, kv_heads, head_dim = 4, 2, 4
        vlm_text = _ToyTextModel(hidden, num_vlm_layers, q_heads, kv_heads, head_dim)
        vlm_model = nn.Module()
        vlm_model.text_model = vlm_text
        vlm_model.vision_model = nn.Linear(8, hidden, bias=False)
        vlm_model.connector = nn.Identity()

        self.vlm = nn.Module()
        self.vlm.model = vlm_model
        self.vlm.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden, head_dim=head_dim))
        self.lm_expert = _ToyTextModel(
            expert_hidden,
            num_expert_layers,
            q_heads,
            kv_heads,
            head_dim,
            cross_kv_dim=(kv_heads * head_dim if "cross" in attention_mode else None),
            layer_stride=max(1, num_vlm_layers // num_expert_layers),
        )
        self.lm_expert.embed_tokens = None
        self.config = self.vlm.config
        self.num_vlm_layers = num_vlm_layers
        self.num_expert_layers = num_expert_layers
        self.self_attn_every_n_layers = 2
        self.num_attention_heads = q_heads
        self.num_key_value_heads = kv_heads
        self.expert_hidden_size = expert_hidden
        self.attention_mode = attention_mode
        self.freeze_vision_encoder = True
        self.train_expert_only = train_expert_only
        if train_expert_only:
            self.vlm.eval()
            for p in self.vlm.parameters():
                p.requires_grad = False

    def embed_image(self, image: torch.Tensor):
        # image: (B, T_img, 8) -> (B, T_img, hidden)
        return self.vlm.model.vision_model(image)


def _make_toy_flow_matching(
    *,
    attention_mode: str = "cross_attn",
    num_vlm_layers: int = 4,
    num_expert_layers: int = 4,
    prefix_length: int = -1,
    train_expert_only: bool = True,
) -> VLAFlowMatching:
    torch.manual_seed(0)
    m = VLAFlowMatching.__new__(VLAFlowMatching)
    nn.Module.__init__(m)
    vwe = _ToySmolVLMWithExpert(
        attention_mode=attention_mode,
        num_vlm_layers=num_vlm_layers,
        num_expert_layers=num_expert_layers,
        train_expert_only=train_expert_only,
    )
    m.vlm_with_expert = vwe
    m.config = SimpleNamespace(
        chunk_size=5,
        max_state_dim=6,
        max_action_dim=4,
        min_period=4e-3,
        max_period=4.0,
    )
    m.prefix_length = prefix_length
    m.add_image_special_tokens = False
    m.state_proj = nn.Linear(6, 16)
    m.action_in_proj = nn.Linear(4, 12)
    m.action_out_proj = nn.Linear(12, 4)
    m.action_time_mlp_in = nn.Linear(24, 12)
    m.action_time_mlp_out = nn.Linear(12, 12)
    return m


@pytest.mark.parametrize("resize", [(4, 4), None])
def test_prepare_images_normalizes_uint8_inputs_before_resizing(resize):
    policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features={"observation.images.camera": object()},
            resize_imgs_with_padding=resize,
            empty_cameras=0,
        )
    )
    image = torch.tensor([[[[0, 255], [128, 64]]]], dtype=torch.uint8).repeat(1, 3, 1, 1)

    images, image_masks = SmolVLAPolicy.prepare_images(policy, {"observation.images.camera": image})

    assert images[0].dtype == torch.float32
    assert images[0].min() >= -1.0
    assert images[0].max() <= 1.0
    assert image_masks[0].tolist() == [True]
    if resize is None:
        torch.testing.assert_close(images[0], image.float() / 255.0 * 2.0 - 1.0)


@pytest.mark.parametrize(
    ("attention_mode", "num_vlm_layers", "num_expert_layers", "prefix_length"),
    [
        ("cross_attn", 4, 4, -1),
        ("self_attn", 4, 4, -1),
        ("cross_attn", 4, 2, -1),
        ("self_attn", 4, 2, -1),
        ("cross_attn", 4, 4, 18),
    ],
)
def test_frozen_vl_prefix_prefill_matches_full_forward_and_gradients(
    attention_mode, num_vlm_layers, num_expert_layers, prefix_length
):
    m = _make_toy_flow_matching(
        attention_mode=attention_mode,
        num_vlm_layers=num_vlm_layers,
        num_expert_layers=num_expert_layers,
        prefix_length=prefix_length,
        train_expert_only=True,
    )
    bsz = 2
    images = [torch.randn(bsz, 4, 8), torch.randn(bsz, 4, 8)]
    img_masks = [torch.ones(bsz, dtype=torch.bool), torch.tensor([True, False])]
    lang_tokens = torch.randint(0, 32, (bsz, 5))
    lang_masks = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
    state = torch.randn(bsz, 6)
    actions = torch.randn(bsz, 5, 4)
    noise = torch.randn_like(actions)
    timestep = torch.tensor([0.3, 0.7])

    # Reference: original joint forward (disable frozen VL prefill)
    orig_check = m._can_prefill_frozen_vl_prefix
    m._can_prefill_frozen_vl_prefix = lambda: False
    losses_ref = m.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, timestep)
    losses_ref.mean().backward()
    grads_ref = {name: p.grad.clone() for name, p in m.named_parameters() if p.requires_grad}
    m.zero_grad(set_to_none=True)

    # Fast path: frozen VL prefix prefill under torch.no_grad()
    m._can_prefill_frozen_vl_prefix = orig_check
    assert m._can_prefill_frozen_vl_prefix()
    losses_fast = m.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, timestep)
    losses_fast.mean().backward()
    grads_fast = {name: p.grad.clone() for name, p in m.named_parameters() if p.requires_grad}

    torch.testing.assert_close(losses_fast, losses_ref, atol=1e-5, rtol=1e-5)
    assert set(grads_fast.keys()) == set(grads_ref.keys())
    for name in grads_ref:
        torch.testing.assert_close(grads_fast[name], grads_ref[name], atol=1e-5, rtol=1e-5)


def test_frozen_vl_prefix_prefill_falls_back_when_any_vlm_param_trainable():
    m = _make_toy_flow_matching(train_expert_only=True)
    assert m._can_prefill_frozen_vl_prefix()

    # Simulate PEFT / LoRA or manual unfreezing of a VLM parameter
    next(m.vlm_with_expert.vlm.parameters()).requires_grad = True
    assert not m._can_prefill_frozen_vl_prefix()

    images = [torch.randn(2, 4, 8)]
    img_masks = [torch.ones(2, dtype=torch.bool)]
    lang_tokens = torch.randint(0, 32, (2, 5))
    lang_masks = torch.ones(2, 5, dtype=torch.bool)
    state = torch.randn(2, 6)
    actions = torch.randn(2, 5, 4)
    losses = m.forward(images, img_masks, lang_tokens, lang_masks, state, actions)
    losses.mean().backward()
    assert next(m.vlm_with_expert.vlm.parameters()).grad is not None
