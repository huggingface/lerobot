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


@pytest.fixture
def make_tiny_model(monkeypatch):
    """Build a tiny random SmolVLMWithExpertModel on CPU without Hub access."""
    vision_cfg = SmolVLMVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=32,
        patch_size=8,
    ).to_dict()

    def _make(attention_mode: str, num_vlm_layers: int, num_expert_layers: int, width_mult: float = 0.75):
        text_cfg = LlamaConfig(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=num_vlm_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        ).to_dict()
        cfg = SmolVLMConfig(text_config=text_cfg, vision_config=vision_cfg)
        monkeypatch.setattr(
            smolvlm_with_expert, "AutoConfig", SimpleNamespace(from_pretrained=lambda *a, **k: cfg)
        )
        monkeypatch.setattr(
            smolvlm_with_expert, "AutoProcessor", SimpleNamespace(from_pretrained=lambda *a, **k: None)
        )
        torch.manual_seed(0)
        return SmolVLMWithExpertModel(
            model_id="tiny",
            load_vlm_weights=False,
            train_expert_only=True,
            freeze_vision_encoder=True,
            attention_mode=attention_mode,
            num_expert_layers=num_expert_layers,
            num_vlm_layers=num_vlm_layers,
            self_attn_every_n_layers=2,
            expert_width_multiplier=width_mult,
        )

    return _make


def _make_batch(model: SmolVLMWithExpertModel, b: int = 2, lp: int = 5, ls: int = 3):
    torch.manual_seed(42)
    return (
        torch.randn(b, lp, model.config.text_config.hidden_size),
        torch.randn(b, ls, model.expert_hidden_size),
        torch.ones(b, lp, dtype=torch.bool),
        torch.zeros(b, lp, dtype=torch.bool),
        torch.ones(b, ls, dtype=torch.bool),
        torch.ones(b, ls, dtype=torch.bool),
    )


def _forward_joint(model, prefix, suffix, p_pad, p_att, s_pad, s_att):
    pad, att = torch.cat([p_pad, s_pad], dim=1), torch.cat([p_att, s_att], dim=1)
    (_, out), _ = model.forward(
        attention_mask=make_att_2d_masks(pad, att),
        position_ids=torch.cumsum(pad, dim=1) - 1,
        inputs_embeds=[prefix, suffix],
        use_cache=False,
    )
    return out


def _prefill(model, prefix, p_pad, p_att):
    _, pkv = model.forward(
        attention_mask=make_att_2d_masks(p_pad, p_att),
        position_ids=torch.cumsum(p_pad, dim=1) - 1,
        inputs_embeds=[prefix, None],
        use_cache=True,
    )
    return pkv


def _denoise(model, p_pad, suffix, s_pad, s_att, pkv):
    b, lp = p_pad.shape
    ls = s_pad.shape[1]
    att = torch.cat([p_pad[:, None, :].expand(b, ls, lp), make_att_2d_masks(s_pad, s_att)], dim=2)
    pos = torch.sum(p_pad, dim=-1)[:, None] + torch.cumsum(s_pad, dim=1) - 1
    (_, out), _ = model.forward(
        attention_mask=att,
        position_ids=pos,
        past_key_values=pkv,
        inputs_embeds=[None, suffix],
        use_cache=True,
    )
    return out


@pytest.mark.parametrize(
    ("attention_mode", "num_vlm_layers", "num_expert_layers"),
    [("cross_attn", 4, 2), ("cross_attn", 6, 2), ("self_attn", 4, 2)],
)
def test_reduced_expert_layers_train_and_cached_inference_match(
    make_tiny_model, attention_mode, num_vlm_layers, num_expert_layers
):
    model = make_tiny_model(attention_mode, num_vlm_layers, num_expert_layers)
    prefix, suffix, p_pad, p_att, s_pad, s_att = _make_batch(model)
    prefix_len = p_pad.shape[1]

    model.train()
    model.zero_grad()
    train_out = _forward_joint(model, prefix, suffix, p_pad, p_att, s_pad, s_att)
    train_out.sum().backward()
    assert [n for n, p in model.lm_expert.named_parameters() if p.requires_grad and p.grad is None] == []

    model.eval()
    with torch.no_grad():
        pkv = _prefill(model, prefix, p_pad, p_att)
        out_1 = _denoise(model, p_pad, suffix, s_pad, s_att, pkv)
        for layer in pkv.layers:
            layer.crop(prefix_len - layer.get_seq_length())
        out_2 = _denoise(model, p_pad, suffix, s_pad, s_att, pkv)

    torch.testing.assert_close(out_1, train_out.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_2, out_1, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("expert_width_multiplier", [0.5, 0.75])
def test_cross_attn_dispatch_uses_expert_layer_index(make_tiny_model, monkeypatch, expert_width_multiplier):
    model = make_tiny_model("cross_attn", 8, 4, width_mult=expert_width_multiplier)
    model.eval()
    prefix, suffix, p_pad, p_att, s_pad, s_att = _make_batch(model)

    dispatched: dict[int, str] = {}
    orig_self, orig_cross = model.forward_attn_layer, model.forward_cross_attn_layer
    monkeypatch.setattr(
        model,
        "forward_attn_layer",
        lambda *a, **k: (dispatched.__setitem__(a[2], "self"), orig_self(*a, **k))[1],
    )
    monkeypatch.setattr(
        model,
        "forward_cross_attn_layer",
        lambda *a, **k: (dispatched.__setitem__(a[2], "cross"), orig_cross(*a, **k))[1],
    )

    with torch.no_grad():
        _forward_joint(model, prefix, suffix, p_pad, p_att, s_pad, s_att)
    assert [dispatched[i] for i in range(8)] == [
        "self",
        "self",
        "cross",
        "self",
        "self",
        "self",
        "cross",
        "self",
    ]

    with torch.no_grad():
        pkv = _prefill(model, prefix, p_pad, p_att)
        dispatched.clear()
        _denoise(model, p_pad, suffix, s_pad, s_att, pkv)
    assert dispatched == {0: "self", 2: "cross", 4: "self", 6: "cross"}
