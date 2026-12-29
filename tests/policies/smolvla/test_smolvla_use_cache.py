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
"""SmolVLA inference without the prefix KV cache (`use_cache=False`)."""

from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")

from lerobot.policies.smolvla import smolvlm_with_expert  # noqa: E402
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching  # noqa: E402


def _tiny_model(monkeypatch: pytest.MonkeyPatch, use_cache: bool) -> VLAFlowMatching:
    """A tiny randomly initialized SmolVLM backbone; nothing is downloaded."""
    tiny = transformers.SmolVLMConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 1000,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 32,
            "patch_size": 8,
        },
        scale_factor=2,
    )
    tokenizer = SimpleNamespace(fake_image_token_id=1, global_image_token_id=2, image_token_id=3)
    monkeypatch.setattr(smolvlm_with_expert.AutoConfig, "from_pretrained", lambda *args, **kwargs: tiny)
    monkeypatch.setattr(
        smolvlm_with_expert.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(tokenizer=tokenizer),
    )
    torch.manual_seed(0)
    config = SmolVLAConfig(
        load_vlm_weights=False,
        use_cache=use_cache,
        chunk_size=4,
        n_action_steps=4,
        max_state_dim=8,
        max_action_dim=8,
        num_steps=3,
        resize_imgs_with_padding=None,
        prefix_length=-1,
        device="cpu",
        num_vlm_layers=4,
        num_expert_layers=-1,
    )
    return VLAFlowMatching(config).eval()


def test_sampling_without_kv_cache_matches_cached_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    cached = _tiny_model(monkeypatch, use_cache=True)
    uncached = _tiny_model(monkeypatch, use_cache=False)
    uncached.load_state_dict(cached.state_dict())

    torch.manual_seed(1)
    image = torch.rand(1, 3, 32, 32) * 2 - 1
    lang_tokens = torch.randint(0, 1000, (1, 5))
    inputs = (
        [image],
        [torch.ones(1, dtype=torch.bool)],
        lang_tokens,
        torch.ones(1, 5, dtype=torch.bool),
        torch.randn(1, 8),
    )
    noise = torch.randn(1, 4, 8)
    with torch.no_grad():
        expected = cached.sample_actions(*inputs, noise=noise)
        actions = uncached.sample_actions(*inputs, noise=noise)
    torch.testing.assert_close(actions, expected, atol=1e-5, rtol=1e-5)
