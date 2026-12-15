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

"""Tests for RoboProgress processor pipeline."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import torch

from lerobot.lerobot_types import TransitionKey
from lerobot.rewards.factory import make_reward_pre_post_processors
from lerobot.rewards.roboprogress import RoboProgressConfig, processor_roboprogress
from lerobot.rewards.roboprogress.configuration_roboprogress import (
    ROBOPROGRESS_OBJ_TOKEN,
    ROBOPROGRESS_PROG_TOKEN,
    ROBOPROGRESS_REGION_TOKEN,
    ROBOPROGRESS_SPECIAL_TOKENS,
    ROBOPROGRESS_SUBTASK_TOKEN,
)
from lerobot.rewards.roboprogress.modeling_roboprogress import ROBOPROGRESS_FEATURE_PREFIX
from lerobot.rewards.roboprogress.processor_roboprogress import RoboProgressEncoderProcessorStep

FAKE_VLM_CONFIG = {"model_type": "fake", "text_config": {"hidden_size": 8, "vocab_size": 108}}


class _FakeTokenizer:
    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<eos>": 0}
        self.eos_token = "<eos>"
        self.pad_token = None

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(self, mapping: dict[str, list[str]]) -> int:
        added = 0
        for token in mapping.get("additional_special_tokens", []):
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)
                added += 1
        return added

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab[token]


class _FakeAutoProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.image_processor = SimpleNamespace(merge_size=2, patch_size=16, temporal_patch_size=2)
        self.seen_conversations: list = []

    def apply_chat_template(self, msg, **kwargs):
        self.seen_conversations.append(msg)
        return "prompt"

    def __call__(self, *, text, images, **kwargs):
        batch_size = len(text)
        return {
            "input_ids": torch.ones((batch_size, 4), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, 4), dtype=torch.long),
            "pixel_values": torch.zeros((batch_size * 4, 12)),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * batch_size, dtype=torch.long),
        }


def _patch_processor(monkeypatch) -> _FakeAutoProcessor:
    fake_proc = _FakeAutoProcessor()
    monkeypatch.setattr(processor_roboprogress, "require_package", lambda *a, **kw: None)
    monkeypatch.setattr(
        processor_roboprogress,
        "AutoProcessor",
        SimpleNamespace(from_pretrained=lambda *a, **kw: fake_proc),
    )
    fake_qwen_utils = ModuleType("qwen_vl_utils")
    fake_qwen_utils.process_vision_info = lambda convs, **kw: ([], None, {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", fake_qwen_utils)
    return fake_proc


def test_encoder_registers_special_tokens_and_encodes_transition(monkeypatch):
    fake_proc = _patch_processor(monkeypatch)
    step = RoboProgressEncoderProcessorStep(image_key="observation.images.top", max_frames=2)

    for token in ROBOPROGRESS_SPECIAL_TOKENS:
        assert token in fake_proc.tokenizer.get_vocab()
    assert fake_proc.tokenizer.pad_token == "<eos>"

    transition = {
        TransitionKey.OBSERVATION: {
            "observation.images.top": torch.zeros((1, 3, 3, 16, 16), dtype=torch.float32)
        },
        TransitionKey.COMPLEMENTARY_DATA: {"task": "put the cube in the spot"},
    }
    out = step(transition)
    obs = out[TransitionKey.OBSERVATION]

    # Conversation must interleave image -> <obj> -> 18x<region> -> <subtask> -> <prog> for 2 capped frames.
    content = fake_proc.seen_conversations[0][0]["content"]
    assert len(content) == 1 + 2 * 5
    assert content[2] == {"type": "text", "text": ROBOPROGRESS_OBJ_TOKEN}
    assert content[3] == {"type": "text", "text": ROBOPROGRESS_REGION_TOKEN * 18}
    assert content[4] == {"type": "text", "text": ROBOPROGRESS_SUBTASK_TOKEN}
    assert content[5] == {"type": "text", "text": ROBOPROGRESS_PROG_TOKEN}

    assert f"{ROBOPROGRESS_FEATURE_PREFIX}input_ids" in obs
    assert obs[f"{ROBOPROGRESS_FEATURE_PREFIX}prog_token_id"] == fake_proc.tokenizer.convert_tokens_to_ids(
        ROBOPROGRESS_PROG_TOKEN
    )
    assert obs[f"{ROBOPROGRESS_FEATURE_PREFIX}obj_token_id"] == fake_proc.tokenizer.convert_tokens_to_ids(
        ROBOPROGRESS_OBJ_TOKEN
    )
    assert obs[f"{ROBOPROGRESS_FEATURE_PREFIX}image_merge_size"] == 2
    assert obs[f"{ROBOPROGRESS_FEATURE_PREFIX}image_patch_size"] == 16
    assert obs[f"{ROBOPROGRESS_FEATURE_PREFIX}image_temporal_patch_size"] == 2


def test_factory_builds_roboprogress_pre_post_processors(monkeypatch):
    _patch_processor(monkeypatch)
    cfg = RoboProgressConfig(device="cpu", vlm_config=FAKE_VLM_CONFIG)
    preprocessor, postprocessor = make_reward_pre_post_processors(cfg)

    assert len(preprocessor.steps) == 3
    assert isinstance(preprocessor.steps[1], RoboProgressEncoderProcessorStep)
    assert len(postprocessor.steps) == 0
