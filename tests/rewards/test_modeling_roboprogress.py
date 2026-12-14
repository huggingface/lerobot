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

"""Tests for RoboProgress reward model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from huggingface_hub.constants import CONFIG_NAME, SAFETENSORS_SINGLE_FILE

from lerobot.configs.rewards import RewardModelConfig
from lerobot.rewards.factory import get_reward_model_class, make_reward_model_config
from lerobot.rewards.roboprogress import (
    ROBOPROGRESS_SUBTASK_PRIMITIVES,
    RoboProgressConfig,
    configuration_roboprogress,
    modeling_roboprogress,
)
from lerobot.rewards.roboprogress.configuration_roboprogress import ROBOPROGRESS_SPECIAL_TOKENS
from lerobot.rewards.roboprogress.modeling_roboprogress import (
    ROBOPROGRESS_FEATURE_PREFIX,
    RoboProgressOutput,
    RoboProgressRewardModel,
    convert_bins_to_continuous,
    crop_regions,
    patchify_crops,
    region_boxes,
    sort_corners,
    unpatchify_image,
)

_FAKE_TOKENIZER_LEN = 100
_EXPECTED_RESIZED_VOCAB = _FAKE_TOKENIZER_LEN + len(ROBOPROGRESS_SPECIAL_TOKENS)


class _FakeQwenConfig:
    def __init__(self, hidden_dim: int = 8, vocab_size: int = _FAKE_TOKENIZER_LEN) -> None:
        self.text_config = SimpleNamespace(hidden_size=hidden_dim, vocab_size=vocab_size)
        self._hidden_dim = hidden_dim
        self._vocab_size = vocab_size

    def to_dict(self) -> dict:
        return {
            "model_type": "fake_qwen",
            "text_config": {
                "hidden_size": self._hidden_dim,
                "vocab_size": self._vocab_size,
            },
        }


class _FakeVisual(torch.nn.Module):
    def __init__(self, hidden_dim: int = 8, zoom_tokens: int = 2) -> None:
        super().__init__()
        self._param = torch.nn.Parameter(torch.zeros(1))
        self.hidden_dim = hidden_dim
        self.zoom_tokens = zoom_tokens

    def forward(self, rows: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        num_crops = grid_thw.shape[0]
        return torch.ones(
            num_crops * self.zoom_tokens * self.zoom_tokens,
            self.hidden_dim,
            device=rows.device,
            dtype=rows.dtype,
        )


class _FakeBackbone(torch.nn.Module):
    """Minimal Qwen3VLModel stand-in supporting input embedding hooks and visual tower."""

    def __init__(self, hidden_dim: int = 8, vocab_size: int = _EXPECTED_RESIZED_VOCAB) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.config = _FakeQwenConfig(hidden_dim, vocab_size)
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_dim)
        self.visual = _FakeVisual(hidden_dim=hidden_dim, zoom_tokens=2)
        self.call_count = 0
        self.recorded_embeddings: list[torch.Tensor] = []

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed_tokens

    def resize_token_embeddings(self, new_size: int) -> None:
        self.embed_tokens = torch.nn.Embedding(new_size, self.hidden_dim)

    def forward(self, **kwargs):
        self.call_count += 1
        input_ids = kwargs["input_ids"]
        embedded = self.embed_tokens(input_ids)
        self.recorded_embeddings.append(embedded.detach().clone())
        return SimpleNamespace(hidden_states=(embedded,), last_hidden_state=embedded)


class _FakeFullModel(torch.nn.Module):
    def __init__(self, hidden_dim: int = 8, vocab_size: int = _EXPECTED_RESIZED_VOCAB) -> None:
        super().__init__()
        self.model = _FakeBackbone(hidden_dim=hidden_dim, vocab_size=vocab_size)

    def resize_token_embeddings(self, new_size: int) -> None:
        self.model.resize_token_embeddings(new_size)


class _FakeTokenizer:
    def __init__(self, length: int = _FAKE_TOKENIZER_LEN) -> None:
        self._length = length

    def __len__(self) -> int:
        return self._length


def _patch_build(monkeypatch, hidden_dim: int = 8):
    monkeypatch.setattr(configuration_roboprogress, "require_package", lambda *a, **kw: None)
    monkeypatch.setattr(modeling_roboprogress, "require_package", lambda *a, **kw: None)
    monkeypatch.setattr(
        configuration_roboprogress,
        "AutoConfig",
        SimpleNamespace(
            from_pretrained=lambda *a, **kw: _FakeQwenConfig(hidden_dim=hidden_dim),
            for_model=lambda model_type, **kw: _FakeQwenConfig(
                hidden_dim=kw["text_config"]["hidden_size"],
                vocab_size=kw["text_config"]["vocab_size"],
            ),
        ),
    )
    monkeypatch.setattr(
        configuration_roboprogress,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTokenizer()),
    )
    monkeypatch.setattr(
        modeling_roboprogress,
        "AutoModelForImageTextToText",
        SimpleNamespace(
            from_pretrained=lambda *a, **kw: _FakeFullModel(hidden_dim=hidden_dim),
            from_config=lambda cfg, **kw: _FakeFullModel(
                hidden_dim=cfg.text_config.hidden_size,
                vocab_size=cfg.text_config.vocab_size,
            ),
        ),
    )


def test_config_registered_and_factory_resolves():
    assert "roboprogress" in RewardModelConfig.get_known_choices()
    assert get_reward_model_class("roboprogress") is RoboProgressRewardModel


def test_config_validation_rejects_bad_values():
    fake_vlm = {"model_type": "fake", "text_config": {"hidden_size": 8, "vocab_size": 108}}
    with pytest.raises(ValueError, match="max_frames"):
        RoboProgressConfig(device="cpu", max_frames=0, vlm_config=fake_vlm)
    with pytest.raises(ValueError, match="num_subsampled_frames"):
        RoboProgressConfig(device="cpu", num_subsampled_frames=0, vlm_config=fake_vlm)
    with pytest.raises(ValueError, match="stride"):
        RoboProgressConfig(device="cpu", stride=0, vlm_config=fake_vlm)
    with pytest.raises(ValueError, match="num_regions"):
        RoboProgressConfig(device="cpu", num_regions=3, vlm_config=fake_vlm)


def test_convert_bins_to_continuous():
    logits = torch.full((2, 3, 10), -1e4)
    logits[0, 0, 0] = 10.0
    logits[0, 1, 9] = 10.0
    logits[1, 2, :] = 0.0
    out = convert_bins_to_continuous(logits)
    assert out.shape == (2, 3)
    assert torch.isclose(out[0, 0], torch.tensor(0.0), atol=1e-4)
    assert torch.isclose(out[0, 1], torch.tensor(1.0), atol=1e-4)
    assert torch.isclose(out[1, 2], torch.tensor(0.5), atol=1e-4)


def test_region_geometry_roundtrip():
    boxes = torch.tensor([[0.8, 0.7, 0.2, 0.1]])
    sorted_b = sort_corners(boxes)
    assert torch.allclose(sorted_b, torch.tensor([[0.2, 0.1, 0.8, 0.7]]))

    reg = region_boxes(boxes, min_w=torch.tensor([0.1]), min_h=torch.tensor([0.1]), context_scale=2.5)
    assert reg.shape == (1, 2, 4)
    assert (reg >= 0.0).all() and (reg <= 1.0).all()

    merge, patch, temporal = 2, 4, 2
    img = torch.randn(1, 3, 16, 16)
    rows = patchify_crops(img, merge=merge, patch=patch, temporal=temporal)
    reconstructed = unpatchify_image(rows, h=4, w=4, merge=merge, patch=patch, temporal=temporal)
    torch.testing.assert_close(reconstructed, img[0])

    crops = crop_regions(img[0], reg[0], size=8)
    assert crops.shape == (2, 3, 8, 8)


def test_predict_progress_two_pass_injects_region_tokens_and_cleans_hook(monkeypatch):
    _patch_build(monkeypatch, hidden_dim=8)
    cfg = make_reward_model_config(
        "roboprogress",
        device="cpu",
        pretrained_path=None,
        torch_dtype="float32",
        region_grid=1,
        region_zoom_tokens=2,
    )
    model = RoboProgressRewardModel(cfg)
    assert model.is_trainable is False

    obj_id, reg_id, sub_id, prog_id = 101, 102, 103, 104
    seq = [1, obj_id, reg_id, reg_id, sub_id, prog_id, 2, obj_id, reg_id, reg_id, sub_id, prog_id]
    input_ids = torch.tensor([seq, seq], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    merge, patch, temporal = 2, 2, 2
    pixel_values = torch.randn(4 * 16, 3 * temporal * patch * patch)
    image_grid_thw = torch.tensor([[1, 4, 4]] * 4, dtype=torch.long)

    batch = {
        f"{ROBOPROGRESS_FEATURE_PREFIX}input_ids": input_ids,
        f"{ROBOPROGRESS_FEATURE_PREFIX}attention_mask": attention_mask,
        f"{ROBOPROGRESS_FEATURE_PREFIX}pixel_values": pixel_values,
        f"{ROBOPROGRESS_FEATURE_PREFIX}image_grid_thw": image_grid_thw,
        f"{ROBOPROGRESS_FEATURE_PREFIX}prog_token_id": prog_id,
        f"{ROBOPROGRESS_FEATURE_PREFIX}obj_token_id": obj_id,
        f"{ROBOPROGRESS_FEATURE_PREFIX}subtask_token_id": sub_id,
        f"{ROBOPROGRESS_FEATURE_PREFIX}region_token_id": reg_id,
        f"{ROBOPROGRESS_FEATURE_PREFIX}image_merge_size": merge,
        f"{ROBOPROGRESS_FEATURE_PREFIX}image_patch_size": patch,
        f"{ROBOPROGRESS_FEATURE_PREFIX}image_temporal_patch_size": temporal,
    }

    with torch.inference_mode():
        out = model.predict_progress(batch)

    assert isinstance(out, RoboProgressOutput)
    assert model.model.call_count == 2
    # Pass 2 must replace `<|region|>` embeddings while leaving non-region embeddings untouched.
    pass1_emb, pass2_emb = model.model.recorded_embeddings
    reg_mask = input_ids == reg_id
    assert not torch.equal(pass1_emb[reg_mask], pass2_emb[reg_mask])
    torch.testing.assert_close(pass1_emb[~reg_mask], pass2_emb[~reg_mask])
    # Forward hook must be cleanly removed after Pass 2.
    assert len(model.model.get_input_embeddings()._forward_hooks) == 0

    assert out.progress.shape == (2, 2)
    assert out.success_probability.shape == (2, 2)
    assert out.object_box.shape == (2, 2, 4)
    assert out.subtask_scores.shape == (2, 2, len(ROBOPROGRESS_SUBTASK_PRIMITIVES))
    assert out.subtask_indices.shape == (2, 2)
    assert (out.progress >= 0.0).all() and (out.progress <= 1.0).all()
    assert (out.success_probability >= 0.0).all() and (out.success_probability <= 1.0).all()
    assert (out.object_box[..., 0] <= out.object_box[..., 2]).all()
    assert (out.object_box[..., 1] <= out.object_box[..., 3]).all()


def test_predict_progress_error_paths_and_non_trainable(monkeypatch):
    _patch_build(monkeypatch, hidden_dim=8)
    cfg = RoboProgressConfig(device="cpu", pretrained_path=None, torch_dtype="float32")
    model = RoboProgressRewardModel(cfg)

    with pytest.raises(NotImplementedError, match="not trainable"):
        model.forward({})

    with pytest.raises(KeyError, match="input_ids"):
        model.predict_progress({})

    with pytest.raises(KeyError, match="token metadata"):
        model.predict_progress({f"{ROBOPROGRESS_FEATURE_PREFIX}input_ids": torch.tensor([[1, 2]])})


def test_save_and_from_pretrained_lerobot_checkpoint_roundtrip(monkeypatch, tmp_path):
    _patch_build(monkeypatch, hidden_dim=8)
    cfg = RoboProgressConfig(device="cpu", pretrained_path=None, torch_dtype="float32")
    model = RoboProgressRewardModel(cfg)
    with torch.no_grad():
        model.primitive_embeddings.copy_(torch.randn_like(model.primitive_embeddings))
    model.save_pretrained(tmp_path)

    assert (tmp_path / CONFIG_NAME).is_file()
    assert (tmp_path / SAFETENSORS_SINGLE_FILE).is_file()

    loaded = RoboProgressRewardModel.from_pretrained(tmp_path, strict=True)
    assert isinstance(loaded, RoboProgressRewardModel)
    assert loaded.config.pretrained_path == str(tmp_path)
    assert loaded.primitive_embeddings.dtype == torch.float32
    for k, v in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v)
