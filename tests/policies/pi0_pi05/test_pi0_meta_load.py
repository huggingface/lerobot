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

"""PI0Policy.from_pretrained builds parameters on the meta device and matches the regular load."""

import logging

import pytest
import torch

pytest.importorskip("transformers")

import transformers.utils  # noqa: E402
from safetensors import SafetensorError  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.common.openpi_checkpoint import load_checkpoint_modules  # noqa: E402
from lerobot.policies.pi0 import PI0Config, PI0Policy, modeling_pi0  # noqa: E402
from tests.policies.common.meta_load import (  # noqa: E402
    DOWNLOAD_ARGUMENTS,
    EMBED_TOKENS,
    LM_HEAD,
    LOADER_LOGGER,
    add_unknown_weights,
    assert_same,
    assert_same_actions,
    drop_projector_bias,
    load,
    save_checkpoint,
    saved_weights,
    use_legacy_vision_names,
    use_tiny_backbone,
)
from tests.utils import require_cuda  # noqa: E402

RENAMES = {f"action_time_mlp_in.{name}": f"time_mlp_in.{name}" for name in ("weight", "bias")}


@pytest.fixture
def config(monkeypatch):
    use_tiny_backbone(monkeypatch, modeling_pi0)
    config = PI0Config(image_resolution=(28, 28), device="cpu", dtype=torch.bfloat16)
    config.input_features = {
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
    return config


def save(config, path, edit=None):
    return save_checkpoint(PI0Policy, config, path, RENAMES, edit)


def test_matches_regular_load(config, tmp_path, monkeypatch):
    def edit(state_dict):
        use_legacy_vision_names(state_dict)
        add_unknown_weights(state_dict)

    config.gradient_checkpointing = True
    path = save(config, tmp_path / "ckpt", edit)
    model, used_meta = load(PI0Policy, path, config, monkeypatch, strict=True)
    expected, _ = load(PI0Policy, path, config, monkeypatch, regular=True, strict=True)
    assert used_meta
    assert model.model.gradient_checkpointing_enabled is expected.model.gradient_checkpointing_enabled
    assert model.model.gradient_checkpointing_enabled is True
    assert_same(model, expected)
    assert_same_actions(model, expected)
    # Both paths share the conversion, so compare with the saved weights too.
    torch.testing.assert_close(model.state_dict(), saved_weights(PI0Policy, config), rtol=0, atol=0)
    lm_head = model.model.paligemma_with_expert.paligemma.lm_head.weight
    assert lm_head.data_ptr() != model.get_parameter(EMBED_TOKENS).data_ptr()
    # save_pretrained writes the layout fine-tunes have: "model." names and their own embedding table.
    native = PI0Policy(config)
    native.save_pretrained(tmp_path / "native")
    reloaded, used_meta = load(PI0Policy, tmp_path / "native", config, monkeypatch)
    assert used_meta
    assert_same(reloaded, native)


@require_cuda
def test_matches_regular_load_on_cuda(config, tmp_path, monkeypatch):
    path = save(config, tmp_path / "ckpt")
    config.device = "cuda"
    model, used_meta = load(PI0Policy, path, config, monkeypatch)
    expected, _ = load(PI0Policy, path, config, monkeypatch, regular=True)
    assert used_meta
    assert_same(model, expected)
    assert_same_actions(model, expected)


def test_subclass_with_its_own_constructor(config, tmp_path, monkeypatch):
    class Subclass(PI0Policy):
        _supports_meta_load = True

        def __init__(self, config, extra=None):
            super().__init__(config)
            self.extra = extra

    path = save(config, tmp_path / "ckpt")
    model, used_meta = load(Subclass, path, config, monkeypatch, extra=1)
    expected, _ = load(PI0Policy, path, config, monkeypatch, regular=True)
    assert used_meta and type(model) is Subclass and model.extra == 1
    assert_same(model, expected)


def test_subclass_loads_the_regular_way(config, tmp_path, monkeypatch, caplog):
    # A subclass may, for example, read its parameters in its constructor, which only the regular path allows.
    class Subclass(PI0Policy):
        def _convert_openpi_state_dict(self, state_dict):
            self.converted = True
            return super()._convert_openpi_state_dict(state_dict)

    path = save(config, tmp_path / "ckpt")
    with caplog.at_level(logging.INFO, logger=LOADER_LOGGER):
        model, used_meta = load(Subclass, path, config, monkeypatch)
    assert "regular way: Subclass does not set _supports_meta_load in its own body" in caplog.text
    expected, _ = load(Subclass, path, config, monkeypatch, regular=True)
    assert not used_meta and model.converted
    assert_same(model, expected)


def tie_lm_head(policy):
    paligemma = policy.model.paligemma_with_expert.paligemma
    paligemma.lm_head.weight = paligemma.model.language_model.embed_tokens.weight


def derive_buffer(policy):
    policy.model.register_buffer("doubled", policy.model.state_proj.bias.detach() * 2, persistent=False)


@pytest.mark.parametrize("change", [tie_lm_head, derive_buffer])
def test_model_the_loader_cannot_fill_loads_the_regular_way(config, tmp_path, monkeypatch, caplog, change):
    class Subclass(PI0Policy):
        _supports_meta_load = True

        def __init__(self, config):
            super().__init__(config)
            change(self)

    path = save(config, tmp_path / "ckpt")
    with caplog.at_level(logging.WARNING, logger=LOADER_LOGGER):
        model, used_meta = load(Subclass, path, config, monkeypatch)
    assert "regular way: the policy shares a parameter or has a buffer on the meta device" in caplog.text
    expected, _ = load(Subclass, path, config, monkeypatch, regular=True)
    assert not used_meta
    assert_same(model, expected)


def test_bigger_action_space_loads_the_regular_way(config, tmp_path, monkeypatch, caplog):
    path = save(config, tmp_path / "ckpt")
    state_proj = saved_weights(PI0Policy, config)["model.state_proj.weight"]
    config.max_action_dim = 48
    with caplog.at_level(logging.INFO, logger=LOADER_LOGGER):
        model, used_meta = load(PI0Policy, path, config, monkeypatch)
    assert "for model.action_in_proj.weight, which needs shape (16, 48)" in caplog.text
    expected, _ = load(PI0Policy, path, config, monkeypatch, regular=True)
    assert not used_meta
    assert_same(model, expected)
    # Both sides load the regular way, so check a weight that fits against the checkpoint.
    assert torch.equal(model.model.state_proj.weight, state_proj)


def test_strict_refuses_a_checkpoint_that_leaves_a_weight_unfilled(config, tmp_path, monkeypatch):
    path = save(config, tmp_path / "ckpt", drop_projector_bias)
    with pytest.raises(RuntimeError, match="multi_modal_projector.linear.bias"):
        load(PI0Policy, path, config, monkeypatch, strict=True)


def test_download_arguments_reach_the_weights(config, tmp_path, monkeypatch):
    path = save(config, tmp_path / "ckpt", drop_projector_bias)
    cached_file = transformers.utils.cached_file
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)
        return cached_file(*args)

    monkeypatch.setattr(transformers.utils, "cached_file", record)
    model, used_meta = load(PI0Policy, path, config, monkeypatch, **DOWNLOAD_ARGUMENTS)
    # One lookup, with every option, serves whichever path loads the weights.
    assert calls == [DOWNLOAD_ARGUMENTS] and not used_meta
    # A checkpoint that leaves a weight unfilled still loads the weights it has.
    assert torch.equal(model.get_parameter(LM_HEAD), saved_weights(PI0Policy, config)[LM_HEAD])


def test_missing_or_unreadable_weights_raise(config, tmp_path, monkeypatch):
    with pytest.raises(OSError, match="model.safetensors"):
        load(PI0Policy, tmp_path, config, monkeypatch, regular=True)
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(SafetensorError):
        load(PI0Policy, tmp_path, config, monkeypatch, regular=True)


def test_loading_inside_torch_device_meta_raises(config, tmp_path):
    # Nothing would place the weights, so it must fail instead of returning a policy without them.
    path = save(config, tmp_path / "ckpt")
    with pytest.raises(NotImplementedError, match="meta tensor"), torch.device("meta"):
        PI0Policy.from_pretrained(path, config=config)


def test_a_policy_loaded_in_parts_switches_to_evaluation_mode(config, tmp_path):
    config.freeze_vision_encoder = True
    config.train_expert_only = True
    path = save_checkpoint(PI0Policy, config, tmp_path / "ckpt", RENAMES)
    part = load_checkpoint_modules(
        PI0Policy, str(path / "model.safetensors"), config, ["model.paligemma_with_expert.gemma_expert.model"]
    )

    part.eval()

    assert not any(module.training for module in part.modules())
