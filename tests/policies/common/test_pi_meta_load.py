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

"""`from_pretrained` of pi0, pi0.5 and pi0-FAST builds the parameters on the meta device and matches the regular load."""

import logging

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("scipy")

import transformers.utils  # noqa: E402
from safetensors import SafetensorError  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.common.openpi_checkpoint import load_checkpoint_modules  # noqa: E402
from lerobot.policies.pi0 import PI0Config, PI0Policy, modeling_pi0  # noqa: E402
from lerobot.policies.pi0_fast import PI0FastConfig, PI0FastPolicy, modeling_pi0_fast  # noqa: E402
from lerobot.policies.pi05 import PI05Config, PI05Policy, modeling_pi05  # noqa: E402
from lerobot.utils.constants import ACTION_TOKEN_MASK, ACTION_TOKENS  # noqa: E402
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
    observation,
    save_checkpoint,
    saved_weights,
    use_legacy_vision_names,
    use_tiny_backbone,
)
from tests.utils import require_cuda  # noqa: E402

TIME = {f"action_time_mlp_in.{name}": f"time_mlp_in.{name}" for name in ("weight", "bias")}
# Each policy's config, its module, and the weights its OpenPI checkpoints name otherwise.
POLICIES = {
    PI0Policy: (PI0Config, modeling_pi0, TIME),
    PI05Policy: (PI05Config, modeling_pi05, {new: old for old, new in TIME.items()}),
    PI0FastPolicy: (PI0FastConfig, modeling_pi0_fast, None),
}
only_pi0 = pytest.mark.parametrize("policy_cls", [PI0Policy])


class Tokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


@pytest.fixture(params=POLICIES, ids=lambda policy_cls: policy_cls.name)
def policy_cls(request):
    return request.param


@pytest.fixture
def config(policy_cls, monkeypatch):
    config_cls, module, _ = POLICIES[policy_cls]
    use_tiny_backbone(monkeypatch, module)
    if policy_cls is PI0FastPolicy:
        monkeypatch.setattr(module, "AutoProcessor", Tokenizer)
        monkeypatch.setattr(module, "AutoTokenizer", Tokenizer)
    config = config_cls(image_resolution=(28, 28), device="cpu", dtype=torch.bfloat16)
    config.input_features = {
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
    return config


def save(policy_cls, config, path, edit=None):
    return save_checkpoint(policy_cls, config, path, POLICIES[policy_cls][2], edit)


def assert_same_loss(actual, expected):
    """Compare the training loss, since decoding actions needs the real tokenizers."""
    tokens = torch.arange(1, 7, device=expected.config.device).unsqueeze(0)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    batch = observation(expected.config) | {ACTION_TOKENS: tokens, ACTION_TOKEN_MASK: mask}
    assert torch.equal(actual.forward(batch)[0], expected.forward(batch)[0])


def test_matches_regular_load(policy_cls, config, tmp_path, monkeypatch, caplog):
    def edit(state_dict):
        use_legacy_vision_names(state_dict)
        add_unknown_weights(state_dict)

    config.gradient_checkpointing = True
    path = save(policy_cls, config, tmp_path / "ckpt", edit)
    with caplog.at_level(logging.WARNING):
        model, used_meta = load(policy_cls, path, config, monkeypatch, strict=True)
    unexpected = ["model.state_mlp_in.bias", "model.state_mlp_in.weight"]
    assert f"Unexpected key(s) when loading model: {unexpected}" in caplog.text
    expected, _ = load(policy_cls, path, config, monkeypatch, regular=True, strict=True)
    assert used_meta
    assert model.model.gradient_checkpointing_enabled is expected.model.gradient_checkpointing_enabled
    assert model.model.gradient_checkpointing_enabled is True
    assert_same(model, expected)
    if policy_cls is PI0FastPolicy:
        assert_same_loss(model, expected)
        assert isinstance(model.action_tokenizer, Tokenizer)
        assert isinstance(model.model._paligemma_tokenizer, Tokenizer)
    else:
        assert_same_actions(model, expected)
    # Both paths share the conversion, so compare with the saved weights too.
    torch.testing.assert_close(model.state_dict(), saved_weights(policy_cls, config), rtol=0, atol=0)
    lm_head = model.model.paligemma_with_expert.paligemma.lm_head.weight
    assert lm_head.data_ptr() != model.get_parameter(EMBED_TOKENS).data_ptr()
    # save_pretrained writes the layout fine-tunes have: "model." names and their own embedding table.
    native = policy_cls(config)
    native.save_pretrained(tmp_path / "native")
    reloaded, used_meta = load(policy_cls, tmp_path / "native", config, monkeypatch)
    assert used_meta
    assert_same(reloaded, native)


@require_cuda
@only_pi0
def test_matches_regular_load_on_cuda(policy_cls, config, tmp_path, monkeypatch):
    path = save(policy_cls, config, tmp_path / "ckpt")
    config.device = "cuda"
    model, used_meta = load(policy_cls, path, config, monkeypatch)
    expected, _ = load(policy_cls, path, config, monkeypatch, regular=True)
    assert used_meta
    assert_same(model, expected)
    assert_same_actions(model, expected)


@only_pi0
def test_subclass_with_its_own_constructor(policy_cls, config, tmp_path, monkeypatch):
    class Subclass(policy_cls):
        _supports_meta_load = True

        def __init__(self, config, extra=None):
            super().__init__(config)
            self.extra = extra

    path = save(policy_cls, config, tmp_path / "ckpt")
    model, used_meta = load(Subclass, path, config, monkeypatch, extra=1)
    expected, _ = load(policy_cls, path, config, monkeypatch, regular=True)
    assert used_meta and type(model) is Subclass and model.extra == 1
    assert_same(model, expected)


def test_subclass_loads_the_regular_way(policy_cls, config, tmp_path, monkeypatch, caplog):
    # A subclass may, for example, read its parameters in its constructor, which only the regular path allows.
    class Subclass(policy_cls):
        def _convert_openpi_state_dict(self, state_dict):
            self.converted = True
            return super()._convert_openpi_state_dict(state_dict)

    path = save(policy_cls, config, tmp_path / "ckpt")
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


@only_pi0
@pytest.mark.parametrize("change", [tie_lm_head, derive_buffer])
def test_model_the_loader_cannot_fill_loads_the_regular_way(
    policy_cls, config, tmp_path, monkeypatch, caplog, change
):
    class Subclass(policy_cls):
        _supports_meta_load = True

        def __init__(self, config):
            super().__init__(config)
            change(self)

    path = save(policy_cls, config, tmp_path / "ckpt")
    with caplog.at_level(logging.WARNING, logger=LOADER_LOGGER):
        model, used_meta = load(Subclass, path, config, monkeypatch)
    assert "regular way: the policy shares a parameter or has a buffer on the meta device" in caplog.text
    expected, _ = load(Subclass, path, config, monkeypatch, regular=True)
    assert not used_meta
    assert_same(model, expected)


@only_pi0
def test_bigger_action_space_loads_the_regular_way(policy_cls, config, tmp_path, monkeypatch, caplog):
    path = save(policy_cls, config, tmp_path / "ckpt")
    state_proj = saved_weights(policy_cls, config)["model.state_proj.weight"]
    config.max_action_dim = 48
    with caplog.at_level(logging.INFO, logger=LOADER_LOGGER):
        model, used_meta = load(policy_cls, path, config, monkeypatch)
    assert "for model.action_in_proj.weight, which needs shape (16, 48)" in caplog.text
    expected, _ = load(policy_cls, path, config, monkeypatch, regular=True)
    assert not used_meta
    assert_same(model, expected)
    # Both sides load the regular way, so check a weight that fits against the checkpoint.
    assert torch.equal(model.model.state_proj.weight, state_proj)


@pytest.mark.parametrize("policy_cls", [PI05Policy])
def test_proprioceptive_memory(policy_cls, config, tmp_path, monkeypatch, caplog):
    # A checkpoint saved without the memory projection keeps the regular path, which initializes it fresh.
    # That is the expected way to start from a base checkpoint, so it is logged only at debug level.
    config.use_proprioceptive_memory = False
    path = save(policy_cls, config, tmp_path / "ckpt")
    config.use_proprioceptive_memory = True
    with caplog.at_level(logging.INFO, logger=LOADER_LOGGER):
        model, used_meta = load(policy_cls, path, config, monkeypatch)
    assert "regular way" not in caplog.text
    expected, _ = load(policy_cls, path, config, monkeypatch, regular=True)
    assert not used_meta
    assert_same(model, expected)


@pytest.mark.parametrize("policy_cls", [PI0Policy, PI0FastPolicy])
def test_strict_refuses_a_checkpoint_that_leaves_a_weight_unfilled(policy_cls, config, tmp_path, monkeypatch):
    path = save(policy_cls, config, tmp_path / "ckpt", drop_projector_bias)
    with pytest.raises(RuntimeError, match="multi_modal_projector.linear.bias"):
        load(policy_cls, path, config, monkeypatch, strict=True)


def test_download_arguments_reach_the_weights(policy_cls, config, tmp_path, monkeypatch):
    path = save(policy_cls, config, tmp_path / "ckpt", drop_projector_bias)
    cached_file = transformers.utils.cached_file
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)
        return cached_file(*args)

    monkeypatch.setattr(transformers.utils, "cached_file", record)
    model, used_meta = load(policy_cls, path, config, monkeypatch, **DOWNLOAD_ARGUMENTS)
    # One lookup, with every option, serves whichever path loads the weights.
    assert calls == [DOWNLOAD_ARGUMENTS] and not used_meta
    # A checkpoint that leaves a weight unfilled still loads the weights it has.
    assert torch.equal(model.get_parameter(LM_HEAD), saved_weights(policy_cls, config)[LM_HEAD])


def test_missing_or_unreadable_weights_raise(policy_cls, config, tmp_path, monkeypatch):
    with pytest.raises(OSError, match="model.safetensors"):
        load(policy_cls, tmp_path, config, monkeypatch, regular=True)
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(SafetensorError):
        load(policy_cls, tmp_path, config, monkeypatch, regular=True)


def test_loading_inside_torch_device_meta_raises(policy_cls, config, tmp_path):
    # Nothing would place the weights, so it must fail instead of returning a policy without them.
    path = save(policy_cls, config, tmp_path / "ckpt")
    with pytest.raises(NotImplementedError, match="meta tensor"), torch.device("meta"):
        policy_cls.from_pretrained(path, config=config)


@only_pi0
def test_a_policy_loaded_in_parts_switches_to_evaluation_mode(policy_cls, config, tmp_path):
    config.freeze_vision_encoder = True
    config.train_expert_only = True
    path = save(policy_cls, config, tmp_path / "ckpt")
    part = load_checkpoint_modules(
        policy_cls,
        str(path / "model.safetensors"),
        config,
        ["model.paligemma_with_expert.gemma_expert.model"],
    )

    part.eval()

    assert not any(module.training for module in part.modules())
    # In training mode, the full policy still keeps its frozen part in evaluation mode.
    frozen = policy_cls(config).train().model.paligemma_with_expert.paligemma
    assert not any(module.training for module in frozen.modules())
