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

"""A GR00T fine-tune loads without the base model's weights, with the same result as with them."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import Qwen3VLConfig

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies import make_policy
from lerobot.policies.groot import groot_n1_7
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.groot.groot_n1_7 import GR00T_N1_7_DEFAULTS, GR00TN17, GR00TN17Config
from lerobot.policies.groot.modeling_groot import GrootPolicy


def _save_base(path):
    Qwen3VLConfig(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "vocab_size": 64,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
    ).save_pretrained(path / "backbone")
    small = {"num_layers": 1, "num_attention_heads": 2, "attention_head_dim": 16}
    config = GR00TN17Config(
        model_name=str(path / "backbone"),
        select_layer=1,
        backbone_embedding_dim=32,
        hidden_size=32,
        input_embedding_dim=32,
        diffusion_model_cfg=GR00T_N1_7_DEFAULTS["diffusion_model_cfg"] | small,
        vl_self_attention_cfg=GR00T_N1_7_DEFAULTS["vl_self_attention_cfg"] | small,
        # On in NVIDIA's base model too. The policy's config turns the last 2 off.
        load_bf16=True,
        tune_llm=True,
        tune_visual=True,
    )
    base = path / "base"
    # In bfloat16, as NVIDIA's base model.
    GR00TN17(config, load_backbone_weights=False).to(torch.bfloat16).save_pretrained(base)
    (base / "processor_config.json").write_text("{}")
    return base


def _config(base, **kwargs):
    camera = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32))
    return GrootConfig(
        base_model_path=str(base), input_features={"observation.images.cam": camera}, device="cpu", **kwargs
    )


def _save_finetune(path, dtype=torch.float32):
    base = _save_base(path)
    # Not the base model's number of denoising steps, and a part of the action head stays frozen.
    policy = GrootPolicy(_config(base, dtype=dtype, num_inference_timesteps=3, tune_projector=False))
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(torch.randn_like(parameter), alpha=1e-3)
    policy.save_pretrained(path / "finetune")
    return base, path / "finetune"


def _tensors(module):
    return dict([*module.named_parameters(), *module.named_buffers()])


def _assert_same(expected, actual):
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert actual[name].dtype == tensor.dtype, name
        assert actual[name].requires_grad == tensor.requires_grad, name
        assert torch.equal(actual[name], tensor), name


@pytest.mark.parametrize(
    ("dtype", "base_model_path"), [(torch.float32, "base"), (torch.bfloat16, "nvidia/GR00T-N1.7-3B")]
)
def test_finetune_loads_without_the_base_weights(tmp_path, monkeypatch, dtype, base_model_path):
    """The base model is a folder on a machine without network, or a snapshot of the Hub."""
    base, finetune = _save_finetune(tmp_path, dtype)
    monkeypatch.chdir(tmp_path)

    def download_without_network(repo_id, **kwargs):
        if repo_id != "nvidia/GR00T-N1.7-3B":
            raise LocalEntryNotFoundError(repo_id)
        assert "allow_patterns" not in kwargs
        return str(base)

    monkeypatch.setattr(groot_n1_7, "snapshot_download", download_without_network)

    def config():
        return GrootConfig.from_pretrained(finetune, cli_overrides=[f"--base_model_path={base_model_path}"])

    # With strict off, the checkpoint loads over the base weights.
    expected = GrootPolicy.from_pretrained(finetune, config=config(), strict=False)
    (base / "model.safetensors").unlink()
    random_state = torch.get_rng_state()

    # As lerobot-train and lerobot-eval load it.
    dataset = SimpleNamespace(features={}, stats={})
    policy = make_policy(config(), ds_meta=dataset, pretrained_path=finetune)

    _assert_same(_tensors(expected), _tensors(policy))
    assert policy._groot_model.config.to_dict() == expected._groot_model.config.to_dict()
    # The weights are not initialized before they are loaded.
    assert torch.equal(torch.get_rng_state(), random_state)


@pytest.mark.parametrize("missing", ["config.json", "processor_config.json"])
def test_base_without_a_config_file_needs_its_weights(tmp_path, caplog, missing):
    base, finetune = _save_finetune(tmp_path)
    (base / missing).unlink()
    (base / "model.safetensors").unlink()

    with pytest.raises(OSError, match="model.safetensors"):
        GrootPolicy.from_pretrained(finetune)
    assert f"There is no {base / missing}" in caplog.text


def test_subclass_with_its_own_constructor_and_model_needs_the_base_weights(tmp_path):
    class Subclass(GrootPolicy):
        def __init__(self, config):
            super().__init__(config)

        def _create_groot_model(self):
            return super()._create_groot_model()

    base, finetune = _save_finetune(tmp_path)
    Subclass.from_pretrained(finetune)
    (base / "model.safetensors").unlink()

    with pytest.raises(OSError, match="model.safetensors"):
        Subclass.from_pretrained(finetune)


def test_base_model_and_a_policy_built_on_it_have_its_weights(tmp_path):
    base = _save_base(tmp_path)
    base_model = GR00TN17.from_pretrained(str(base))
    # The folder of a PEFT adapter, for example.
    policy = GrootPolicy(_config(base, pretrained_path=tmp_path / "adapter"))
    # In shards, as NVIDIA's base model. A single file would be taken for a fine-tune.
    base_model.save_pretrained(tmp_path / "shards", max_shard_size="1MB")
    (tmp_path / "shards" / "processor_config.json").write_text("{}")
    base_policy = GrootPolicy.from_pretrained(tmp_path / "shards")

    for model in (base_model, policy._groot_model, base_policy._groot_model):
        weights = model.state_dict()
        for name, weight in load_file(base / "model.safetensors").items():
            assert torch.equal(weights[name], weight.to(weights[name].dtype)), name


@pytest.mark.parametrize("consent", [False, True])
def test_backbone_config_is_read_with_the_callers_consent_to_custom_code(tmp_path, monkeypatch, consent):
    _, finetune = _save_finetune(tmp_path)
    given = []
    read = groot_n1_7.AutoConfig.from_pretrained

    def record(*args, **kwargs):
        given.append(kwargs["trust_remote_code"])
        return read(*args, **kwargs)

    monkeypatch.setattr(groot_n1_7.AutoConfig, "from_pretrained", record)

    GrootPolicy.from_pretrained(finetune, trust_remote_code=consent)

    assert given == [consent]


def test_missing_weight_is_refused_or_with_strict_off_taken_from_the_base(tmp_path):
    base, finetune = _save_finetune(tmp_path)
    weights = load_file(finetune / "model.safetensors")
    missing = next(name for name in weights if "action_head" in name)
    del weights[missing]
    save_file(weights, finetune / "model.safetensors")

    with pytest.raises(RuntimeError, match=missing):
        GrootPolicy.from_pretrained(finetune)

    policy = GrootPolicy.from_pretrained(finetune, strict=False)
    base_weight = load_file(base / "model.safetensors")[missing.removeprefix("_groot_model.")]
    assert torch.equal(policy.state_dict()[missing], base_weight.to(torch.float32))
