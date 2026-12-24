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

import json

import pytest
import torch
from huggingface_hub import constants as hub_constants
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies import pretrained
from lerobot.policies.groot import groot_n1_7
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.groot.groot_n1_7 import GR00TN17, GR00TN17Config
from lerobot.policies.groot.modeling_groot import GrootPolicy
from tests.utils import require_cuda

CHOSEN_MODULES = [
    "_groot_model.action_head",
    # The checkpoint holds this tied weight under the LM head's name.
    "_groot_model.backbone.model.model.language_model.embed_tokens",
]


def _save_base(path):
    from transformers import Qwen3VLConfig

    Qwen3VLConfig(
        dtype="bfloat16",
        tie_word_embeddings=True,
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "vocab_size": 64,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True},
            "tie_word_embeddings": True,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "deepstack_visual_indexes": [0],
            "num_position_embeddings": 16,
        },
    ).save_pretrained(path / "backbone")
    config = GR00TN17Config(
        model_name=str(path / "backbone"),
        select_layer=2,
        backbone_embedding_dim=32,
        hidden_size=32,
        input_embedding_dim=32,
        max_state_dim=7,
        max_action_dim=5,
        action_horizon=4,
        max_num_embodiments=4,
        use_alternate_vl_dit=False,
        vl_self_attention_cfg={"num_layers": 0},
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 16,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": 32,
            "interleave_self_attention": False,
        },
        load_bf16=True,
    )
    base = path / "base"
    # In bfloat16, as NVIDIA's base model.
    GR00TN17(config, load_backbone_weights=False).to(torch.bfloat16).save_pretrained(base)
    (base / "processor_config.json").write_text("{}")
    return base


def _save_finetune(path, dtype=torch.float32):
    base = _save_base(path)
    config = GrootConfig(
        base_model_path=str(base),
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
            "observation.images.cam": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(5,))},
        device="cpu",
        dtype=dtype,
        chunk_size=4,
        n_action_steps=4,
        # Not the base model's value.
        num_inference_timesteps=3,
    )
    policy = GrootPolicy(config)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(torch.randn_like(parameter), alpha=1e-3)
    policy.save_pretrained(path / "finetune")
    return base, path / "finetune"


def _edit_json(path, **values):
    path.write_text(json.dumps(json.loads(path.read_text()) | values))


def _tensors(module):
    return dict([*module.named_parameters(remove_duplicate=False), *module.named_buffers()])


def _assert_same(expected, actual):
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert actual[name].dtype == tensor.dtype, name
        assert actual[name].requires_grad == tensor.requires_grad, name
        assert torch.equal(actual[name], tensor), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_finetune_loads_without_the_base_weights(tmp_path, dtype):
    base, finetune = _save_finetune(tmp_path, dtype)
    # With strict off, the checkpoint loads over the base weights.
    expected = GrootPolicy.from_pretrained(finetune, strict=False)
    (base / "model.safetensors").unlink()
    random_state = torch.get_rng_state()

    policy = GrootPolicy.from_pretrained(finetune)

    _assert_same(_tensors(expected), _tensors(policy))
    assert policy._groot_model.config.num_inference_timesteps == 3
    # The weights are not initialized before they are loaded.
    assert torch.equal(torch.get_rng_state(), random_state)


def test_finetune_loads_offline_with_only_the_base_config_in_the_cache(tmp_path, monkeypatch):
    base, finetune = _save_finetune(tmp_path)
    expected = GrootPolicy.from_pretrained(finetune)
    _edit_json(finetune / "config.json", base_model_path="someone/base")
    commit = "0" * 40
    for repo, files in {"base": [base / "config.json"], "finetune": finetune.iterdir()}.items():
        folder = tmp_path / "cache" / f"models--someone--{repo}"
        (folder / "refs").mkdir(parents=True)
        (folder / "refs" / "main").write_text(commit)
        (folder / "snapshots" / commit).mkdir(parents=True)
        for file in files:
            (folder / "snapshots" / commit / file.name).write_bytes(file.read_bytes())
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    # It would download the weights too.
    monkeypatch.setattr(groot_n1_7, "snapshot_download", None)

    _assert_same(_tensors(expected), _tensors(GrootPolicy.from_pretrained("someone/finetune")))


def test_another_base_model_path_gives_that_models_settings(tmp_path):
    base, finetune = _save_finetune(tmp_path)
    other = base.rename(tmp_path / "other")
    _edit_json(other / "config.json", num_timestep_buckets=77)
    _edit_json(finetune / "config.json", base_model_path=str(other))

    policy = GrootPolicy.from_pretrained(finetune)

    assert policy._groot_model.config.num_timestep_buckets == 77


def test_base_repo_without_a_config_file_is_refused(tmp_path, monkeypatch):
    _, finetune = _save_finetune(tmp_path)
    _edit_json(finetune / "config.json", base_model_path="someone/base")
    # What Transformers gives for a repo that lacks the file.
    monkeypatch.setattr(GR00TN17Config, "get_config_dict", lambda *args, **kwargs: ({}, {}))

    with pytest.raises(OSError, match="someone/base has no config.json"):
        GrootPolicy.from_pretrained(finetune)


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


@pytest.mark.parametrize("missing", ["config.json", "processor_config.json"])
def test_base_folder_without_a_config_file_needs_its_weights(tmp_path, missing):
    base, finetune = _save_finetune(tmp_path)
    (base / missing).unlink()
    (base / "model.safetensors").unlink()

    # Rather than load with the default model settings or the default action horizon.
    with pytest.raises(OSError, match="no file named model.safetensors"):
        GrootPolicy.from_pretrained(finetune)


def test_weight_missing_from_the_checkpoint_is_the_base_models_when_not_strict(tmp_path):
    base, finetune = _save_finetune(tmp_path)
    weights = load_file(finetune / "model.safetensors")
    missing = next(name for name in weights if "action_head" in name)
    del weights[missing]
    save_file(weights, finetune / "model.safetensors")

    policy = GrootPolicy.from_pretrained(finetune, strict=False)

    base_weight = load_file(base / "model.safetensors")[missing.removeprefix("_groot_model.")]
    assert torch.equal(policy.state_dict()[missing], base_weight.to(torch.float32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chosen_modules_load_as_in_the_full_load(tmp_path, dtype):
    base, finetune = _save_finetune(tmp_path)
    (base / "model.safetensors").unlink()
    config = GrootConfig.from_pretrained(finetune)
    # Not always the dtype the checkpoint was saved in, as in an export to bfloat16.
    config.dtype = dtype
    full = GrootPolicy.from_pretrained(finetune, config=config)

    policy = GrootPolicy.load_checkpoint_modules(finetune, CHOSEN_MODULES, config=config)

    assert not policy.training
    for name in CHOSEN_MODULES:
        _assert_same(_tensors(full.get_submodule(name)), _tensors(policy.get_submodule(name)))
    # The rest has no weights, so code that reaches it fails instead of reading random ones.
    assert policy._groot_model.backbone.model.model.visual is None
    assert not any(parameter.is_meta for parameter in policy.parameters())


@require_cuda
def test_chosen_modules_are_on_the_configured_device(tmp_path):
    _, finetune = _save_finetune(tmp_path)
    config = GrootConfig.from_pretrained(finetune)
    config.device = "cuda"

    policy = GrootPolicy.load_checkpoint_modules(finetune, CHOSEN_MODULES, config=config)

    assert {tensor.device.type for tensor in _tensors(policy).values()} == {"cuda"}


def test_chosen_modules_take_the_download_options(tmp_path, monkeypatch):
    _, finetune = _save_finetune(tmp_path)
    options = {"cache_dir": tmp_path, "revision": "v1", "token": "hf_test"}
    downloads = []

    def download(**kwargs):
        downloads.append(kwargs)
        return str(finetune / "model.safetensors")

    monkeypatch.setattr(pretrained, "hf_hub_download", download)
    config = GrootConfig.from_pretrained(finetune)

    GrootPolicy.load_checkpoint_modules("someone/finetune", CHOSEN_MODULES, config=config, **options)

    assert downloads == [{"repo_id": "someone/finetune", "filename": "model.safetensors", **options}]


def test_chosen_modules_refuse_a_weight_the_policy_lacks(tmp_path):
    _, finetune = _save_finetune(tmp_path)
    weights = load_file(finetune / "model.safetensors")
    # Outside the listed modules, as from_pretrained refuses it too.
    weights["_groot_model.backbone.extra"] = torch.ones(2)
    save_file(weights, finetune / "model.safetensors")
    config = GrootConfig.from_pretrained(finetune)

    with pytest.raises(RuntimeError, match="holds _groot_model.backbone.extra, which the policy lacks"):
        GrootPolicy.load_checkpoint_modules(finetune, CHOSEN_MODULES, config=config)
