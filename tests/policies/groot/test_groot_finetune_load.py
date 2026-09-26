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
from huggingface_hub import constants as hub_constants
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies import make_policy
from lerobot.policies.groot import groot_n1_7
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.groot.groot_n1_7 import GR00T_N1_7_DEFAULTS, GR00TN17, GR00TN17Config
from lerobot.policies.groot.modeling_groot import GrootPolicy

DATASET = SimpleNamespace(features={}, stats={})


def _save_base(path, **kwargs):
    from transformers import Qwen3VLConfig

    Qwen3VLConfig(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "vocab_size": 64,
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
    small = {"num_layers": 1, "num_attention_heads": 2, "attention_head_dim": 16}
    config = GR00TN17Config(
        model_name=str(path / "backbone"),
        select_layer=1,
        backbone_embedding_dim=32,
        hidden_size=32,
        input_embedding_dim=32,
        diffusion_model_cfg=GR00T_N1_7_DEFAULTS["diffusion_model_cfg"] | small | {"output_dim": 32},
        vl_self_attention_cfg=GR00T_N1_7_DEFAULTS["vl_self_attention_cfg"] | small,
        # On in NVIDIA's base model too. The policy's config turns the last 2 off.
        load_bf16=True,
        tune_llm=True,
        tune_visual=True,
        # Not the default.
        num_timestep_buckets=77,
    )
    base = path / "base"
    # In bfloat16, as NVIDIA's base model.
    GR00TN17(config, load_backbone_weights=False).to(torch.bfloat16).save_pretrained(base, **kwargs)
    return base


def _config(base, **kwargs):
    camera = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32))
    return GrootConfig(
        base_model_path=str(base), input_features={"observation.images.cam": camera}, device="cpu", **kwargs
    )


def _save_finetune(path, dtype=torch.float32):
    base = _save_base(path)
    # Not the base model's number of denoising steps.
    policy = GrootPolicy(_config(base, dtype=dtype, num_inference_timesteps=3))
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(torch.randn_like(parameter), alpha=1e-3)
    policy.save_pretrained(path / "finetune")
    return base, path / "finetune"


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
    assert policy._groot_model.config.num_timestep_buckets == 77
    # The weights are not initialized before they are loaded.
    assert torch.equal(torch.get_rng_state(), random_state)


def test_finetune_loads_offline_with_only_the_base_config_in_the_cache(tmp_path, monkeypatch):
    base, finetune = _save_finetune(tmp_path)
    expected = GrootPolicy.from_pretrained(finetune)
    expected.config.base_model_path = "someone/base"
    expected.config.save_pretrained(finetune)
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
    monkeypatch.setattr(
        groot_n1_7, "snapshot_download", lambda *args, **kwargs: pytest.fail("This fetches the weights too.")
    )

    _assert_same(_tensors(expected), _tensors(GrootPolicy.from_pretrained("someone/finetune")))


def test_sharded_resume_builds_the_policy_without_the_base_weights(tmp_path, request):
    base = _save_base(tmp_path)
    (base / "model.safetensors").unlink()
    # Unwritten memory is filled with NaN then.
    torch.use_deterministic_algorithms(True)
    request.addfinalizer(lambda: torch.use_deterministic_algorithms(False))

    policy = make_policy(_config(base), ds_meta=DATASET, defer_weight_load=True, pretrained_path="checkpoint")

    # The run starts its EMA from these weights, before it loads the checkpoint.
    assert all(parameter.isfinite().all() for parameter in policy.parameters())


@pytest.mark.parametrize("peft", [False, True])
def test_new_policy_starts_from_the_base_weights(tmp_path, peft):
    # In several files, as NVIDIA's.
    base = _save_base(tmp_path, max_shard_size="100KB")

    # PEFT needs the base model in `pretrained_path` too.
    policy = make_policy(_config(base, pretrained_path=base if peft else None), ds_meta=DATASET)

    weights = policy._groot_model.state_dict()
    for file in base.glob("*.safetensors"):
        for name, weight in load_file(file).items():
            assert torch.equal(weights[name], weight.to(torch.float32)), name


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


@pytest.mark.parametrize("other_model", [False, True])
def test_base_folder_without_a_groot_config_is_refused(tmp_path, other_model):
    base, finetune = _save_finetune(tmp_path)
    (base / "config.json").unlink()
    if other_model:
        (tmp_path / "backbone" / "config.json").rename(base / "config.json")

    # Rather than load with the default model settings.
    with pytest.raises(OSError, match="has no GR00T N1.7 `config.json`"):
        GrootPolicy.from_pretrained(finetune)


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
