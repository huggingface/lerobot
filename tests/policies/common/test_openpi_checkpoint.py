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

"""pi0, pi0.5 and pi0-FAST load a complete checkpoint without a random start of its weights."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from torch.multiprocessing.reductions import StorageWeakRef

pytest.importorskip("transformers")
pytest.importorskip("scipy")

import transformers  # noqa: E402

from lerobot.configs import policies  # noqa: E402
from lerobot.policies import pretrained  # noqa: E402
from lerobot.policies.common.export_utils import load_modules, parameters_on_meta  # noqa: E402
from lerobot.policies.fineart_vla.modeling_fineart_vla import FineARTVLAPolicy  # noqa: E402
from lerobot.policies.pi0 import PI0Policy, modeling_pi0  # noqa: E402
from lerobot.policies.pi0_fast import PI0FastPolicy, modeling_pi0_fast  # noqa: E402
from lerobot.policies.pi05 import PI05Policy, modeling_pi05  # noqa: E402

MODULES = {PI0Policy: modeling_pi0, PI05Policy: modeling_pi05, PI0FastPolicy: modeling_pi0_fast}
EMBED_TOKENS = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
LM_HEAD = "model.paligemma_with_expert.paligemma.lm_head.weight"
PROJECTOR = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight"
PROJECTOR_BIAS = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias"


class Tokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


@pytest.fixture(params=MODULES, ids=lambda policy_cls: policy_cls.name)
def policy_cls(request):
    return request.param


@pytest.fixture
def config(policy_cls, monkeypatch):
    """The config of a policy with a few million weights instead of billions."""
    module = MODULES.get(policy_cls, modeling_pi05)
    gemma = module.GemmaConfig(width=16, depth=1, mlp_dim=32, num_heads=1, num_kv_heads=1, head_dim=16)
    monkeypatch.setattr(module, "get_gemma_config", lambda variant: gemma)
    vision = {
        "model_type": "siglip_vision_model",
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "vision_use_head": False,
    }
    configs = {
        "paligemma": lambda: transformers.PaliGemmaConfig(vision_config=vision),
        "gemma": module.CONFIG_MAPPING["gemma"],
    }
    monkeypatch.setattr(module, "CONFIG_MAPPING", configs)
    if policy_cls is PI0FastPolicy:
        monkeypatch.setattr(module, "AutoProcessor", Tokenizer)
        monkeypatch.setattr(module, "AutoTokenizer", Tokenizer)
    return policy_cls.config_class(image_resolution=(28, 28), device="cpu", dtype=torch.bfloat16)


def save_openpi(policy, path, **changes):
    """Save the weights with other names that the loaders accept, and return what a policy gets from them.

    The names have no "model." in front, SigLIP's are from before transformers 5.6, pi0's time layers have the
    names of pi0.5's and the other way round, the token embeddings are only there as `lm_head`, and the policy
    does not know `old_statistics`. `changes` replaces weights, or leaves out those that are None.
    """
    weights = policy.state_dict()
    weights[EMBED_TOKENS] = weights[LM_HEAD]
    saved = {name: weight.float() for name, weight in weights.items() if name != EMBED_TOKENS}
    saved |= {"old_statistics": torch.ones(1)} | changes
    time_layers = ("action_time_mlp", "time_mlp")
    if isinstance(policy, PI05Policy):
        time_layers = time_layers[::-1]
    saved = {
        name.removeprefix("model.")
        .replace("vision_tower.", "vision_tower.vision_model.")
        .replace(*time_layers): weight
        for name, weight in saved.items()
        if weight is not None
    }
    save_file(saved, path / "model.safetensors")
    return weights


def save_lerobot(policy, path):
    """Save the weights as LeRobot does, here in several files, with `lm_head` in the last one."""
    policy._max_shard_size = 100_000
    policy.save_pretrained(path)
    index = path / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"][LM_HEAD]
    index.write_text(index.read_text().replace(file, "the_last.safetensors"))
    (path / file).rename(path / "the_last.safetensors")
    return policy.state_dict()


@pytest.mark.parametrize(
    ("save", "messages"),
    [(save_openpi, ["Unexpected key(s) when loading model: ['model.old_statistics']"]), (save_lerobot, [])],
)
def test_complete_checkpoint_loads_without_a_random_start(
    policy_cls, config, save, messages, tmp_path, caplog
):
    policy = policy_cls(config)
    weights = save(policy, tmp_path)
    random_state = torch.get_rng_state()

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    torch.testing.assert_close(loaded.state_dict(), weights, rtol=0, atol=0)
    torch.testing.assert_close(dict(loaded.named_buffers()), dict(policy.named_buffers()), rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), random_state)
    assert [record.message for record in caplog.records if "loading" in record.message] == messages


@pytest.mark.parametrize(
    ("policy_cls", "module"),
    [
        (PI0Policy, "paligemma.model.vision_tower"),
        (PI0Policy, "gemma_expert.model"),
        (PI05Policy, "paligemma.model.vision_tower"),
        (PI05Policy, "gemma_expert.model"),
        (PI0FastPolicy, "paligemma.model.language_model"),
    ],
)
def test_part_of_a_policy_with_frozen_modules_loads(policy_cls, config, module, tmp_path):
    config.freeze_vision_encoder = config.train_expert_only = True
    weights = save_openpi(policy_cls(config), tmp_path)
    config.device = None
    with parameters_on_meta():
        part = policy_cls(config)
    module = f"model.paligemma_with_expert.{module}"

    load_modules(part, load_file(tmp_path / "model.safetensors"), [module], "cpu")

    expected = {name: weight for name, weight in weights.items() if name.startswith(module)}
    torch.testing.assert_close(part.eval().state_dict(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("policy_cls", [PI05Policy, FineARTVLAPolicy])
def test_pi05_denoises_with_only_the_modules_of_that_step(policy_cls, config, tmp_path):
    policy = policy_cls(config)
    # FineART-VLA's conversion fills in the missing `lm_head`.
    save_openpi(policy, tmp_path, **{LM_HEAD: None, EMBED_TOKENS: policy.state_dict()[EMBED_TOKENS]})
    config.device = None
    with parameters_on_meta():
        part = policy_cls(config)
    modules = [
        "model.paligemma_with_expert.gemma_expert.model",
        "model.action_in_proj",
        "model.action_out_proj",
    ]
    noise, timestep = torch.randn(1, config.chunk_size, config.max_action_dim), torch.rand(1)
    inputs = torch.ones(1, 0, dtype=torch.bool), transformers.DynamicCache(), noise, timestep
    embed_suffix = policy.model.embed_suffix
    adarms_cond = embed_suffix(noise, timestep)[-1]
    # Subclasses can have an `embed_suffix` without `adarms_cond`.
    policy.model.embed_suffix = lambda noisy_actions, timestep: embed_suffix(noisy_actions, timestep)

    load_modules(part, load_file(tmp_path / "model.safetensors"), modules, "cpu")

    # The part has no time MLP, so it takes that one's output.
    assert torch.equal(
        part.model.denoise_step(*inputs, adarms_cond=adarms_cond), policy.model.denoise_step(*inputs)
    )


@pytest.mark.parametrize(
    "changes",
    [{PROJECTOR: None}, {PROJECTOR: torch.ones(2, 3), PROJECTOR_BIAS: None}],
    ids=["missing", "another_shape"],
)
def test_weight_the_checkpoint_does_not_fill_keeps_its_random_start(
    policy_cls, config, changes, tmp_path, caplog
):
    weights = save_openpi(policy_cls(config), tmp_path, **changes)
    torch.manual_seed(0)
    fresh = policy_cls(config).state_dict()
    torch.manual_seed(0)

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    expected = weights | {name: fresh[name] for name in changes}
    torch.testing.assert_close(loaded.state_dict(), expected, rtol=0, atol=0)
    assert all(name in caplog.text for name in changes)


@pytest.mark.parametrize("policy_cls", [PI0Policy])
def test_the_first_policy_is_gone_before_the_second_is_built(policy_cls, config, tmp_path, monkeypatch):
    save_openpi(policy_cls(config), tmp_path, **{PROJECTOR: None})
    earlier, init = [], policy_cls.__init__

    def init_alone(self, *args, **kwargs):
        assert all(weight.expired() for weight in earlier), "two policies in memory"
        init(self, *args, **kwargs)
        earlier.extend(StorageWeakRef(weight.untyped_storage()) for weight in self.parameters())
        model = self.model
        model.itself = lambda: model  # as a compiled model does

    monkeypatch.setattr(policy_cls, "__init__", init_alone)

    policy_cls.from_pretrained(tmp_path, config=config)

    assert earlier


@pytest.mark.parametrize("policy_cls", [PI05Policy])
def test_projection_of_past_states_starts_random_with_the_base_checkpoint(policy_cls, config, tmp_path):
    save_openpi(policy_cls(config), tmp_path)
    config = replace(config, use_proprioceptive_memory=True)
    torch.manual_seed(0)
    fresh = policy_cls(config).model.proprio_history_proj
    torch.manual_seed(0)

    loaded = policy_cls.from_pretrained(tmp_path, config=config).model.proprio_history_proj

    torch.testing.assert_close(loaded.state_dict(), fresh.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("changes", [{}, {PROJECTOR: torch.ones(2, 3)}], ids=["complete", "another_shape"])
def test_subclass_is_built_once_and_converts_the_checkpoint(policy_cls, config, changes, tmp_path, caplog):
    class Plugin(policy_cls):
        def __init__(self, config, bias):
            super().__init__(config)
            self.bias = bias
            self.helper = (torch.nn.Linear(4, 4).weight,)  # in no checkpoint

        def _convert_openpi_state_dict(self, state_dict):
            return super()._convert_openpi_state_dict(state_dict) | {PROJECTOR_BIAS: self.bias}

    bias = torch.ones_like(save_openpi(policy_cls(config), tmp_path, **changes)[PROJECTOR_BIAS])
    torch.manual_seed(0)
    fresh = Plugin(config, bias)
    random_state = torch.get_rng_state()
    torch.manual_seed(0)

    loaded = Plugin.from_pretrained(tmp_path, config=config, bias=bias)

    assert torch.equal(loaded.helper[0], fresh.helper[0])
    assert torch.equal(torch.get_rng_state(), random_state)
    assert torch.equal(loaded.state_dict()[PROJECTOR_BIAS], bias)
    assert (PROJECTOR in caplog.text) == bool(changes)


def random_buffer():
    torch.manual_seed(0)
    return torch.nn.init.normal_(torch.zeros(4))


def layer_of_another_thread():
    torch.manual_seed(0)
    with ThreadPoolExecutor(1) as thread:
        return thread.submit(torch.nn.Linear, 4, 4).result().weight


@pytest.mark.parametrize("build", [random_buffer, layer_of_another_thread])
@pytest.mark.parametrize("policy_cls", [PI0Policy])
def test_only_the_weights_of_the_policy_skip_their_random_start(
    policy_cls, config, build, tmp_path, monkeypatch
):
    policy_cls(config).save_pretrained(tmp_path)
    init, built = policy_cls.__init__, []

    def init_and_build(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append(build())

    monkeypatch.setattr(policy_cls, "__init__", init_and_build)

    policy_cls.from_pretrained(tmp_path, config=config)

    assert torch.equal(built[0], build())


def test_checkpoint_without_the_weights_raises(policy_cls, config, tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        policy_cls.from_pretrained(tmp_path, config=config)
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(SafetensorError):
        policy_cls.from_pretrained(tmp_path, config=config)
    save_file({"another_model": torch.ones(1)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="has no weights"):
        policy_cls.from_pretrained(tmp_path, config=config)


def test_download_options_reach_the_config_and_the_weights(policy_cls, config, tmp_path, monkeypatch):
    policy_cls(config).save_pretrained(tmp_path)
    options = {
        "force_download": True,
        "token": "secret",
        "cache_dir": "/cache",
        "local_files_only": True,
        "revision": "v1",
    }
    given = {}

    def hf_hub_download(repo_id, filename, **kwargs):
        given[filename] = {name: kwargs[name] for name in options}
        return str(tmp_path / filename)

    monkeypatch.setattr(policies, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(pretrained, "hf_hub_download", hf_hub_download)

    policy_cls.from_pretrained("someone/policy", **options)

    assert given == {"config.json": options, "model.safetensors": options}
