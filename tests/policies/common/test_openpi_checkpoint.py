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

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file
from torch.multiprocessing.reductions import StorageWeakRef

pytest.importorskip("transformers")
pytest.importorskip("scipy")

import transformers  # noqa: E402

from lerobot.configs import policies  # noqa: E402
from lerobot.policies import pretrained  # noqa: E402
from lerobot.policies.common.openpi_checkpoint import convert_openpi_state_dict  # noqa: E402
from lerobot.policies.pi0 import PI0Policy, modeling_pi0  # noqa: E402
from lerobot.policies.pi0_fast import PI0FastPolicy, modeling_pi0_fast  # noqa: E402
from lerobot.policies.pi05 import PI05Policy, modeling_pi05  # noqa: E402

MODULES = {PI0Policy: modeling_pi0, PI05Policy: modeling_pi05, PI0FastPolicy: modeling_pi0_fast}
EMBED_TOKENS = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
LM_HEAD = "model.paligemma_with_expert.paligemma.lm_head.weight"
PROJECTOR = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear"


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
    module = MODULES[policy_cls]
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
    """Save the weights as `lerobot/pi0_base` holds them, and return what a policy gets from them.

    The names have no "model." in front, SigLIP's are from before transformers 5.6, and the token embeddings are
    only there as `lm_head`. `changes` replaces weights, or leaves out those that are None.
    """
    weights = policy.state_dict()
    weights[EMBED_TOKENS] = weights[LM_HEAD]
    saved = {name: weight.float() for name, weight in weights.items() if name != EMBED_TOKENS} | changes
    saved = {
        name.removeprefix("model.").replace("vision_tower.", "vision_tower.vision_model."): weight
        for name, weight in saved.items()
        if weight is not None
    }
    save_file(saved, path / "model.safetensors")
    return weights


def save_lerobot(policy, path):
    """Save the weights as LeRobot does, here in several files."""
    policy._max_shard_size = 100_000
    policy.save_pretrained(path)
    assert len(list(path.glob("*.safetensors"))) > 1
    return policy.state_dict()


@pytest.mark.parametrize("save", [save_openpi, save_lerobot])
def test_complete_checkpoint_loads_without_a_random_start(policy_cls, config, save, tmp_path):
    policy = policy_cls(config)
    weights = save(policy, tmp_path)
    random_state = torch.get_rng_state()

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    torch.testing.assert_close(loaded.state_dict(), weights, rtol=0, atol=0)
    torch.testing.assert_close(dict(loaded.named_buffers()), dict(policy.named_buffers()), rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), random_state)


def test_saved_token_embeddings_win_over_lm_head(policy_cls, config):
    embed_tokens, lm_head = torch.zeros(1), torch.ones(1)

    converted = convert_openpi_state_dict(policy_cls(config), {EMBED_TOKENS: embed_tokens, LM_HEAD: lm_head})

    assert converted == {EMBED_TOKENS: embed_tokens, LM_HEAD: lm_head}


def test_weights_the_checkpoint_does_not_fill_keep_their_random_start(
    policy_cls, config, tmp_path, caplog, monkeypatch
):
    changes = {f"{PROJECTOR}.bias": None, f"{PROJECTOR}.weight": torch.ones(2, 3)}
    weights = save_openpi(policy_cls(config), tmp_path, **changes, old_statistics=torch.ones(1))
    torch.manual_seed(0)
    fresh = policy_cls(config).state_dict()
    torch.manual_seed(0)
    earlier, init = [], policy_cls.__init__

    def init_alone(self, *args, **kwargs):
        assert all(weight.expired() for weight in earlier), "two policies in memory"
        init(self, *args, **kwargs)
        earlier.extend(StorageWeakRef(weight.untyped_storage()) for weight in self.parameters())
        model = self.model
        model.itself = lambda: model  # as a compiled model does

    monkeypatch.setattr(policy_cls, "__init__", init_alone)

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    expected = weights | {name: fresh[name] for name in changes}
    torch.testing.assert_close(loaded.state_dict(), expected, rtol=0, atol=0)
    assert [record.getMessage() for record in caplog.records if "when loading model" in record.message] == [
        "Key(s) with another shape (checkpoint, policy) when loading model: "
        f"{{'{PROJECTOR}.weight': ((2, 3), {tuple(fresh[f'{PROJECTOR}.weight'].shape)})}}",
        f"Missing key(s) when loading model: ['{PROJECTOR}.bias']",
        "Unexpected key(s) when loading model: ['model.old_statistics']",
    ]


@pytest.mark.parametrize("policy_cls", [PI05Policy])
def test_pi05_starts_its_memory_projection_at_random(policy_cls, config, tmp_path):
    save_openpi(policy_cls(config), tmp_path)
    config.use_proprioceptive_memory = True
    torch.manual_seed(0)
    fresh = policy_cls(config).model.proprio_history_proj
    torch.manual_seed(0)

    loaded = policy_cls.from_pretrained(tmp_path, config=config).model.proprio_history_proj

    assert torch.equal(loaded.weight, fresh.weight) and torch.equal(loaded.bias, fresh.bias)


@pytest.mark.parametrize("policy_cls", [PI0Policy])
def test_two_threads_do_not_build_at_the_same_time(policy_cls, config, tmp_path, monkeypatch):
    # Each load builds twice, because of the missing weight.
    save_openpi(policy_cls(config), tmp_path, **{f"{PROJECTOR}.bias": None})
    building, init, zeros = threading.Lock(), policy_cls.__init__, torch.nn.init.zeros_

    def init_alone(self, *args, **kwargs):
        assert building.acquire(blocking=False), "two builds at the same time"
        time.sleep(0.1)
        init(self, *args, **kwargs)
        building.release()

    monkeypatch.setattr(policy_cls, "__init__", init_alone)

    with ThreadPoolExecutor(2) as threads:
        list(threads.map(lambda _: policy_cls.from_pretrained(tmp_path, config=config), range(2)))
    assert torch.nn.init.zeros_ is zeros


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
