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

"""Native FineART-VLA restoration must match ordinary construction and remain trainable."""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers")

from transformers import PaliGemmaConfig, PreTrainedModel  # noqa: E402
from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer  # noqa: E402
from transformers.monkey_patching import (  # noqa: E402
    clear_patch_mapping,
    get_patch_mapping,
    register_patch_mapping,
)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.common.checkpoint import building_on_meta  # noqa: E402
from lerobot.policies.fineart_vla.configuration_fineart_vla import FineARTVLAConfig  # noqa: E402
from lerobot.policies.fineart_vla.modeling_fineart_vla import FineARTVLAPolicy  # noqa: E402
from lerobot.policies.pi05 import modeling_pi05  # noqa: E402
from lerobot.utils.constants import ACTION_CODE_TOKEN_MASK, ACTION_TOKEN_MASK, ACTION_TOKENS  # noqa: E402
from tests.utils import DEVICE  # noqa: E402


@pytest.fixture(params=[torch.float32, torch.bfloat16])
def config(request, monkeypatch):
    module = modeling_pi05
    tiny = module.GemmaConfig(width=16, depth=1, mlp_dim=32, num_heads=8, num_kv_heads=1, head_dim=2)
    monkeypatch.setattr(module, "get_gemma_config", lambda _: tiny)
    original_configs = module.CONFIG_MAPPING
    original_paligemma = module.PaliGemmaForConditionalGenerationWithPiGemma

    def gemma(**kwargs):
        return original_configs["gemma"](**(kwargs | {"vocab_size": 128}))

    def paligemma(config):
        config.text_config.vocab_size = 128
        config.vision_config.projection_dim = 16
        return original_paligemma(config)

    monkeypatch.setattr(
        module,
        "CONFIG_MAPPING",
        {
            "paligemma": lambda: PaliGemmaConfig(
                vision_config={
                    "hidden_size": 16,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "vision_use_head": False,
                }
            ),
            "gemma": gemma,
        },
    )
    monkeypatch.setattr(module, "PaliGemmaForConditionalGenerationWithPiGemma", paligemma)
    device = torch.device(DEVICE)
    if device.type not in ("cpu", "cuda"):
        device = torch.device("cpu")
    result = FineARTVLAConfig(
        device=str(device),
        dtype=request.param,
        image_resolution=(28, 28),
        max_state_dim=8,
        max_action_dim=8,
        chunk_size=4,
        n_action_steps=4,
        num_inference_steps=2,
        enable_fast_action_loss=False,
        flow_num_repeats=3,
    )
    result.input_features = {
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    result.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
    return result


@pytest.fixture
def checkpoint(config, tmp_path):
    torch.manual_seed(11)
    original = FineARTVLAPolicy(deepcopy(config))
    original.save_pretrained(tmp_path)
    return tmp_path, original


def restore(config, path, *, regular=False, **kwargs):
    class RegularFineART(FineARTVLAPolicy):
        pass

    # Subclasses don't inherit permission to use the empty constructor.
    cls = RegularFineART if regular else FineARTVLAPolicy
    torch.manual_seed(17)
    return cls.from_pretrained(path, config=deepcopy(config), local_files_only=True, **kwargs)


def assert_same_state(left, right):
    for method in ("named_parameters", "named_buffers"):
        actual, expected = dict(getattr(left, method)()), dict(getattr(right, method)())
        assert actual.keys() == expected.keys()
        for name, tensor in actual.items():
            assert not tensor.is_meta
            assert (
                tensor.dtype == expected[name].dtype and tensor.requires_grad == expected[name].requires_grad
            )
            assert tensor.device == expected[name].device and torch.equal(tensor, expected[name]), name


def batch(device):
    rng = torch.Generator().manual_seed(23)
    result = {
        "observation.images.base_0_rgb": torch.rand(1, 3, 28, 28, generator=rng),
        "observation.state": torch.randn(1, 8, generator=rng),
        "observation.language.tokens": torch.randint(0, 128, (1, 8), generator=rng),
        "observation.language.attention_mask": torch.ones(1, 8, dtype=torch.bool),
        "action": torch.randn(1, 4, 8, generator=rng),
        ACTION_TOKENS: torch.arange(1, 7).unsqueeze(0),
        ACTION_TOKEN_MASK: torch.ones(1, 6, dtype=torch.bool),
    }
    return {name: value.to(device) for name, value in result.items()}


def test_complete_restore_matches_regular(config, checkpoint, monkeypatch):
    path, original = checkpoint
    builds = []
    constructor = FineARTVLAPolicy.__init__

    def record(self, *args, **kwargs):
        constructor(self, *args, **kwargs)
        builds.append(next(self.parameters()).device.type)

    def reject_global_dtype_change(*args):
        pytest.fail("Empty checkpoint construction changed the process default dtype")

    monkeypatch.setattr(FineARTVLAPolicy, "__init__", record)
    hooks = torch.nn.modules.module._global_parameter_registration_hooks
    before = dict(hooks)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "set_default_dtype", reject_global_dtype_change)
        actual = restore(config, path)
    assert builds == ["meta"]
    assert dict(hooks) == before
    assert not actual.training
    backbone = actual.model.paligemma_with_expert
    backbone.paligemma.initialize_weights()
    backbone.gemma_expert.initialize_weights()
    expected = restore(config, path, regular=True)
    assert_same_state(actual, expected)
    assert_same_state(actual, original)
    for (name, left), (expected_name, right) in zip(
        actual.model.named_modules(), expected.model.named_modules(), strict=True
    ):
        assert name == expected_name
        assert (type(left).__module__, type(left).__qualname__) == (
            type(right).__module__,
            type(right).__qualname__,
        ), name
        if isinstance(left, PreTrainedModel):
            assert left.config.to_dict() == right.config.to_dict(), name
            for key in ("text_config_dtype", "all_tied_weights_keys", "_tp_plan", "_pp_plan", "_fsdp_plan"):
                assert getattr(left, key, None) == getattr(right, key, None), (name, key)
    paligemma = backbone.paligemma
    assert (
        paligemma.lm_head.weight.data_ptr() != paligemma.model.language_model.embed_tokens.weight.data_ptr()
    )
    noise = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(29)).to(config.device)
    assert torch.equal(
        actual.predict_action_chunk(batch(config.device), noise=noise),
        expected.predict_action_chunk(batch(config.device), noise=noise),
    )


@pytest.mark.parametrize("flow", [False, True])
def test_joint_text_fast_and_flow_training(config, tmp_path, flow):
    config.enable_fast_action_loss = True
    config.flow_loss_weight = float(flow)
    FineARTVLAPolicy(deepcopy(config)).save_pretrained(tmp_path)
    actual = restore(config, tmp_path)
    expected = restore(config, tmp_path, regular=True)
    data = batch(config.device)
    data["text_labels"] = data["observation.language.tokens"].clone()
    data["text_labels"][:, :4] = -100
    data[ACTION_CODE_TOKEN_MASK] = data[ACTION_TOKEN_MASK].clone()
    data["predict_actions"] = torch.tensor([True], device=config.device)
    losses = []
    for model in (actual, expected):
        model.train()
        optimizer = torch.optim.AdamW(model.get_optim_params(), lr=1e-4)
        torch.manual_seed(37)
        loss, metrics = model.forward(data)
        assert torch.isfinite(loss)
        assert {"text_loss", "fast_action_loss"} <= metrics.keys()
        assert ("flow_loss" in metrics) is flow
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    assert torch.equal(*losses)
    assert_same_state(actual, expected)
    actual.save_pretrained(tmp_path / "resaved")
    assert_same_state(restore(config, tmp_path / "resaved"), actual)


def test_partial_and_unexpected_keys_keep_native_semantics(config, checkpoint):
    path, _ = checkpoint
    file = path / "model.safetensors"
    state = load_file(file)
    missing = "model.time_mlp_in.weight"
    removed = state.pop(missing)
    save_file(state, file)
    with pytest.raises(RuntimeError, match="time_mlp_in.weight"):
        restore(config, path)
    assert_same_state(restore(config, path, strict=False), restore(config, path, strict=False, regular=True))
    state[missing] = removed
    state["model.unexpected.weight"] = torch.ones(1)
    save_file(state, file)
    with pytest.raises(RuntimeError, match="unexpected.weight"):
        restore(config, path)
    assert_same_state(restore(config, path, strict=False), restore(config, path, strict=False, regular=True))


@pytest.mark.parametrize("malformed", [False, True])
def test_concurrent_restores(config, checkpoint, monkeypatch, malformed):
    path, original = checkpoint
    other = path
    if malformed:
        other = path / "corrupt"
        other.mkdir()
        (other / "model.safetensors").write_bytes(b"invalid safetensors")
    barrier = Barrier(2, timeout=30)
    constructor = FineARTVLAPolicy.__init__
    default_dtype = torch.get_default_dtype()
    init_weights = PreTrainedModel.init_weights

    def build(self, *args, **kwargs):
        assert building_on_meta()
        barrier.wait()
        assert PreTrainedModel.init_weights is init_weights
        constructor(self, *args, **kwargs)

    monkeypatch.setattr(FineARTVLAPolicy, "__init__", build)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(FineARTVLAPolicy.from_pretrained, other, config=deepcopy(config))
        second = pool.submit(FineARTVLAPolicy.from_pretrained, path, config=deepcopy(config))
        if malformed:
            with pytest.raises(SafetensorError):
                first.result()
        else:
            assert_same_state(first.result(), original)
            with torch.no_grad():
                next(first.result().parameters()).add_(1)
        assert_same_state(second.result(), original)
    assert torch.get_default_dtype() == default_dtype
    assert PreTrainedModel.init_weights is init_weights
    assert not building_on_meta()


@pytest.mark.parametrize("layout", ["openpi", "sharded"])
def test_non_native_or_sharded_weights_keep_regular_loader(config, checkpoint, monkeypatch, layout):
    path, _ = checkpoint
    file = path / "model.safetensors"
    state = load_file(file)
    if layout == "openpi":
        save_file({name.removeprefix("model."): value for name, value in state.items()}, file)
    else:
        file.unlink()
        weight_map = {}
        names = list(state)
        for i in range(2):
            filename = f"model-{i}.safetensors"
            selected = {name: state[name] for name in names[i::2]}
            save_file(selected, path / filename)
            weight_map.update(dict.fromkeys(selected, filename))
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    builds = []
    constructor = FineARTVLAPolicy.__init__

    def record(self, *args, **kwargs):
        builds.append(building_on_meta())
        constructor(self, *args, **kwargs)

    monkeypatch.setattr(FineARTVLAPolicy, "__init__", record)
    actual = restore(config, path, strict=layout == "sharded")
    assert builds == ([True, False] if layout == "openpi" else [False])
    assert_same_state(actual, restore(config, path, strict=layout == "sharded", regular=True))


def test_patched_transformers_fall_back_to_regular_constructor(config, monkeypatch, tmp_path):
    class CustomSiglipEncoderLayer(SiglipEncoderLayer):
        pass

    original_mapping = get_patch_mapping()
    register_patch_mapping({"SiglipEncoderLayer": CustomSiglipEncoderLayer}, overwrite=True)
    try:
        original = FineARTVLAPolicy(deepcopy(config))
        original.save_pretrained(tmp_path)
        restored = restore(config, tmp_path)
        encoder = restored.model.paligemma_with_expert.paligemma.model.vision_tower.encoder
        assert type(encoder.layers[0]) is CustomSiglipEncoderLayer
        assert_same_state(restored, original)
    finally:
        clear_patch_mapping()
        register_patch_mapping(original_mapping)


def test_liger_patches_only_during_regular_construction(config, checkpoint, monkeypatch):
    path, _ = checkpoint
    config.use_liger_kernels = True
    builds = []
    monkeypatch.setattr(
        "lerobot.policies.fineart_vla.modeling_fineart_vla._enable_hf_kernels",
        lambda: builds.append(building_on_meta()),
    )
    assert not restore(config, path).training
    assert builds == [False]


def test_previously_enabled_liger_keeps_regular_loader(config, checkpoint, monkeypatch):
    path, original = checkpoint
    assert not config.use_liger_kernels
    monkeypatch.setattr("lerobot.policies.fineart_vla.modeling_fineart_vla._HF_KERNELS_ENABLED", True)

    def unexpected_meta_restore(self):
        pytest.fail("Liger patches remain active after the first policy enables them")

    monkeypatch.setattr(FineARTVLAPolicy, "_materialize_meta_buffers", unexpected_meta_restore)
    assert_same_state(restore(config, path), original)


def test_unsupported_buffer_layout_uses_regular_loader(config, checkpoint, monkeypatch):
    path, original = checkpoint

    def unsupported(self):
        raise NotImplementedError("unknown configuration buffer")

    monkeypatch.setattr(FineARTVLAPolicy, "_materialize_meta_buffers", unsupported)
    assert_same_state(restore(config, path), original)
