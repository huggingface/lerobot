"""Inference-only routed expert loading, including LeRobot safetensors layouts."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lerobot.policies.praxis.modeling_praxis import PraxisPolicy
from lerobot.policies.praxis.praxis_core.layers import MoEFeedForward
from lerobot.policies.praxis.praxis_core.quantization import loading
from lerobot.policies.praxis.praxis_core.quantization.nvfp4 import NVFP4RoutedExperts

from .tiny_model import (
    FakeAutoencoder,
    FakeTextEncoder,
    fake_observation,
    randomize_,
    tiny_lerobot_config,
)


def make_checkpoint() -> PraxisPolicy:
    config = tiny_lerobot_config()
    backbone = config.model_config["backbone"]
    backbone["dim"] = 128
    backbone["attention"]["head_dim"] = 32
    backbone["decoder"]["modulation_dim"] = 128
    backbone["moe"]["expert_hidden"] = 128
    config.model_config["action_expert"]["trunk_dim"] = 128
    policy = PraxisPolicy(config)
    randomize_(policy.model, seed=42)
    return policy.eval()


@pytest.mark.parametrize("layout", ["converted", "sharded"])
def test_load_packed_banks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str) -> None:
    pytest.importorskip("torchao")
    source = make_checkpoint()
    checkpoint = tmp_path / "checkpoint"
    if layout == "converted":
        checkpoint.mkdir()
        save_file(source.model.state_dict(), str(checkpoint / "model.safetensors"))
    else:
        monkeypatch.setattr(PraxisPolicy, "_max_shard_size", 200_000)
        source.save_pretrained(checkpoint)
        assert len(list(checkpoint.glob("model-*-of-*.safetensors"))) > 1
    config = deepcopy(source.config)
    config.routed_precision = "nvfp4"
    cache = tmp_path / "packed"
    config.nvfp4_cache = str(cache)
    # Exercise the public checkpoint loader while keeping the packed buffers on CPU.
    monkeypatch.setattr(loading, "check_nvfp4_device", lambda device: None)
    packed = PraxisPolicy.from_pretrained(checkpoint, config=config, load_frozen_parts=False)
    for name, value in source.state_dict().items():
        if ".routed." not in name:
            assert torch.equal(value, packed.state_dict()[name]), name
    for layer in packed.model.modules():
        if isinstance(layer, MoEFeedForward):
            assert isinstance(layer.routed, NVFP4RoutedExperts)
            assert not list(layer.routed.parameters())
    assert list(cache.glob("*.pt"))
    with pytest.raises(RuntimeError, match="inference only"):
        packed.train()

    def unexpected_pack(*_):
        pytest.fail("Loading the same source should reuse the packed cache")

    monkeypatch.setattr(loading, "pack_routed_experts", unexpected_pack)
    cached = PraxisPolicy.from_pretrained(checkpoint, config=config, load_frozen_parts=False)
    for name, value in packed.state_dict().items():
        assert torch.equal(value, cached.state_dict()[name]), name


def test_nvfp4_device_checked_before_resolving_weights(tmp_path: Path) -> None:
    config = tiny_lerobot_config(routed_precision="nvfp4")
    with pytest.raises(RuntimeError, match="requires an SM100, SM103, SM110 or SM120 CUDA GPU"):
        PraxisPolicy.from_pretrained(tmp_path, config=config, load_frozen_parts=False)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (11, 0), (12, 0)),
    reason="requires SM100, SM103, SM110 or SM120 CUDA",
)
def test_cuda_nvfp4_predicts_action_chunk(tmp_path: Path) -> None:
    package = "quack" if torch.cuda.get_device_capability() == (11, 0) else "flashinfer"
    pytest.importorskip(package)
    pytest.importorskip("torchao")
    source = make_checkpoint()
    save_file(source.model.state_dict(), str(tmp_path / "model.safetensors"))
    config = deepcopy(source.config)
    config.device = "cuda"
    config.routed_precision = "nvfp4"
    config.cfg_video_scale = 1.0
    config.num_steps = 1
    config.return_prediction = True
    packed = PraxisPolicy.from_pretrained(tmp_path, config=config, load_frozen_parts=False)
    packed.vae, packed.text_encoder = FakeAutoencoder(), FakeTextEncoder()
    packed.vae.scale = packed.vae.scale.cuda()
    action = packed.predict_action_chunk(fake_observation(0))
    assert action.shape[1] == config.n_action_steps
    assert action.isfinite().all()
