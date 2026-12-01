# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_policy
from lerobot.policies.motubrain2.configuration_motubrain2 import Motubrain2Config
from lerobot.policies.motubrain2.export import export_bundle
from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy
from lerobot.policies.motubrain2.transformer import Motubrain2Transformer


@pytest.mark.parametrize("with_mxfp8", [False, True])
def test_old_bundle_defaults_to_standard_weights(tiny_bundle, with_mxfp8):
    metadata = tiny_bundle / "config.json"
    config = json.loads(metadata.read_text())
    config.pop("mxfp8", None)
    metadata.write_text(json.dumps(config))
    if with_mxfp8:
        (tiny_bundle / "mxfp8").mkdir()
        # Touching a corrupt optional artifact must not affect the default load.
        (tiny_bundle / "mxfp8" / "model-mxfp8.safetensors").touch()
    policy = Motubrain2Policy.from_pretrained(tiny_bundle, device="cpu")
    assert policy.config.mxfp8 is False
    expected = load_file(tiny_bundle / "model.safetensors")["action_output.output.weight"]
    torch.testing.assert_close(policy.dit.action_output.output.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize("entrypoint", ["from_pretrained", "factory", "native_bundle"])
def test_explicit_mxfp8_requires_quantized_file(tiny_bundle, entrypoint):
    with pytest.raises(FileNotFoundError, match=r"model-mxfp8\.safetensors"):
        if entrypoint == "from_pretrained":
            Motubrain2Policy.from_pretrained(tiny_bundle, device="cpu", mxfp8=True)
        elif entrypoint == "factory":
            cfg = PreTrainedConfig.from_pretrained(tiny_bundle, cli_overrides=["--mxfp8=true"])
            make_policy(cfg, env_cfg=SimpleNamespace(features={}, features_map={}))
        else:
            Motubrain2Policy(Motubrain2Config(native_bundle=str(tiny_bundle), device="cpu", mxfp8=True))


def test_quantized_only_bundle_requires_explicit_opt_in(tiny_bundle):
    (tiny_bundle / "mxfp8").mkdir()
    (tiny_bundle / "mxfp8" / "model-mxfp8.safetensors").touch()
    (tiny_bundle / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors"):
        Motubrain2Policy.from_pretrained(tiny_bundle, device="cpu")


@pytest.mark.parametrize("matching_architecture", [True, False])
def test_factory_preserves_native_quantized_storage(tiny_bundle, monkeypatch, matching_architecture):
    native = pytest.importorskip("motubrain2.inference.mxfp8_bundle")
    cfg = PreTrainedConfig.from_pretrained(tiny_bundle, cli_overrides=["--mxfp8=true"])
    cfg.architecture.update(hidden_size=128, hidden_size_per_attention_head=128)
    cfg.dtype = torch.bfloat16
    directory = tiny_bundle / "mxfp8"
    directory.mkdir()
    (directory / "model-mxfp8.safetensors").touch()
    (tiny_bundle / "model.safetensors").unlink()
    (directory / "sampling.json").write_text(
        json.dumps({"solver": "euler", "steps": 2, "action_shift": 1, "video_shift": 6})
    )
    # Exercise the adapter on CPU with the actual native Linear and its packed scale.
    trunk = Motubrain2Transformer(cfg.architecture).to(dtype=cfg.dtype)
    name = "blocks.0.streams.0.qkv"
    weight = trunk.get_submodule(name).weight
    layer = native.MXFP8Linear.from_canonical(weight.shape[1], weight.shape[0], device="cpu")
    layer.qweight.copy_(weight.detach())
    layer.scale.fill_(127)
    layer.pack_canonical_scale()
    trunk.set_submodule(name, layer)

    def load_bundle(path, *, device):
        assert path == directory and device == "cpu"
        return trunk

    if not matching_architecture:
        trunk.config.ffn_activation = "reglu"
        trunk.config.zero_condition_time = True
    monkeypatch.setattr(native, "load_bundle", load_bundle)
    env = SimpleNamespace(features=cfg.input_features | cfg.output_features, features_map={})
    if not matching_architecture:
        with pytest.raises(ValueError, match="Re-export the native checkpoint"):
            make_policy(cfg, env_cfg=env)
        return
    expected = {key: value.view(torch.uint8).clone() for key, value in layer.named_buffers()}
    policy = make_policy(cfg, env_cfg=env)
    policy.to(dtype=torch.bfloat16)
    restored = policy.dit.get_submodule(name)
    assert restored.qweight.dtype == torch.float8_e4m3fn
    assert restored._packed_scale.dtype == torch.float8_e8m0fnu
    for key, value in restored.named_buffers():
        assert torch.equal(value.view(torch.uint8), expected[key])
    torch.testing.assert_close(policy.dit.action_output.output.weight, trunk.action_output.output.weight)


@pytest.mark.parametrize("include_standard", [False, True])
def test_export_preserves_native_bundle_files(tiny_bundle, tmp_path, include_standard):
    release = tmp_path / "release"
    release.mkdir()
    # Packaging transports the native files byte-for-byte; the native loader validates them on use.
    checkpoint = release / "model-mxfp8.safetensors"
    checkpoint.write_bytes(b"quantized test artifact")
    (release / "config.json").write_text('{"width": 128}')
    (release / "sampling.json").write_text('{"solver": "euler", "steps": 2}')
    standard = (tiny_bundle / "model.safetensors").read_bytes()
    manifest = release / "manifest.json"
    manifest.write_text(json.dumps({"source_model_sha256": hashlib.sha256(standard).hexdigest()}))
    if include_standard:
        checkpoint = release / "model.safetensors"
        checkpoint.write_bytes(standard)
    assets = tiny_bundle / "assets"
    for encoder in ("wan2.2/vae", "t5_gemma_model_9b"):
        (assets / encoder).mkdir(parents=True)
        (assets / encoder / "config.json").write_text("{}")
    output = tmp_path / "exported"
    export_bundle(
        output, checkpoint=checkpoint, assets=assets, policy_config=tiny_bundle / "config.json", mxfp8=True
    )
    assert (output / "model.safetensors").is_file() == include_standard
    exported = output / "mxfp8"
    assert {path.name for path in exported.iterdir()} == {
        "model-mxfp8.safetensors",
        "manifest.json",
        "config.json",
        "sampling.json",
    }
    for path in exported.iterdir():
        assert path.read_bytes() == (release / path.name).read_bytes()
    assert PreTrainedConfig.from_pretrained(output).mxfp8 is False
    if include_standard:
        manifest.write_text(json.dumps({"source_model_sha256": "0" * 64}))
        mixed = tmp_path / "mixed-revisions"
        with pytest.raises(ValueError, match="source checkpoint"):
            export_bundle(
                mixed,
                checkpoint=checkpoint,
                assets=assets,
                policy_config=tiny_bundle / "config.json",
                mxfp8=True,
            )
        assert not mixed.exists()
