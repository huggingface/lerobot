# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from lerobot.policies.motubrain2.convert_checkpoint import checkpoint_key_map, convert_checkpoint, main


def test_legacy_and_public_names():
    expected = {
        "patch_embed.0.weight": "video_input.0.weight",
        "patch_embed.1.weight": "video_input.1.weight",
        "a_embed.0.bias": "action_input.0.bias",
        "a_embed.1.weight": "action_input.1.weight",
        "c_embed.y_proj.bias": "text_input.bias",
        "c_embed.y_embedding": "null_text",
        "view_embed.weight": "views.weight",
        "timestep_embed.linear1.weight": "time_mlp.0.weight",
        "timestep_embed.linear2.bias": "time_mlp.2.bias",
        "final_layer.a_adaln_modulation.1.weight": "action_output.scale.1.weight",
        "final_layer.a_linear.weight": "action_output.output.weight",
        "final_layer.adaln_modulation.1.bias": "video_output.scale.1.bias",
        "final_layer.linear.weight": "video_output.output.weight",
        "vidu_blocks.1.self_attention.x_qkv.weight": "blocks.1.streams.0.qkv.weight",
        "vidu_blocks.1.self_attention.a_proj.weight": "blocks.1.streams.1.projection.weight",
        "vidu_blocks.1.self_attention.q_layernorm.weight": "blocks.1.streams.0.query_norm.weight",
        "vidu_blocks.1.self_attention.c_k_layernorm.weight": "blocks.1.streams.2.key_norm.weight",
        "vidu_blocks.1.c_adamod.modulate_proj.bias": "blocks.1.streams.2.modulation.1.bias",
        "vidu_blocks.1.a_mlp.linear_fc1.weight": "blocks.1.streams.1.up.weight",
        "vidu_blocks.1.x_mlp.linear_fc2.weight": "blocks.1.streams.0.down.weight",
        "vidu_blocks.1.self_attention.condition_proxies.geometry.k_norm.weight": (
            "blocks.1.features.key_norm.weight"
        ),
        "vidu_blocks.2.self_attention.condition_proxies.geometry.embed.weight": (
            "blocks.2.extra_features.geometry.input.weight"
        ),
        "vidu_blocks.2.self_attention.condition_proxies.depth.kv.weight": (
            "blocks.2.extra_features.depth.kv.weight"
        ),
    }
    assert checkpoint_key_map(expected) == expected
    assert checkpoint_key_map(expected.values()) == {key: key for key in expected.values()}


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        ([], "Empty"),
        (["typo.weight"], "Unknown"),
        (["blocks.0.streams.7.qkv.weight"], "Unknown"),
        (["vidu_blocks.0.x_mlp.linear_fc1.bias"], "Unknown"),
        (["vidu_blocks.0.self_attention.condition_proxies.geometry.typo.weight"], "Unknown"),
        (["a_embed.0.weight", "views.weight"], "Mixed"),
        (["a_embed.0.weight", "action_input.0.weight"], "Duplicate"),
    ],
)
def test_invalid_keys(keys, message):
    with pytest.raises(ValueError, match=message):
        checkpoint_key_map(keys)


def _serialized_payload(path: Path):
    with path.open("rb") as file:
        header_size = int.from_bytes(file.read(8), "little")
        return json.loads(file.read(header_size)), file.read()


def test_convert_checkpoint_cli_preserves_payload_and_metadata(tmp_path, monkeypatch):
    source = tmp_path / "original.safetensors"
    target = tmp_path / "out" / "model.safetensors"
    tensors = {
        "patch_embed.0.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        "c_embed.y_embedding": torch.tensor([float("nan"), -0.0]),
    }
    metadata = {"description": "two tensors 🦾"}
    save_file(tensors, source, metadata=metadata)
    monkeypatch.setattr(sys, "argv", ["convert_checkpoint", str(source), str(target)])
    main()

    original_header, original_payload = _serialized_payload(source)
    header, payload = _serialized_payload(target)
    assert original_payload == payload
    assert header == {
        "__metadata__": metadata,
        "video_input.0.weight": original_header["patch_embed.0.weight"],
        "null_text": original_header["c_embed.y_embedding"],
    }
    with safe_open(target, framework="pt") as loaded:
        assert loaded.metadata() == metadata
    torch.testing.assert_close(load_file(target)["video_input.0.weight"], tensors["patch_embed.0.weight"])

    copy = tmp_path / "copy.safetensors"
    convert_checkpoint(target, copy)
    assert target.read_bytes() == copy.read_bytes()


def test_conversion_preserves_existing_files_and_cleans_up_on_failure(tmp_path, monkeypatch):
    source = tmp_path / "original.safetensors"
    target = tmp_path / "converted.safetensors"
    save_file({"view_embed.weight": torch.tensor([2])}, source)
    original = source.read_bytes()
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        convert_checkpoint(source, target)
    assert target.read_bytes() == b"existing"
    with pytest.raises(FileExistsError):
        convert_checkpoint(source, source)

    def fail_mid_copy(reader, writer, **kwargs):
        writer.write(reader.read(1))
        raise OSError("simulated short write")

    monkeypatch.setattr(shutil, "copyfileobj", fail_mid_copy)
    with pytest.raises(OSError, match="short write"):
        convert_checkpoint(source, tmp_path / "failed.safetensors")
    assert source.read_bytes() == original
    assert set(tmp_path.iterdir()) == {source, target}
