# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert a flat Motubrain 2.0 DiT safetensors checkpoint to Motubrain 2.0 parameter names."""

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import safe_open


def _parameter_names(layers: Iterable[tuple[str, str, bool]]) -> dict[str, str]:
    names = {}
    for source, target, has_bias in layers:
        names[source + ".weight"] = target + ".weight"
        if has_bias:
            names[source + ".bias"] = target + ".bias"
    return names


_ROOT = _parameter_names(
    [
        ("patch_embed.0", "video_input.0", True),
        ("patch_embed.1", "video_input.1", False),
        ("a_embed.0", "action_input.0", True),
        ("a_embed.1", "action_input.1", False),
        ("c_embed.y_proj", "text_input", True),
        ("final_layer.a_adaln_modulation.1", "action_output.scale.1", True),
        ("final_layer.a_linear", "action_output.output", True),
        ("final_layer.adaln_modulation.1", "video_output.scale.1", True),
        ("final_layer.linear", "video_output.output", True),
        ("timestep_embed.linear1", "time_mlp.0", True),
        ("timestep_embed.linear2", "time_mlp.2", True),
        ("view_embed", "views", False),
    ]
)
_ROOT["c_embed.y_embedding"] = "null_text"

_BLOCK = {}
for index, stream in enumerate(("x", "a", "c")):
    target = f"streams.{index}."
    norm = "" if stream == "x" else stream + "_"
    _BLOCK.update(
        _parameter_names(
            [
                (f"self_attention.{stream}_qkv", target + "qkv", False),
                (f"self_attention.{stream}_proj", target + "projection", False),
                (f"self_attention.{norm}q_layernorm", target + "query_norm", False),
                (f"self_attention.{norm}k_layernorm", target + "key_norm", False),
                (f"{stream}_adamod.modulate_proj", target + "modulation.1", True),
                (f"{stream}_mlp.linear_fc1", target + "up", False),
                (f"{stream}_mlp.linear_fc2", target + "down", False),
            ]
        )
    )

_FEATURE = {"embed": "input", "kv": "kv", "k_norm": "key_norm"}
_LEGACY_FEATURE = re.compile(
    r"vidu_blocks\.(\d+)\.self_attention\.condition_proxies\.([^.]+)\.(embed|kv|k_norm)\.weight"
)
_CURRENT_FEATURE = re.compile(r"(?:features|extra_features\.[^.]+)\.(?:input|kv|key_norm)\.weight")


def checkpoint_key_map(keys: Iterable[str]) -> dict[str, str]:
    """Map a flat DiT checkpoint in either naming scheme to its current keys."""
    keys = list(keys)
    feature_keys = {key: match.groups() for key in keys if (match := _LEGACY_FEATURE.fullmatch(key))}
    conditions: dict[str, set[str]] = defaultdict(set)
    for block, condition, _ in feature_keys.values():
        conditions[block].add(condition)

    renamed = {}
    for key in keys:
        if key in _ROOT:
            renamed[key] = _ROOT[key]
        elif key in _ROOT.values():
            renamed[key] = key
        elif key in feature_keys:
            block, condition, layer = feature_keys[key]
            # Motubrain 2.0 has one feature source per block. LeRobot also supports multiple.
            prefix = "features" if len(conditions[block]) == 1 else f"extra_features.{condition}"
            renamed[key] = f"blocks.{block}.{prefix}.{_FEATURE[layer]}.weight"
        else:
            match = re.fullmatch(r"(vidu_blocks|blocks)\.(\d+)\.(.+)", key)
            if match:
                root, block, layer = match.groups()
                if root == "vidu_blocks" and layer in _BLOCK:
                    renamed[key] = f"blocks.{block}.{_BLOCK[layer]}"
                    continue
                if root == "blocks" and (layer in _BLOCK.values() or _CURRENT_FEATURE.fullmatch(layer)):
                    renamed[key] = key
                    continue
            raise ValueError(f"Unknown Motubrain 2.0 checkpoint key: {key}")

    if not renamed:
        raise ValueError("Empty Motubrain 2.0 checkpoint")
    if len(set(renamed.values())) != len(keys):
        raise ValueError("Duplicate Motubrain 2.0 checkpoint key after renaming")
    if any(old == new for old, new in renamed.items()) and any(old != new for old, new in renamed.items()):
        raise ValueError("Mixed legacy and Motubrain 2.0 checkpoint keys")
    return renamed


def convert_checkpoint(source: Path, destination: Path) -> None:
    """Write a new checkpoint, preserving tensor bytes, data offsets, and safetensors metadata."""
    if destination.exists():
        raise FileExistsError(destination)
    with safe_open(source, framework="pt") as weights:
        names = checkpoint_key_map(weights.keys())

    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as original, NamedTemporaryFile(dir=destination.parent) as converted:
        if any(old != new for old, new in names.items()):
            # Safetensors stores a length-prefixed JSON header followed by an opaque tensor payload.
            length = int.from_bytes(original.read(8), "little")
            header = json.loads(original.read(length))
            header = {names[key] if key != "__metadata__" else key: value for key, value in header.items()}
            encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            encoded += b" " * (-len(encoded) % 8)
            converted.write(len(encoded).to_bytes(8, "little"))
            converted.write(encoded)
        shutil.copyfileobj(original, converted, length=8 * 1024 * 1024)
        converted.flush()
        # Publish only a complete file. A competing writer (or an in-place request) cannot overwrite it.
        with safe_open(converted.name, framework="pt"):
            os.link(converted.name, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original flat DiT safetensors file")
    parser.add_argument("destination", type=Path, help="New Motubrain 2.0 safetensors file")
    args = parser.parse_args()
    convert_checkpoint(args.source, args.destination)


if __name__ == "__main__":
    main()
