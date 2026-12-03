"""Convert the official Wan2.2 VAE state dictionary to the public Diffusers safetensors layout.

Key mapping follows huggingface/diffusers scripts/convert_wan_to_diffusers.py (Apache-2.0).
"""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

import torch

from lerobot.policies.cosmos3.configuration_cosmos3 import Wan2pt2VAEConfig
from lerobot.utils.import_utils import require_package


def _diffusers_key(key: str) -> str:
    if key.startswith(("conv1.", "conv2.")):
        name, param = key.split(".")
        return f"{'quant_conv' if name == 'conv1' else 'post_quant_conv'}.{param}"
    key = re.sub(r"^(encoder|decoder)\.conv1\.", r"\1.conv_in.", key)
    for old, new in (
        ("head.0", "norm_out"),
        ("head.2", "conv_out"),
        ("middle.0", "mid_block.resnets.0"),
        ("middle.1", "mid_block.attentions.0"),
        ("middle.2", "mid_block.resnets.1"),
        ("encoder.downsamples", "encoder.down_blocks"),
        ("decoder.upsamples", "decoder.up_blocks"),
    ):
        key = key.replace(old + ".", new + ".")
    key = re.sub(r"\.(up|down)samples\.\d+\.(resample|time_conv)\.", r".\1sampler.\2.", key)
    key = re.sub(r"\.(up|down)samples\.", ".resnets.", key)
    for old, new in (
        ("residual.0", "norm1"),
        ("residual.2", "conv1"),
        ("residual.3", "norm2"),
        ("residual.6", "conv2"),
        ("shortcut", "conv_shortcut"),
    ):
        key = key.replace(f".{old}.", f".{new}.")
    return key


def convert_wan_vae(source: Path, destination: Path) -> None:
    """Strictly convert local Wan2.2_VAE.pth. Preserve the checkpoint's FP32 weight storage."""
    require_package("diffusers", extra="motubrain2")
    from diffusers import AutoencoderKLWan

    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = AutoencoderKLWan(**asdict(Wan2pt2VAEConfig()))
    converted = {_diffusers_key(key): value for key, value in state.items()}
    if len(converted) != len(state):
        raise ValueError("Wan2.2 conversion produced duplicate parameter names")
    model.load_state_dict(converted, strict=True, assign=True)
    model.save_pretrained(destination, safe_serialization=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert_wan_vae(args.source, args.destination)
