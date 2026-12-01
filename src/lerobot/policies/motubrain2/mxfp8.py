"""Load the verified native MXFP8 weights into LeRobot's Motubrain 2.0 transformer."""

import json
from pathlib import Path

from torch import nn

BUNDLE_FILES = ("model-mxfp8.safetensors", "manifest.json", "config.json", "sampling.json")


def load_mxfp8(dit: nn.Module, directory: Path, *, device, recipe) -> None:
    artifact = directory / BUNDLE_FILES[0]
    if not artifact.is_file():
        raise FileNotFoundError(f"--mxfp8 requires {artifact}")
    try:
        from motubrain2.inference.mxfp8 import MXFP8Linear
        from motubrain2.inference.mxfp8_bundle import load_bundle
    except ImportError as exc:
        raise ImportError("Install Motubrain 2.0 with its mxfp8 extra for offline MXFP8 inference") from exc

    native = load_bundle(directory, device=device)
    if (dit.config.ffn_activation, dit.config.zero_condition_time) != (
        getattr(native.config, "ffn_activation", "swiglu"),
        getattr(native.config, "zero_condition_time", False),
    ):
        raise ValueError(
            "MXFP8 architecture differs from the LeRobot policy. Re-export the native checkpoint."
        )
    sampling = json.loads((directory / "sampling.json").read_text())
    if recipe != {
        "sampler": {"cm": "cm4", "euler": "euler"}[sampling["solver"]],
        "steps": sampling["steps"],
        "video_shift": sampling["video_shift"],
        "action_shift": sampling["action_shift"],
    }:
        raise ValueError("MXFP8 sampling recipe does not match the exported LeRobot policy")

    # The native loader has already checked all names, shapes, dtypes and hashes and packed the scales.
    # The two DiTs use the same state-dict names. Reuse the storage while keeping LeRobot's own forward.
    for name, layer in native.named_modules():
        if isinstance(layer, MXFP8Linear):
            target = dit.get_submodule(name)
            if (
                not isinstance(target, nn.Linear)
                or target.weight.shape != layer.qweight.shape
                or ((target.bias is None) != (layer.bias is None))
            ):
                raise ValueError(f"Incompatible LeRobot MXFP8 linear: {name}")
            dit.set_submodule(name, layer)
    dit.load_state_dict(native.state_dict(), strict=True, assign=True)
