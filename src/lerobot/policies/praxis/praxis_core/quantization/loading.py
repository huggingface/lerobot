# Adapted from runwayml/praxis-1-oss at commit e89c1bc, original path praxis/quantization/loading.py.
"""Pack routed expert weights without materializing the BF16 banks on the GPU."""

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from ..layers import MoEFeedForward, RoutedExperts
from .nvfp4 import (
    FUSED_SWIGLU_FP4,
    PACKING_RECIPE,
    NVFP4RoutedExperts,
    backend_for_device,
    pack_routed_experts,
)

logger = logging.getLogger(__name__)

_PROJECTIONS = ("gate_up_weight", "down_weight")
_CACHE_VERSION = 1


def check_nvfp4_device(device: torch.device) -> None:
    """Validate the inference backend before resolving any weight files."""
    if device.type != "cuda":
        raise RuntimeError(
            "Praxis routed_precision='nvfp4' requires an SM100, SM103, SM110 or SM120 CUDA GPU"
        )
    backend = backend_for_device(device)
    thor = backend.startswith("quack")
    extra = "praxis-thor" if thor else "praxis-nvfp4"
    for package in ("quack" if thor else "flashinfer", "torchao"):
        if importlib.util.find_spec(package) is None:
            raise ImportError(f"Praxis routed NVFP4 requires {package}. Install 'lerobot[{extra}]'.")


def routed_weight_files(target: nn.Module, files: list[Path]) -> dict[str, Path]:
    """Locate and validate both projection tensors of each routed expert bank."""
    shapes = {}
    for name, layer in target.named_modules():
        if not isinstance(layer, MoEFeedForward):
            continue
        if not isinstance(layer.routed, RoutedExperts):
            raise ValueError(f"Expert bank {name} is already packed")
        if layer.dispatch_chunk_size is None or not 1 <= layer.top_k <= 8:
            raise ValueError(f"{name}: NVFP4 requires chunked routed dispatch and top_k <= 8")
        if layer.routed.down_weight.size(1) % 128 or layer.routed.down_weight.size(2) % 128:
            raise ValueError(f"{name}: NVFP4 requires expert dimensions that are multiples of 128")
        for projection in _PROJECTIONS:
            shapes[f"{name}.routed.{projection}"] = tuple(getattr(layer.routed, projection).shape)
    if not shapes:
        raise ValueError("This Praxis checkpoint has no routed expert banks")

    found = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            for name in set(reader.keys()) & shapes.keys():
                if name in found:
                    raise ValueError(f"Duplicate routed weight: {name}")
                if tuple(reader.get_slice(name).get_shape()) != shapes[name]:
                    raise ValueError(f"Shape mismatch for routed weight: {name}")
                found[name] = path
    missing = sorted(shapes.keys() - found.keys())
    if missing:
        raise ValueError(f"Missing routed weights: {missing[:3]}")
    return found


def _digest(value: Tensor) -> str:
    raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _cached_bank(gate_up: Tensor, down: Tensor, cache: Path) -> NVFP4RoutedExperts:
    source = (
        _CACHE_VERSION,
        PACKING_RECIPE,
        importlib.metadata.version("torchao"),
        tuple(gate_up.shape),
        tuple(down.shape),
        _digest(gate_up),
        _digest(down),
    )
    key = hashlib.sha256(json.dumps(source).encode()).hexdigest()
    path = cache / f"{key}.pt"
    if path.is_file():
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or data.get("source") != source:
            raise ValueError(f"Invalid Praxis NVFP4 cache entry: {path}")
        buffers = data.get("buffers")
        checksums = data.get("sha256")
        if (
            not isinstance(buffers, dict)
            or not isinstance(checksums, dict)
            or buffers.keys() != checksums.keys()
            or any(
                not isinstance(value, Tensor) or _digest(value) != checksums[name]
                for name, value in buffers.items()
            )
        ):
            raise ValueError(f"Invalid Praxis NVFP4 cache checksums: {path}")
        return NVFP4RoutedExperts.from_packed(buffers)

    bank = pack_routed_experts(gate_up, down)
    buffers = bank.state_dict()
    cache.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{key}.", dir=cache)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(
                {"source": source, "buffers": buffers, "sha256": {k: _digest(v) for k, v in buffers.items()}},
                stream,
            )
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return bank


def _read_routed_weight(files: dict[str, Path], key: str) -> Tensor:
    with safe_open(str(files[key]), framework="pt", device="cpu") as reader:
        weight = reader.get_tensor(key)
    if not weight.is_floating_point():
        raise ValueError(f"Expected floating-point routed weight: {key}")
    return weight.to(torch.bfloat16)


def _fc1_scales(files: dict[str, Path], banks: dict[str, MoEFeedForward]) -> dict[str, float]:
    from .nvfp4_calibration import FC1_OUTPUT_SCALES, FC1_SOURCE_DIGESTS

    # LeRobot's converted and saved checkpoints can have different manifests.
    # Match the full routed tensor set by source digest across either layout.
    names = {name.removeprefix("model."): name for name in banks}
    for checkpoint, expected in FC1_SOURCE_DIGESTS.items():
        if names.keys() != expected.keys():
            continue
        if all(
            all(
                _digest(_read_routed_weight(files, f"{names[name]}.routed.{projection}")) == digest
                for projection, digest in zip(_PROJECTIONS, digests, strict=True)
            )
            for name, digests in expected.items()
        ):
            return {names[name]: scale for name, scale in FC1_OUTPUT_SCALES[checkpoint].items()}
    return {}


def pack_routed_weights(
    target: nn.Module, files: dict[str, Path], device: torch.device, cache: str | None
) -> None:
    """Read, pack and install one routed bank at a time."""
    banks = {name: layer for name, layer in target.named_modules() if isinstance(layer, MoEFeedForward)}
    backend = backend_for_device(device) if device.type == "cuda" else None
    scales = (
        _fc1_scales(files, banks)
        if backend == "flashinfer_sm100_contiguous_nvfp4" and FUSED_SWIGLU_FP4
        else {}
    )
    for name, layer in banks.items():
        weights = [_read_routed_weight(files, f"{name}.routed.{projection}") for projection in _PROJECTIONS]
        gate_up, down = weights
        bank = (
            pack_routed_experts(gate_up, down) if cache is None else _cached_bank(gate_up, down, Path(cache))
        )
        layer.routed = bank.to(device=device)
        if name in scales:
            bank.set_fused_swiglu_scale(scales[name])
        logger.info("Loaded packed Praxis NVFP4 bank %s (%s)", name, backend)
