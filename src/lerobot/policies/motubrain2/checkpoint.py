"""Save a LeRobot policy in the flat DiT format consumed by Motubrain 2.0."""

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import save_file

from lerobot.distributed.checkpoint import full_model_state_dict
from lerobot.distributed.utils import is_main_process

from .convert_checkpoint import checkpoint_key_map
from .processor_motubrain2 import make_motubrain2_pre_post_processors

if TYPE_CHECKING:
    from .modeling_motubrain2 import Motubrain2Policy


def _native_weights(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state or any(not name.startswith("dit.") for name in state):
        raise ValueError("Expected a Motubrain 2.0 policy state dict containing its registered DiT.")
    return {name.removeprefix("dit."): value.cpu().contiguous() for name, value in state.items()}


def copy_assets(source: Path, destination: Path) -> None:
    target = destination / "assets"
    if source.resolve() == target.resolve():
        return
    if not source.is_dir():
        raise FileNotFoundError(source)
    if target.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(target.resolve()):
        raise ValueError("The asset directories must not be nested")
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        staged = Path(temp)
        shutil.copytree(source, staged / "assets")
        if target.exists():
            target.rename(staged / "previous")
        try:
            (staged / "assets").rename(target)
        except OSError:
            if (staged / "previous").exists():
                (staged / "previous").rename(target)
            raise


def save_policy_bundle(policy: "Motubrain2Policy", directory: Path) -> None:
    # Gathering sharded weights requires participation from every rank.
    state = full_model_state_dict(policy)
    if not is_main_process():
        return
    if policy._asset_dir is not None:
        copy_assets(policy._asset_dir, directory)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "model.safetensors"
        save_file(_native_weights(state), staged, metadata={"format": "pt"})
        staged.replace(directory / staged.name)
    policy.config.save_pretrained(directory)
    for processor in make_motubrain2_pre_post_processors(policy.config):
        processor.save_pretrained(directory)


def convert_native_dcp(dcp_dir: Path, directory: Path, *, delete_dcp: bool) -> Path:
    """Read current or legacy LeRobot DCP weights and export Motubrain 2.0 tensor names."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = dcp.FileSystemReader(dcp_dir)
    state = {}
    for name, metadata in reader.read_metadata().state_dict_metadata.items():
        if not isinstance(metadata, TensorStorageMetadata) or not name.startswith("model.dit."):
            raise ValueError(f"Unexpected Motubrain 2.0 DCP entry {name!r}")
        state[name.removeprefix("model.")] = torch.empty(
            metadata.size, dtype=metadata.properties.dtype, device="cpu"
        )
    # The input is a local training checkpoint. Only the validated DiT tensor entries are requested.
    dcp.load({"model": state}, storage_reader=reader)  # nosec B614
    weights = _native_weights(state)
    names = checkpoint_key_map(weights)
    output = directory / "model.safetensors"
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / output.name
        save_file({name: weights[key] for key, name in names.items()}, staged, metadata={"format": "pt"})
        staged.replace(output)
    if delete_dcp:
        shutil.rmtree(dcp_dir)
    return output
