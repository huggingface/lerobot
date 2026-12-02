"""Save a LeRobot policy in the flat DiT format consumed by Motubrain 2.0."""

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors.torch import save_file

from .processor_motubrain2 import make_motubrain2_pre_post_processors

if TYPE_CHECKING:
    from .modeling_motubrain2 import Motubrain2Policy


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
    if policy._asset_dir is not None:
        copy_assets(policy._asset_dir, directory)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "model.safetensors"
        weights = {name: tensor.cpu().contiguous() for name, tensor in policy.dit.state_dict().items()}
        save_file(weights, staged, metadata={"format": "pt"})
        staged.replace(directory / staged.name)
    policy.config.save_pretrained(directory)
    for processor in make_motubrain2_pre_post_processors(policy.config):
        processor.save_pretrained(directory)
