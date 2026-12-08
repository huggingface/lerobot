"""Map between a robot's controller channels and the channels in a trained DiT."""

import json
import math
from pathlib import Path

import torch
from torch import Tensor

from .configuration_motubrain2 import Motubrain2Config


def load_controller_profile(config: Motubrain2Config, assets: Path):
    from .reference.actions import RobotActionProfile

    directory = assets / "controller"
    if config.controller_profile is None:
        raise ValueError("A controller profile is required")
    spec = json.loads((directory / config.controller_profile).read_text())
    with torch.device("cpu"):
        codec = RobotActionProfile(spec, config.architecture["action_dim"], base_dir=directory)
    if config.action_feature is None or config.action_feature.shape != (codec.wire_dim,):
        raise ValueError("Output action width must match the controller profile")
    return codec


class ActionLayout:
    def __init__(self, config: Motubrain2Config):
        feature = config.action_feature
        if feature is None or len(feature.shape) != 1 or feature.shape[0] < 1:
            raise ValueError("Declare a nonempty one-dimensional controller action feature")
        controller_dim = feature.shape[0]
        self.width = int(config.architecture["action_dim"])
        indices = config.action_indices or list(range(controller_dim))
        if not config.action_indices and controller_dim != self.width:
            raise ValueError("Declare action_indices when controller and model dimensions differ")
        if (
            len(indices) != controller_dim
            or len(set(indices)) != len(indices)
            or min(indices) < 0
            or max(indices) >= self.width
        ):
            raise ValueError("action_indices must map every controller channel to a distinct DiT channel")
        self.indices = indices
        self.center = config.action_center or [0.0] * controller_dim
        self.scale = config.action_scale or [1.0] * controller_dim
        if len(self.scale) != controller_dim or len(self.center) != controller_dim:
            raise ValueError("action_center and action_scale must match the controller dimension")
        if not all(math.isfinite(x) for x in (*self.center, *self.scale)) or min(self.scale) <= 0:
            raise ValueError("Action normalization requires finite centers and positive finite scales")

    def encode(self, values: Tensor) -> Tensor:
        if values.shape[-1] != len(self.indices):
            raise ValueError("Incorrect controller dimension")
        packed = values.new_zeros((*values.shape[:-1], self.width))
        packed[..., self.indices] = (values - values.new_tensor(self.center)) / values.new_tensor(self.scale)
        return packed

    def decode(self, packed: Tensor) -> Tensor:
        return packed[..., self.indices] * packed.new_tensor(self.scale) + packed.new_tensor(self.center)

    def mask(self, values: Tensor) -> Tensor:
        if values.shape[-1] != len(self.indices):
            raise ValueError("Action validity mask must use controller channel order")
        mask = values.new_zeros((*values.shape[:-1], self.width), dtype=torch.bool)
        mask[..., self.indices] = values.bool()
        return mask
