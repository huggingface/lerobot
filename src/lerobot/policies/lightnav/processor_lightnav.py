# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Identity normalization: LightNav consumes RGB floats and outputs native waypoints."""

from pathlib import Path
from typing import Any

import torch

from lerobot.lerobot_types import PolicyAction
from lerobot.processor import (
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
    make_default_pre_post_processors,
)

from .configuration_lightnav import LightNavConfig


def make_lightnav_pre_post_processors(
    config: LightNavConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    return make_default_pre_post_processors(config, dataset_stats)


def make_lightnav_pre_post_processors_from_pretrained(
    config: LightNavConfig,
    pretrained_path: str | Path,
    *,
    preprocessor_overrides: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    # Adapter configs have no learned normalization statistics; upstream prepares the model inputs.
    pre, post = make_lightnav_pre_post_processors(config)
    for step in pre.steps:
        if isinstance(step, RenameObservationsProcessorStep):
            step.rename_map = (
                (preprocessor_overrides or {}).get("rename_observations_processor", {}).get("rename_map", {})
            )
    return pre, post
