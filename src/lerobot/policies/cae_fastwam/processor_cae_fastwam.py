# Copyright 2026 Advanced Micro Devices, Inc. and The HuggingFace Inc. team. All rights reserved.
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

"""Processors of CAE-FastWAM: FastWAM's pipelines, normalized with the selected task suite's statistics.

The steps are FastWAM's (standard min/max normalizer and unnormalizer, gripper toggle; images are resized
inside the model). The only addition: a checkpoint trained on several task suites keeps one set of
statistics per suite in `CAEFastWAMConfig.task_suite_stats`, and the (un)normalizer uses the set of
`config.task_suite` (one suite per run).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies.fastwam.processor_fastwam import (
    FastWAMActionToggleProcessorStep,
    make_fastwam_pre_post_processors,
    make_fastwam_pre_post_processors_from_pretrained,
)
from lerobot.processor import NormalizerProcessorStep, PolicyProcessorPipeline, hotswap_stats
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

from .configuration_cae_fastwam import CAEFastWAMConfig


def _selected_suite_stats(config: CAEFastWAMConfig) -> dict[str, dict[str, Any]] | None:
    """Statistics of the suite to run, or None when the config has no per-suite statistics or no suite is
    selected (several suites and no `task_suite`)."""
    if not config.task_suite_stats or (config.task_suite is None and len(config.task_suites) > 1):
        return None
    return config.task_suite_stats[config.resolve_task_suite()]


def make_cae_fastwam_pre_post_processors(
    config: CAEFastWAMConfig,
    dataset_stats: dict[str, dict[str, Any]] | None = None,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Create the CAE-FastWAM pre- and post-processing pipelines (FastWAM's).

    Args:
        config (CAEFastWAMConfig): Policy configuration.
        dataset_stats (dict | None): LeRobot statistics, used when the config has no statistics for the
            selected suite.

    Returns:
        tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]: Input and output pipelines.
    """
    return make_fastwam_pre_post_processors(config, _selected_suite_stats(config) or dataset_stats)


def make_cae_fastwam_pre_post_processors_from_pretrained(
    config: CAEFastWAMConfig,
    pretrained_path: str | Path,
    *,
    revision: str | None = None,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
    preprocessor_config_filename: str = f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
    postprocessor_config_filename: str = f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
    **_: Any,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Load FastWAM's saved processors with the statistics the action VAE was trained with.

    Those are the saved processors' own statistics when they hold any (a fine-tuned checkpoint, as for
    other policies), else the statistics of `config.task_suite` (the released checkpoint saves none).
    A config without statistics (`--policy.type=cae_fastwam`, which initializes from `base_model_id`)
    takes the pretrained checkpoint's. Saved statistics that are just one suite's set of a multi-suite
    config follow `config.task_suite`. In training they also win over the dataset statistics that
    `lerobot-train` sends, with a warning when the two differ. The gripper toggle follows
    `config.toggle_action_dimensions`, so `--policy.toggle_action_dimensions` applies with `--policy.path`.
    """
    if config.task_suite_stats is None:
        pretrained_config = PreTrainedConfig.from_pretrained(pretrained_path, revision=revision)
        config.task_suite_stats = getattr(pretrained_config, "task_suite_stats", None)
    # Load the saved statistics first; the dataset statistics only apply when there is nothing else.
    preprocessor_overrides = {key: dict(value) for key, value in (preprocessor_overrides or {}).items()}
    postprocessor_overrides = {key: dict(value) for key, value in (postprocessor_overrides or {}).items()}
    dataset_stats = preprocessor_overrides.get(_NORMALIZER, {}).pop("stats", None)
    postprocessor_overrides.get(_UNNORMALIZER, {}).pop("stats", None)
    preprocessor, postprocessor = make_fastwam_pre_post_processors_from_pretrained(
        config,
        pretrained_path,
        revision=revision,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
    )
    for step in postprocessor.steps:
        if isinstance(step, FastWAMActionToggleProcessorStep):
            step.toggle_dimensions = list(config.toggle_action_dimensions)

    saved_stats = _saved_stats(preprocessor)
    keep_saved = bool(saved_stats) and not _is_a_suite_set(saved_stats, config)
    stats = saved_stats if keep_saved else _selected_suite_stats(config)
    if stats is None:
        # No statistics of the action VAE to keep: FastWAM's behavior (the dataset statistics in training).
        if dataset_stats is None:
            return preprocessor, postprocessor
        return hotswap_stats(preprocessor, dataset_stats), hotswap_stats(postprocessor, dataset_stats)
    if not keep_saved:
        preprocessor, postprocessor = hotswap_stats(preprocessor, stats), hotswap_stats(postprocessor, stats)
    if dataset_stats is not None and not _same_stats(stats, dataset_stats):
        logging.warning(
            "CAE-FastWAM normalizes with the statistics its action VAE was trained with (%s), not the "
            "dataset statistics, which differ from them.",
            "the checkpoint's processors" if keep_saved else repr(config.resolve_task_suite()),
        )
    return preprocessor, postprocessor


_NORMALIZER = "normalizer_processor"
_UNNORMALIZER = "unnormalizer_processor"


def _saved_stats(preprocessor: PolicyProcessorPipeline) -> dict[str, dict[str, Any]]:
    """Statistics of the preprocessor's normalizer ({} when the checkpoint saved none)."""
    for step in preprocessor.steps:
        if isinstance(step, NormalizerProcessorStep):
            return step.stats or {}
    return {}


def _as_float32(value: Any) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value, dtype=np.float32))


def _same_stats(stats: dict[str, dict[str, Any]], other: dict[str, dict[str, Any]]) -> bool:
    """Whether `other` has the same min/max as `stats` for every feature of `stats`."""
    for key, values in stats.items():
        for name in ("min", "max"):
            if name not in values:
                continue
            if key not in other or name not in other[key]:
                return False
            a, b = _as_float32(values[name]), _as_float32(other[key][name])
            if a.shape != b.shape or not torch.allclose(a, b, rtol=1e-6, atol=1e-8):
                return False
    return True


def _is_a_suite_set(saved: dict[str, dict[str, Any]], config: CAEFastWAMConfig) -> bool:
    """Whether the saved statistics are exactly one suite's set of `config.task_suite_stats`."""
    return any(
        set(saved) == set(suite_stats) and _same_stats(suite_stats, saved)
        for suite_stats in (config.task_suite_stats or {}).values()
    )
