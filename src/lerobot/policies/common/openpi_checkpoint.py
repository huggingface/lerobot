#!/usr/bin/env python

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

"""Checkpoint loading shared by the OpenPI policies: pi0, pi0.5 and pi0-FAST."""

import contextlib
import gc
import logging
from pathlib import Path
from typing import Any

from lerobot.configs import PreTrainedConfig

from ..checkpoint import SafetensorsCheckpoint
from ..pretrained import PreTrainedPolicy, T
from ..utils import SkipRandomInit, log_model_loading_keys


def load_openpi_checkpoint(
    policy_cls: type[T],
    pretrained_name_or_path: str | Path,
    config: PreTrainedConfig,
    download_kwargs: dict[str, Any],
    **kwargs: Any,
) -> T:
    """Build a policy and load a checkpoint that OpenPI or LeRobot saved.

    A weight that the checkpoint lacks, or holds in another shape, keeps its random start. A warning names it,
    except for the projection of pi0.5's past states. A checkpoint that has none of the weights is an error, but
    only a warning for a subclass and for pi0.5 with past states.
    `download_kwargs` are for the Hub download, `kwargs` for the policy's constructor.
    """
    # The random start takes minutes, and a complete checkpoint replaces all of it. Two cases still need it: the
    # projection of pi0.5's past states, which its base checkpoint lacks, and the hooks and weights of a subclass.
    past_states = getattr(config, "use_proprioceptive_memory", False)
    skip = policy_cls.__bases__ == (PreTrainedPolicy,) and not past_states
    with SkipRandomInit() if skip else contextlib.nullcontext():
        policy = policy_cls(config, **kwargs)
    files = policy_cls._resolve_weight_files(str(pretrained_name_or_path), **download_kwargs)
    state_dict = policy._convert_openpi_state_dict(SafetensorsCheckpoint(files).load_state_dict())
    if skip:
        with contextlib.suppress(RuntimeError):  # a weight has another shape
            missing_keys, unexpected_keys = policy.load_state_dict(state_dict, strict=False)
            if len(unexpected_keys) == len(state_dict):
                raise ValueError(f"{pretrained_name_or_path} has no weights for {policy_cls.__name__}")
            if not missing_keys:
                log_model_loading_keys(missing_keys, unexpected_keys)
                return policy
        # Two policies may not fit in memory. A compiled model refers to itself, so it needs the collector.
        del policy
        gc.collect()
        policy = policy_cls(config, **kwargs)
    try:
        policy.load_state_dict(state_dict)
    except RuntimeError as error:  # raised after the weights that fit are loaded
        logging.warning(
            "The checkpoint does not match the policy. A weight that is missing, or has another shape, keeps "
            f"its random start. {error}"
        )
    return policy
