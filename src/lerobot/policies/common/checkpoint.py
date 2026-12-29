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

"""Restore complete checkpoints for policies that explicitly support empty construction."""

from __future__ import annotations

from contextvars import ContextVar
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch

from lerobot.configs import PreTrainedConfig

from ..utils import log_model_loading_keys, rename_legacy_vision_model_keys

if TYPE_CHECKING:
    from ..checkpoint import SafetensorsCheckpoint
    from ..pretrained import PreTrainedPolicy

_meta_initialization: ContextVar[bool] = ContextVar("policy_meta_initialization", default=False)


def building_on_meta() -> bool:
    """Whether this thread is constructing an empty policy for checkpoint restoration."""
    return _meta_initialization.get()


def load_complete_checkpoint[P: PreTrainedPolicy](
    policy_cls: type[P],
    config: PreTrainedConfig,
    checkpoint: SafetensorsCheckpoint,
    /,
    *,
    strict: bool = True,
    **kwargs: Any,
) -> P | None:
    """Try empty construction for an opted-in policy. Read errors must propagate."""
    token = _meta_initialization.set(True)
    try:
        with torch.device("meta"):
            model = policy_cls(config, **kwargs)
    except NotImplementedError:
        return None
    finally:
        _meta_initialization.reset(token)

    state = policy_cls._read_native_meta_checkpoint(checkpoint)
    if state is None:
        return None
    rename_legacy_vision_model_keys(model, state, "")
    restore_buffers = getattr(model, "_materialize_meta_buffers", None)
    if restore_buffers is not None:
        try:
            restore_buffers()
        except NotImplementedError:
            return None
    targets = model.state_dict(keep_vars=True)
    # Assignment would untie aliases or leave unsaved meta buffers uninitialized.
    seen: set[int] = set()
    for name, tensor in chain(
        model.named_parameters(remove_duplicate=False), model.named_buffers(remove_duplicate=False)
    ):
        if id(tensor) in seen or (tensor.is_meta and targets.get(name) is not tensor):
            return None
        seen.add(id(tensor))

    missing = targets.keys() - state.keys()
    unexpected = sorted(state.keys() - targets.keys())
    if strict and missing:
        return None
    present = targets.keys() & state.keys()
    if (strict and unexpected) or any(state[k].shape != targets[k].shape for k in present):
        # Report invalid weights before building a real model or fetching backbone weights.
        model.load_state_dict(state, strict=strict, assign=True)
        return None
    if missing or any(state[name].is_meta for name in present):
        return None
    # Cast into independent CPU storage before the device transfer.
    restored = {
        name: state[name]
        .to(dtype=target.dtype, memory_format=torch.contiguous_format, copy=True)
        .to(config.device)
        for name, target in targets.items()
    }
    model.load_state_dict(restored, assign=True)
    model.to(config.device)
    finalize = getattr(model, "_finalize_meta_load", None)
    if finalize is not None:
        finalize()
    log_model_loading_keys([], unexpected)
    return model
