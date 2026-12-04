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

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from lerobot.configs import PreTrainedConfig
from lerobot.policies.utils import log_model_loading_keys, rename_legacy_vision_model_keys

if TYPE_CHECKING:
    from lerobot.policies.pretrained import PreTrainedPolicy

_meta_initialization: ContextVar[bool] = ContextVar("policy_meta_initialization", default=False)


def building_on_meta() -> bool:
    """Whether this thread is constructing an empty policy for checkpoint restoration."""
    return _meta_initialization.get()


@contextmanager
def init_on_meta() -> Iterator[None]:
    """Construct empty tensors without replacing process-wide initialization functions."""
    token = _meta_initialization.set(True)
    try:
        with torch.device("meta"):
            yield
    finally:
        _meta_initialization.reset(token)


def load_complete_checkpoint[P: PreTrainedPolicy](
    policy_cls: type[P],
    config: PreTrainedConfig,
    checkpoint: Callable[[], dict[str, Tensor] | None],
    *,
    strict: bool = True,
    **kwargs: Any,
) -> P | None:
    """Restore complete weights, or keep regular construction for an unsupported/partial checkpoint.

    Each class opts in in its own body: its constructor must not read parameter values or retain
    parameter references, and must skip device moves while `building_on_meta()` is true.
    Configuration-derived tensors not stored in the checkpoint must be built on a real device
    or rebuilt by the policy before assigning the weights.
    Subclasses retain regular construction unless they explicitly make the same promise.
    """
    if not vars(policy_cls).get("_supports_meta_load", False):
        return None
    try:
        with init_on_meta():
            model = policy_cls(config, **kwargs)
    except NotImplementedError:
        return None
    state = checkpoint()  # Read failures propagate instead of returning an uninitialized policy.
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
    meta_buffers = {
        name: buffer for name, buffer in model.named_buffers(remove_duplicate=False) if buffer.is_meta
    }
    tensors = [parameter for _, parameter in model.named_parameters(remove_duplicate=False)]
    tensors.extend(meta_buffers.values())
    # Persistent buffers can receive their values from the checkpoint. Other
    # buffers need to be rebuilt by the policy before restoring weights.
    if len({id(tensor) for tensor in tensors}) != len(tensors) or any(
        targets.get(name) is not buffer for name, buffer in meta_buffers.items()
    ):
        return None
    missing = targets.keys() - state.keys()
    unexpected = sorted(state.keys() - targets.keys())
    # Let the native loader report incomplete checkpoints, including missing shards.
    if strict and missing:
        return None
    present = targets.keys() & state.keys()
    if any(state[name].shape != targets[name].shape for name in present) or (
        strict and (missing or unexpected)
    ):
        # Let PyTorch report invalid weights before allocating a real policy. If its
        # compatibility rules accept the state, use ordinary construction and copying.
        model.load_state_dict(state, strict=strict, assign=True)
        return None
    if missing or any(state[name].is_meta for name in present):
        return None
    restored = {}
    for name, target in targets.items():
        # Retain constructor-selected dtypes and independent destinations. Copy one tensor
        # on CPU before moving it, avoiding private copies of mapped file pages on transfer.
        restored[name] = (
            state[name]
            .to(dtype=target.dtype, memory_format=torch.contiguous_format, copy=True)
            .to(config.device)
        )
    model.load_state_dict(restored, assign=True)
    model.to(config.device)
    finalize = getattr(model, "_finalize_meta_load", None)
    if finalize is not None:
        finalize()
    log_model_loading_keys([], unexpected)
    return model
