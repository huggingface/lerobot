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

"""The boundary between the reuse machinery and any one VLA.

Nothing above this module knows which policy it is reusing: a policy is supported by writing one
adapter, which is what makes inter-frame reuse a framework feature rather than a patch to a single
policy.

Two parts of this protocol need justifying:

[`KVReuseAdapter.embed_views`] covers every camera in one call
    A VLA's vision tower is usually run as a **single batched call over all cameras**, because one
    224x224 image underfills an accelerator. The adapter has to use that same path, or reuse would
    be measured against a baseline slower than the one the policy actually ships, overstating every
    speedup. It is also why reuse is per call rather than per camera: see
    [`lerobot.inference.kv_reuse.planner`].

[`Observation.meta`]
    Per-camera padding masks and similar model-side bookkeeping that
    [`KVReuseAdapter.build_prefix`] needs and no caller should interpret.
    [`Observation.raw`] stays the untouched batch, so
    [`KVReuseAdapter.full`] can hand it straight back to the policy.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from torch import Tensor

PrefixKV = Any
"""The adapter owns the prefix KV layout; the reuse machinery only stores and counts it."""


@dataclass
class Observation:
    """One observation, split into the parts that invalidate different caches.

    Args:
        images (`dict[str, Tensor]`):
            Per camera, in **model space** — already resized and rescaled by the adapter — shaped
            ``(B, C, H, W)``. These are what the frame check compares, so they have to be the tensors the
            vision tower actually consumes: comparing the pre-resize frames would measure a different image
            than the one the cached features came from.
        prefix_ids (`Tensor`):
            Every non-image input the prefix KV depends on, as one tensor compared for exact equality
            (``torch.equal``), so integer ids and float inputs are both fine as long as nothing is rounded on
            the way in. A change invalidates the prefix KV but not the cached vision features, which is the
            ``L1`` path. For pi0.5 this is the language token ids and their mask, because the discretised
            state is formatted into the prompt string; that makes it a superset signal, since a task-text
            change lands here too. For SmolVLA it is the tokens, their mask and the float state, which has a
            prefix token of its own. Both also carry the per-camera presence masks: they shape the prefix
            attention and positions, and a camera can drop out while its pixels stay byte-identical, which the
            frame check alone would not notice.
        task_ids (`tuple[str, ...]`):
            Task identity per batch element. A change is treated as an episode-level event and forces a full
            recompute. Plain strings, compared with ``==``.
        raw (`dict`):
            The original batch, untouched, for the reference path.
        meta (`dict`, *optional*):
            Adapter-private bookkeeping, such as padding masks.
    """

    images: dict[str, Tensor]
    prefix_ids: Tensor
    task_ids: tuple[str, ...]
    raw: dict
    meta: dict = field(default_factory=dict)


class KVReuseAdapter(Protocol):
    """What inter-frame reuse needs from a policy."""

    state_in_prefix: bool
    """Whether a state change invalidates the prefix KV.

    ``True`` for pi0.5, which formats its discretised state into the prompt and so into the
    bidirectional prefix, and for SmolVLA, which projects the state to a prefix token of its own;
    ``False`` for architectures that feed state only to the action expert.
    The planner branches on this, and getting it wrong the permissive way reuses a prefix that no
    longer describes the robot.
    """

    image_level_scale: float
    """Multiplier taking an absolute difference in **this adapter's** image space into uint8 levels.

    ``tau`` is specified and calibrated in uint8 levels, because that is the unit a sensor's noise
    floor is quoted in and the only one comparable across models, but [`Observation.images`]
    is in model space and models disagree about what that is. A policy normalising to ``[-1, 1]``
    delivers a one-level difference as ``2 / 255`` and so uses ``127.5``; a ``[0, 1]`` policy uses
    ``255``. Getting this wrong does not fail loudly — it silently rescales every threshold — which
    is why it is in the protocol rather than defaulted inside the frame check.
    """

    padded_cameras: set[str]
    """Cameras the policy declares but the batch does not supply, which it fills with a constant.

    A constant image matches forever, so counting these as reuse hits would overstate the
    vision-skip rate by one camera's worth. [`~lerobot.inference.kv_reuse.modeling_kv_reuse.KVReuseStats`]
    reports both totals for that reason.
    """

    def cameras(self) -> list[str]:
        """Return the camera names in prefix order, padded cameras included.

        Returns:
            `list[str]`: Feature names, in the order their tokens appear in the prefix.
        """
        ...

    def to_obs(self, batch: dict) -> Observation:
        """Split a policy batch into an [`Observation`], doing the model's own preprocessing.

        Args:
            batch (`dict`):
                A batch as the policy's own ``select_action`` would receive it.

        Returns:
            `Observation`: The split observation.
        """
        ...

    def embed_views(self, obs: Observation) -> dict[str, Tensor]:
        """Return the vision tokens for every camera, by whatever path the unmodified model uses.

        Each camera's tokens must depend on that camera's image alone: the whole of inter-frame
        reuse rests on that.

        Args:
            obs (`Observation`):
                The observation.

        Returns:
            `dict[str, Tensor]`: Vision tokens per camera, ``(B, num_tokens, width)`` each.
        """
        ...

    def build_prefix(self, views: dict[str, Tensor], obs: Observation) -> PrefixKV:
        """Build prefix KV from precomputed vision tokens plus this observation's state and text.

        Must not mutate ``views``.

        Args:
            views (`dict[str, Tensor]`):
                Vision tokens per camera, as returned by [`embed_views`], possibly from an earlier call.
            obs (`Observation`):
                The observation.

        Returns:
            `PrefixKV`: The prefix KV, in this adapter's own layout.
        """
        ...

    def sample_noise(self, obs: Observation) -> Tensor:
        """Draw the starting sample of the denoising loop, as the unmodified policy would.

        Called when the caller passed no ``noise`` on a call that will also run the reference
        path (``verify_every``): both runs must see one sample, or the recorded deviation
        measures the sampler instead of the reuse.

        Args:
            obs (`Observation`):
                The observation, for the batch size and the device.

        Returns:
            `Tensor`: Noise in the shape, dtype and device [`run_action`] accepts.
        """
        ...

    def run_action(self, prefix: PrefixKV, obs: Observation, noise: Tensor | None) -> Tensor:
        """Run the action head over a prefix.

        Must not consume ``prefix``: the ``L0`` level replays the same cached prefix on later
        calls, so an action head that appends to it in place would make the second call attend
        over the first call's own output.

        Args:
            prefix (`PrefixKV`):
                Prefix KV from [`build_prefix`], possibly from an earlier call.
            obs (`Observation`):
                The observation.
            noise (`Tensor | None`):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: The action chunk, ``(B, chunk_size, action_dim)``.
        """
        ...

    def full(self, obs: Observation, noise: Tensor | None) -> Tensor:
        """Run the unmodified policy call. This is the reference path.

        Args:
            obs (`Observation`):
                The observation.
            noise (`Tensor | None`):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: The action chunk, ``(B, chunk_size, action_dim)``.
        """
        ...


# Policy type (the draccus-registered config name) -> "module:class" of its adapter, imported at
# call time so a policy's optional dependencies stay optional. Mirrors `policies.factory`.
_BUILTIN_ADAPTERS: dict[str, str] = {
    "pi05": "lerobot.inference.kv_reuse.adapters.pi05:PI05KVReuseAdapter",
    "smolvla": "lerobot.inference.kv_reuse.adapters.smolvla:SmolVLAKVReuseAdapter",
}

_ADAPTERS: dict[str, Callable[[Any], KVReuseAdapter]] = {}


def register_kv_reuse_adapter(policy_type: str, factory: Callable[[Any], KVReuseAdapter]) -> None:
    """Register an adapter factory for a policy type.

    Args:
        policy_type (`str`):
            The draccus-registered policy name, as in ``policy.config.type``.
        factory (`Callable[[Any], KVReuseAdapter]`):
            Called with the policy instance, returns its adapter.
    """
    _ADAPTERS[policy_type] = factory


def make_kv_reuse_adapter(policy: Any) -> KVReuseAdapter:
    """Build the adapter for a policy instance.

    Args:
        policy (`Any`):
            A policy whose config carries a registered ``type``.

    Returns:
        `KVReuseAdapter`: The adapter.

    Raises:
        TypeError: If the policy has no ``config.type``.
        NotImplementedError: If no adapter is registered for that policy type.
    """
    policy_type = getattr(getattr(policy, "config", None), "type", None)
    if not isinstance(policy_type, str):
        raise TypeError(
            f"{type(policy).__name__} has no config.type, so its KV reuse adapter cannot be "
            f"resolved. Pass `adapter=` explicitly."
        )
    if policy_type not in _ADAPTERS:
        target = _BUILTIN_ADAPTERS.get(policy_type)
        if target is None:
            raise NotImplementedError(
                f"no KV reuse adapter for policy type {policy_type!r}. Supported: "
                f"{sorted(set(_BUILTIN_ADAPTERS) | set(_ADAPTERS))}. Write one against "
                f"`KVReuseAdapter` and register it with `register_kv_reuse_adapter`."
            )
        module_path, class_name = target.split(":")
        _ADAPTERS[policy_type] = getattr(importlib.import_module(module_path), class_name)
    return _ADAPTERS[policy_type](policy)


__all__ = [
    "KVReuseAdapter",
    "Observation",
    "PrefixKV",
    "make_kv_reuse_adapter",
    "register_kv_reuse_adapter",
]
