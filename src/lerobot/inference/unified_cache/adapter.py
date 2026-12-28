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

"""The boundary between the shared-prefix scheduler and any one VLA.

Sharing a prefix needs three things from a policy, and nothing else: build the prefix for a batch,
run the action head over a prefix somebody built, and decode one text token over a prefix somebody
built. Each is the policy's own call graph cut at the prefix KV, so the adapter delegates to the
policy's methods rather than re-implementing them; that is what makes the shared path bit-identical
to the unmodified one. Nothing above this module knows which policy it is sharing.

Adapters are resolved from the policy's draccus-registered ``type``. The built-in ones are imported
at call time, so a policy's optional dependencies stay optional; a third-party policy registers
its own with [`register_unified_cache_adapter`].
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Protocol

from torch import Tensor

Prefix = Any
"""A prefix KV in the adapter's own layout. Opaque to everything above the adapter."""


class UnifiedCacheAdapter(Protocol):
    """One policy's call graph, cut at the prefix KV."""

    def prefill(self, batch: dict) -> Prefix:
        """Build the prefix KV for a batch, doing the policy's own preprocessing.

        This is the expensive stage the wrapper runs once per decision and shares. It has to be the
        policy's own path — the same image preprocessing, embeddings and prefix forward — or the
        prefix the text consumer reads would differ from the one the action head would have built.

        Args:
            batch (`dict`):
                A batch as the policy's own ``predict_action_chunk`` would receive it.

        Returns:
            `Prefix`: The prefix KV, in this adapter's own layout.
        """
        ...

    def run_action(self, prefix: Prefix, batch: dict, noise: Tensor | None) -> Tensor:
        """Run the action head over a prefix, exactly as the policy's own call would.

        Must not modify ``prefix``: it is shared with text requests that may still be reading it.

        Args:
            prefix (`Prefix`):
                Prefix KV from [`prefill`].
            batch (`dict`):
                The batch ``prefix`` was built from, for policies whose action head reads state or
                other inputs outside the prefix.
            noise (`Tensor | None`):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: The action chunk, ``(B, chunk_size, action_dim)``.
        """
        ...

    def text_step(self, prefix: Prefix, text_kv: Any, token_ids: Tensor) -> tuple[Tensor, Any]:
        """Run one decode step over a prefix, leaving the prefix unchanged.

        The prefix is shared: the action head reads it on this frame and other requests may be
        decoding against it at the same time. An implementation that let the attention layers
        append into it — which is what a plain KV cache object does when handed to a transformer —
        would corrupt both. Hence the two-cache signature: the prefix goes in read-only and this
        request's own keys and values come back out separately.

        Args:
            prefix (`Prefix`):
                Prefix KV from [`prefill`].
            text_kv (`Any`):
                This request's KV block from the previous step, or ``None`` on the first.
            token_ids (`Tensor`):
                Tokens to feed, ``(B, n)``. The whole prompt on the first step, then one token per
                step.

        Returns:
            `tuple[Tensor, Any]`: ``(logits, text_kv)`` — next-token logits over the vocabulary for
            the last position, ``(B, vocab_size)``, and this request's KV block extended by
            ``token_ids``. The block must not alias the prefix, since it outlives nothing else and
            the prefix outlives it.
        """
        ...


_STAGES = ("prefill", "run_action", "text_step")

# Policy type (the draccus-registered config name) -> "module:class" of its adapter, imported at
# call time so a policy's optional dependencies stay optional. Mirrors `policies.factory`.
_BUILTIN_ADAPTERS: dict[str, str] = {
    "pi05": "lerobot.inference.unified_cache.adapters.pi05:PI05UnifiedCacheAdapter",
}

_ADAPTERS: dict[str, Callable[[Any], UnifiedCacheAdapter]] = {}


def register_unified_cache_adapter(policy_type: str, factory: Callable[[Any], UnifiedCacheAdapter]) -> None:
    """Register an adapter factory for a policy type.

    Args:
        policy_type (`str`):
            The draccus-registered policy name, as in ``policy.config.type``.
        factory (`Callable[[Any], UnifiedCacheAdapter]`):
            Called with the policy instance, returns its adapter.
    """
    _ADAPTERS[policy_type] = factory


def check_adapter(adapter: Any) -> UnifiedCacheAdapter:
    """Check that an object implements every stage of [`UnifiedCacheAdapter`], and return it.

    Args:
        adapter (`Any`):
            The candidate adapter.

    Returns:
        `UnifiedCacheAdapter`: The same object.

    Raises:
        TypeError: If a stage is missing. Named here rather than as an ``AttributeError`` at the
            first token, which could be many decisions later.
    """
    missing = [stage for stage in _STAGES if not callable(getattr(adapter, stage, None))]
    if missing:
        raise TypeError(
            f"{type(adapter).__name__} is missing {', '.join(missing)}(); a unified-cache adapter "
            f"needs prefill, run_action and text_step. See `UnifiedCacheAdapter`."
        )
    return adapter


def make_unified_cache_adapter(policy: Any) -> UnifiedCacheAdapter:
    """Build the adapter for a policy instance.

    Args:
        policy (`Any`):
            A policy whose config carries a registered ``type``.

    Returns:
        `UnifiedCacheAdapter`: The adapter.

    Raises:
        TypeError: If the policy has no ``config.type``.
        NotImplementedError: If no adapter is registered for that policy type.
    """
    policy_type = getattr(getattr(policy, "config", None), "type", None)
    if policy_type is None:
        raise TypeError(f"{type(policy).__name__} has no config.type to resolve an adapter from")

    factory = _ADAPTERS.get(policy_type)
    if factory is None:
        spec = _BUILTIN_ADAPTERS.get(policy_type)
        if spec is None:
            supported = sorted({*_BUILTIN_ADAPTERS, *_ADAPTERS})
            raise NotImplementedError(
                f"no unified-cache adapter for policy type {policy_type!r}; supported: {supported}. "
                f"Register one with register_unified_cache_adapter()."
            )
        module_name, class_name = spec.split(":")
        factory = getattr(importlib.import_module(module_name), class_name)
    return check_adapter(factory(policy))


__all__ = [
    "Prefix",
    "UnifiedCacheAdapter",
    "check_adapter",
    "make_unified_cache_adapter",
    "register_unified_cache_adapter",
]
