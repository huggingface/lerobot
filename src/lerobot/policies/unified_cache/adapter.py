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

A policy that already has a
:class:`~lerobot.policies.kv_reuse.adapter.KVReuseAdapter` has four of the five stages this needs
— split an observation, embed the cameras, build the prefix, run the action head over it. Sharing
a prefix adds exactly one: decode a text token against a prefix somebody else built. So this
protocol is that one method on top of the existing adapter, and the registry is the existing
registry; a policy supports both features or neither, and there is one adapter per policy either
way.
"""

from __future__ import annotations

from typing import Any, Protocol

from torch import Tensor

from lerobot.policies.kv_reuse.adapter import KVReuseAdapter, PrefixKV, make_kv_reuse_adapter


class UnifiedCacheAdapter(KVReuseAdapter, Protocol):
    """A :class:`~lerobot.policies.kv_reuse.adapter.KVReuseAdapter` that can also decode text."""

    def text_step(self, prefix: PrefixKV, text_kv: Any, token_ids: Tensor) -> tuple[Tensor, Any]:
        """Run one decode step over a prefix, leaving the prefix unchanged.

        The prefix is shared: the action head reads it on this frame and other requests may be
        decoding against it at the same time. An implementation that let the attention layers
        append into it — which is what a plain KV cache object does when handed to a transformer —
        would corrupt both. Hence the two-cache signature: the prefix goes in read-only and this
        request's own keys and values come back out separately.

        Args:
            prefix: Prefix KV from :meth:`~lerobot.policies.kv_reuse.adapter.KVReuseAdapter.build_prefix`.
            text_kv: This request's KV block from the previous step, or ``None`` on the first.
            token_ids: Tokens to feed, ``(B, n)``. The whole prompt on the first step, then one
                token per step.

        Returns:
            ``(logits, text_kv)`` — next-token logits over the vocabulary for the last position,
            ``(B, vocab_size)``, and this request's KV block extended by ``token_ids``. The block
            must not alias the prefix, since it outlives nothing else and the prefix outlives it.
        """
        ...


def require_text_decode(adapter: Any) -> UnifiedCacheAdapter:
    """Check that an adapter can decode text, and return it.

    Args:
        adapter: Any adapter.

    Returns:
        The same adapter.

    Raises:
        NotImplementedError: If it has no ``text_step``. That is a supported policy missing one
            method rather than an unsupported policy, so it is worth saying differently.
    """
    if not hasattr(adapter, "text_step"):
        raise NotImplementedError(
            f"{type(adapter).__name__} has no text_step(), so this policy's prefix cannot be "
            f"shared with a text consumer. Add it to the adapter — see `UnifiedCacheAdapter`."
        )
    return adapter


def make_unified_cache_adapter(policy: Any) -> UnifiedCacheAdapter:
    """Build the adapter for a policy instance, from the inter-frame reuse registry.

    Args:
        policy: A policy whose config carries a registered ``type``.

    Returns:
        The adapter.

    Raises:
        NotImplementedError: If no adapter is registered for that policy type, or the registered
            one cannot decode text.
        TypeError: If the policy has no ``config.type``.
    """
    return require_text_decode(make_kv_reuse_adapter(policy))


__all__ = ["UnifiedCacheAdapter", "make_unified_cache_adapter", "require_text_decode"]
