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

"""Greedy text decode over a prefix the action head is also reading.

Two properties here are load-bearing, and both are the reason this is a separate step rather than
a call into the policy's own ``generate``:

**The shared prefix is read, never written.** The adapter returns the request's own KV block
separately, and the request owns nothing else. A decode that appended into the shared prefix would
corrupt the next action call on the same frame — so the two KV regions live in different objects,
which makes that impossible rather than merely unlikely.

**One token is the unit of preemption.** [`decode_one`] runs exactly one forward pass, so the
scheduler can check for a pending action between any two tokens. That is what turns "text does not
delay actions" into a bounded, measurable wait instead of an assertion.

Greedy rather than sampled, because the property that makes sharing safe — a shared prefix decodes
to the same tokens as a privately built one — has to be checkable, and a sampler would make that
test measure the RNG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor


@dataclass
class TextRequest:
    """One text task bound to one frame's prefix.

    Args:
        prompt_ids (`Tensor`):
            Prompt token ids, ``(B, prompt_len)`` or ``(prompt_len,)``.
        max_new_tokens (`int`):
            How many tokens to emit.
        id (`int`, *optional*, defaults to 0):
            Caller-assigned identifier, echoed back untouched.
        tokens (`list[int]`, *optional*):
            Emitted token ids, appended as they are decoded.
        done (`bool`, *optional*, defaults to `False`):
            Whether the request has emitted its last token.
        prefix_version (`int`, *optional*, defaults to 0):
            The prefix version this request reads, assigned on submission. ``0`` while
            unsubmitted.
        prefix (`Any`, *optional*):
            The held [`~lerobot.inference.unified_cache.prefix_store.PrefixVersion`].
            Scheduler state; dropped on completion.
        text_kv (`Any`, *optional*):
            This request's own KV block — its tokens only, never the prefix's. Scheduler
            state; dropped on completion.
        error (`BaseException | None`, *optional*):
            What the decode raised, if it failed. A failed request is ``done`` with ``pending``
            tokens still owed, like a dropped one, and this says why.
    """

    prompt_ids: Tensor
    max_new_tokens: int
    id: int = 0
    tokens: list[int] = field(default_factory=list)
    done: bool = False
    prefix_version: int = 0
    prefix: Any = None
    text_kv: Any = None
    error: BaseException | None = None

    def __post_init__(self) -> None:
        """Reject a budget that would make the request complete without ever being scheduled.

        Raises:
            ValueError: If ``max_new_tokens`` is not positive.
        """
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {self.max_new_tokens}")

    @property
    def pending(self) -> int:
        """How many tokens are still owed."""
        return max(0, self.max_new_tokens - len(self.tokens))


@torch.no_grad()
def decode_one(adapter: Any, prefix: Any, request: TextRequest) -> int:
    """Emit one token for ``request``, reading ``prefix`` without modifying it.

    The first call feeds the whole prompt — one forward over ``prompt_len`` positions, the
    request's own small prefill — and later calls feed only the token just emitted.

    Decorated here rather than at the wrapper's public entry points, because grad mode is
    thread-local: this runs on the worker thread, where a decorator on the caller's side has no
    effect, and a decode building a graph would hold every step's activations alive.

    Args:
        adapter (`Any`):
            A [`~lerobot.inference.unified_cache.adapter.UnifiedCacheAdapter`].
        prefix (`Any`):
            The shared prefix KV, in the adapter's layout.
        request (`TextRequest`):
            The request. Its ``tokens`` and ``text_kv`` are updated in place.

    Returns:
        `int`: The token id just emitted.
    """
    ids = request.prompt_ids if request.text_kv is None else _next_ids(request)
    logits, request.text_kv = adapter.text_step(prefix, request.text_kv, ids)

    # Element 0 of a batched prefix: a request decodes one token stream even when the policy is
    # running a batch, which is the batch-1 serving case this wrapper is for.
    flat = logits.reshape(logits.shape[0], -1) if logits.ndim > 2 else logits
    token = int(flat[0].argmax())

    request.tokens.append(token)
    return token


def _next_ids(request: TextRequest) -> Tensor:
    """Return the last emitted token as ids matching the prompt's dtype, device and batch width.

    Args:
        request (`TextRequest`):
            The request.

    Returns:
        `Tensor`: The ids, ``(B, 1)``.
    """
    like = request.prompt_ids
    ids = like.new_full((1, 1), request.tokens[-1])
    return ids if like.ndim == 1 or like.shape[0] == 1 else ids.expand(like.shape[0], 1)


__all__ = ["TextRequest", "decode_one"]
