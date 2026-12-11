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

"""One prefix per frame, shared by the action head and every text consumer.

A VLA on a robot is often asked two things about the same camera frame: what to do, and what it is
looking at. Run as separate calls, each embeds the images and prefills the prefix for itself — the
same arithmetic, twice, over bytes that are identical — and whichever call arrived first owns the
device until it finishes, so a 32-token answer can sit in front of the next action.

This wrapper builds the prefix once per decision, publishes it, and lets text requests decode
against it. The action path is unchanged work on the same path; what goes away is the duplicate
prefill, and what gets bounded is how long an action can be made to wait.

Three decisions worth stating:

**The action path owns the prefix; text only reads it.** The prefix is published by the decision
that built it, and a text request takes a reference to the version that was current when it was
*submitted*. A question asked on frame N is answered about frame N even if it gets no token until
frame N+3 — binding late would answer about a different frame, which is a wrong answer rather than
an error.

**The schedule is a function until you ask for a thread.** Without :meth:`UnifiedCachePolicy.start`
everything runs on the caller's thread and text advances only when the caller ticks, which is
deterministic and easy to reason about in a control loop. With it, text runs in the gaps between
decisions on a worker thread, which is the only arrangement where an action can arrive *during* a
text token and therefore the only one where the preemption is real.

**It composes with inter-frame reuse instead of duplicating it.** Handed a
:class:`~lerobot.policies.kv_reuse.modeling_kv_reuse.KVReusePolicy`, this delegates the decision to
it and publishes whichever prefix that call ended up using — rebuilt or replayed. The two
optimisations overlap, though: both remove prefix work, so stacking them is worth much less than
the product of the two.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Self

import torch
from torch import Tensor

from lerobot.policies.kv_reuse.modeling_kv_reuse import KVReusePolicy

from .adapter import UnifiedCacheAdapter, make_unified_cache_adapter, require_text_decode
from .prefix_store import PrefixStore
from .text_decode import TextRequest
from .worker import TickResult, UnifiedCacheWorker


class UnifiedCachePolicy:
    """Wrap a policy so one frame's prefix serves the action head and text requests alike.

    Attribute access falls through to the wrapped policy, so an instance can stand in for one in
    a control loop. The methods defined here are the ones sharing has to intercept.

    Example:
        ```python
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.policies.unified_cache import UnifiedCachePolicy

        policy = UnifiedCachePolicy(PI05Policy.from_pretrained("lerobot/pi05_libero"))

        action = policy.select_action(batch)  # builds and publishes this frame's prefix
        request = policy.submit_text(prompt_ids, max_new_tokens=32)  # reads that same prefix
        policy.worker.drain_text()
        print(request.tokens, policy.stats.summary())
        ```

    Note:
        A batch-1 serving wrapper. The prefix is one tensor for the whole batch and a text request
        decodes one stream, so a batched prefix is shared as its element 0.
    """

    def __init__(
        self,
        policy: Any,
        *,
        text_token_budget: int = 8,
        adapter: UnifiedCacheAdapter | None = None,
    ) -> None:
        """Install the shared-prefix layer around a policy.

        Args:
            policy: The policy to wrap, or a
                :class:`~lerobot.policies.kv_reuse.modeling_kv_reuse.KVReusePolicy` wrapping one.
                Left unmodified either way.
            text_token_budget: Text tokens per tick. See
                :class:`~lerobot.policies.unified_cache.worker.UnifiedCacheWorker`.
            adapter: The model adapter. Resolved from ``policy.config.type`` when omitted.

        Raises:
            NotImplementedError: If the policy has no adapter, or its adapter cannot decode text.
        """
        self.policy = policy
        self._reuse = policy if isinstance(policy, KVReusePolicy) else None

        if adapter is not None:
            self.adapter: UnifiedCacheAdapter = require_text_decode(adapter)
        elif self._reuse is not None:
            # Share the reuse wrapper's own adapter: one adapter per policy, and the prefix this
            # publishes has to be the one that adapter built.
            self.adapter = require_text_decode(self._reuse.adapter)
        else:
            self.adapter = make_unified_cache_adapter(policy)

        self.store = PrefixStore()
        self.worker = UnifiedCacheWorker(self.adapter, self.store, text_token_budget=text_token_budget)

        self._n_action_steps: int | None = getattr(getattr(policy, "config", None), "n_action_steps", None)
        self._action_queue: deque[Tensor] = deque()

    def __getattr__(self, name: str) -> Any:
        """Fall through to the wrapped policy.

        Args:
            name: Attribute name, not found on the wrapper itself.

        Returns:
            The wrapped policy's attribute.

        Raises:
            AttributeError: If the wrapped policy does not have it either, or if the wrapper is
                not yet initialised.
        """
        try:
            policy = self.__dict__["policy"]
        except KeyError:  # during __init__, or after a failed one
            raise AttributeError(name) from None
        return getattr(policy, name)

    def to(self, *args: Any, **kwargs: Any) -> Self:
        """Move or cast the wrapped policy, returning the wrapper.

        Overridden rather than left to :meth:`__getattr__`, which would return the *inner*
        policy: ``policy = policy.to(device)`` is how LeRobot's own rollout path prepares a
        policy, and falling through would silently rebind the name to the unwrapped policy and
        turn sharing off with no error.

        Args:
            *args: As :meth:`torch.nn.Module.to`.
            **kwargs: As :meth:`torch.nn.Module.to`.

        Returns:
            This wrapper.
        """
        self.policy.to(*args, **kwargs)
        return self

    def eval(self) -> Self:
        """Put the wrapped policy in eval mode, returning the wrapper. See :meth:`to`.

        Returns:
            This wrapper.
        """
        self.policy.eval()
        return self

    def train(self, mode: bool = True) -> Self:
        """Put the wrapped policy in train mode, returning the wrapper. See :meth:`to`.

        Args:
            mode: Whether to enable training mode.

        Returns:
            This wrapper.
        """
        self.policy.train(mode)
        return self

    @property
    def stats(self) -> Any:
        """The worker's counters."""
        return self.worker.stats

    @property
    def prefills(self) -> int:
        """Prefixes actually built and published — one per decision, not one per consumer."""
        return self.store.published

    def reset(self) -> None:
        """Reset at an episode boundary, abandoning pending text and dropping every prefix.

        Text first, then the store: a request about the previous scene has no answer worth
        computing, and its reference has to come off a version that still exists.
        """
        self.worker.drop_text()
        self.store.clear()
        self._action_queue.clear()
        self.policy.reset()

    def drop_queued_actions(self) -> None:
        """Discard actions precomputed by earlier :meth:`select_action` calls."""
        self._action_queue.clear()
        self.policy.drop_queued_actions()

    def count_queued_actions(self) -> int:
        """Return how many actions are computed and waiting to be served.

        Returns:
            The length of this wrapper's queue. The wrapped policy's own queue stays empty,
            because this wrapper owns the chunking.
        """
        return len(self._action_queue)

    def select_action(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Select a single action, computing a fresh chunk when the queue is empty.

        The queue lives here rather than in the wrapped policy, because the policy's own
        ``select_action`` would call its own ``predict_action_chunk`` and never publish a prefix.

        Args:
            batch: A batch as the policy's own ``select_action`` would receive it.
            noise: Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            One action, ``(B, action_dim)``.
        """
        if not self._action_queue:
            actions = self.predict_action_chunk(batch, noise=noise)
            steps = self._n_action_steps or actions.shape[1]
            self._action_queue.extend(actions[:, :steps].transpose(0, 1))
        return self._action_queue.popleft()

    def predict_action_chunk(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Predict a chunk of actions, publishing the prefix it used.

        Submitted to the worker rather than run here, so that an action preempts any text token
        in flight and is charged a measured wait rather than an assumed one. In threaded mode this
        also keeps the device single-threaded: the caller submits and blocks.

        Args:
            batch: A batch as the policy's own ``predict_action_chunk`` would receive it.
            noise: Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            The action chunk, ``(B, chunk_size, action_dim)``.
        """
        future = self.worker.submit_action(lambda: self._decide(batch, noise))
        return self.worker.wait(future)

    def submit_text(self, prompt_ids: Tensor, max_new_tokens: int) -> TextRequest:
        """Queue a text request against the prefix the latest decision published.

        Args:
            prompt_ids: Prompt token ids.
            max_new_tokens: How many tokens to emit.

        Returns:
            The queued request. In threaded mode the worker advances it; otherwise call
            :meth:`tick` or :meth:`~lerobot.policies.unified_cache.worker.UnifiedCacheWorker.drain_text`.

        Raises:
            RuntimeError: If no decision has run yet, so there is no prefix to share.
        """
        return self.worker.submit_text(prompt_ids, max_new_tokens)

    def tick(self) -> TickResult:
        """Let queued text advance by up to one tick's budget. See
        :meth:`~lerobot.policies.unified_cache.worker.UnifiedCacheWorker.tick`.

        This is where text runs in a single-threaded control loop: call it in the gap between
        decisions, and it does nothing when nothing is queued.

        Returns:
            What the tick did.
        """
        return self.worker.tick()

    def start(self) -> None:
        """Run the schedule on a worker thread, so text advances between decisions by itself."""
        self.worker.start()

    def stop(self) -> None:
        """Stop the worker thread, returning to ticking on the caller's thread."""
        self.worker.stop()

    def __enter__(self) -> Self:
        """Start the worker thread."""
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Stop the worker thread."""
        self.stop()

    @torch.no_grad()
    def _decide(self, batch: dict[str, Tensor], noise: Tensor | None) -> Tensor:
        """Run one decision on the worker and publish the prefix it used.

        Decorated here rather than on :meth:`predict_action_chunk`, because grad mode is
        thread-local and this body runs on the worker thread.

        Args:
            batch: The batch.
            noise: Starting sample of the denoising loop, or ``None``.

        Returns:
            The action chunk.
        """
        if self._reuse is not None:
            # Inter-frame reuse decides what to rebuild; whatever prefix the call ended up using
            # is this frame's prefix, replayed or fresh. `publish` is identity-idempotent, so a
            # replayed one does not mint a version or count as a prefill.
            actions = self._reuse.predict_action_chunk(batch, noise=noise)
            prefix = self._reuse.cache.prefix()
            if prefix is not None:
                self.store.publish(prefix)
            return actions

        obs = self.adapter.to_obs(batch)
        prefix = self.adapter.build_prefix(self.adapter.embed_views(obs), obs)
        self.store.publish(prefix)
        return self.adapter.run_action(prefix, obs, noise)

    def __repr__(self) -> str:
        """Return a one-line summary naming the wrapped policy and the text budget.

        Returns:
            The representation.
        """
        return (
            f"{type(self).__name__}({type(self.policy).__name__}, "
            f"text_token_budget={self.worker.text_token_budget})"
        )


__all__ = ["UnifiedCachePolicy"]
