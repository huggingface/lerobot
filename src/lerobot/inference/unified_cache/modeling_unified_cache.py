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

**The schedule is a function until you ask for a thread.** Without [`UnifiedCachePolicy.start`]
everything runs on the caller's thread and text advances only when the caller ticks, which is
deterministic and easy to reason about in a control loop. With it, text runs in the gaps between
decisions on a worker thread, which is the only arrangement where an action can arrive *during* a
text token and therefore the only one where the preemption is real.

**The adapter is three methods.** Build the prefix for a batch, run the action head over a prefix,
decode one token over a prefix. Each is the policy's own call graph cut at the prefix KV, so
nothing above the adapter knows which policy it is sharing, and the shared path is the unmodified
path with one copy of the prefix work removed.
"""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, NamedTuple, Self

import torch
from torch import Tensor

from .adapter import UnifiedCacheAdapter, check_adapter, make_unified_cache_adapter
from .prefix_store import PrefixStore
from .text_decode import TextRequest
from .worker import TickResult, UnifiedCacheWorker


class _Autocast(NamedTuple):
    """A caller's autocast state for one device type, captured so a worker thread can replay it.

    Args:
        device_type (`str`):
            The device type the state is for, e.g. ``"cuda"``.
        enabled (`bool`):
            Whether autocast was on.
        dtype (`torch.dtype`):
            The autocast dtype.
    """

    device_type: str
    enabled: bool
    dtype: torch.dtype

    def context(self) -> AbstractContextManager[Any]:
        """Enter this state.

        Returns:
            `AbstractContextManager[Any]`: ``torch.autocast`` with these settings.
        """
        return torch.autocast(device_type=self.device_type, dtype=self.dtype, enabled=self.enabled)


class UnifiedCachePolicy:
    """Wrap a policy so one frame's prefix serves the action head and text requests alike.

    Attribute access falls through to the wrapped policy, so an instance can stand in for one in
    a control loop. The methods defined here are the ones sharing has to intercept.

    Example:
        ```python
        >>> from lerobot.inference import UnifiedCachePolicy
        >>> from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        >>> policy = UnifiedCachePolicy(PI05Policy.from_pretrained("lerobot/pi05_libero"))  # doctest: +SKIP
        >>> action = policy.select_action(batch)  # doctest: +SKIP
        >>> request = policy.submit_text(prompt_ids, max_new_tokens=32)  # doctest: +SKIP
        >>> policy.worker.drain_text()  # doctest: +SKIP
        >>> request.tokens, policy.stats.summary()  # doctest: +SKIP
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
            policy (`Any`):
                The policy to wrap. Left unmodified.
            text_token_budget (`int`, *optional*, defaults to 8):
                Text tokens per tick. See
                [`~lerobot.inference.unified_cache.worker.UnifiedCacheWorker`].
            adapter (`UnifiedCacheAdapter | None`, *optional*):
                The model adapter. Resolved from ``policy.config.type`` when omitted.

        Raises:
            NotImplementedError: If no adapter is registered for the policy's type.
            TypeError: If ``adapter`` is missing one of the three stages.
        """
        self.policy = policy
        self.adapter: UnifiedCacheAdapter = (
            check_adapter(adapter) if adapter is not None else make_unified_cache_adapter(policy)
        )

        self.store = PrefixStore()
        self.worker = UnifiedCacheWorker(self.adapter, self.store, text_token_budget=text_token_budget)

        self._n_action_steps: int | None = getattr(getattr(policy, "config", None), "n_action_steps", None)
        self._action_queue: deque[Tensor] = deque()

    def __getattr__(self, name: str) -> Any:
        """Fall through to the wrapped policy.

        Args:
            name (`str`):
                Attribute name, not found on the wrapper itself.

        Returns:
            `Any`: The wrapped policy's attribute.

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

        Overridden rather than left to [`__getattr__`], which would return the *inner*
        policy: ``policy = policy.to(device)`` is how LeRobot's own rollout path prepares a
        policy, and falling through would silently rebind the name to the unwrapped policy and
        turn sharing off with no error.

        The published prefixes, the queued actions and any pending text were built on the old
        device and in the old dtype, so they are dropped. Stats are kept; a move is not an episode
        boundary. In threaded mode the move runs on the worker, between tokens: the parameters
        are never moved under a forward pass that is using them.

        Args:
            *args (`Any`):
                As [`torch.nn.Module.to`].
            **kwargs (`Any`):
                As [`torch.nn.Module.to`].

        Returns:
            `Self`: This wrapper.
        """

        def move() -> None:
            self.policy.to(*args, **kwargs)
            # Everything built so far lives on the old device and in the old dtype: the
            # published prefixes, the actions queued from them, and any text request still
            # reading one. Stats are kept; a move is not an episode boundary.
            self.worker.drop_text()
            self.store.clear()
            self._action_queue.clear()

        self._on_worker(move)
        return self

    def eval(self) -> Self:
        """Put the wrapped policy in eval mode, returning the wrapper. See [`to`].

        Returns:
            `Self`: This wrapper.
        """
        self.policy.eval()
        return self

    def train(self, mode: bool = True) -> Self:
        """Put the wrapped policy in train mode, returning the wrapper. See [`to`].

        Args:
            mode (`bool`, *optional*, defaults to `True`):
                Whether to enable training mode.

        Returns:
            `Self`: This wrapper.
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
        computing, and its reference has to come off a version that still exists. In threaded
        mode this runs on the worker, between tokens, so a request whose token is in flight is
        abandoned with the rest rather than finishing against a prefix that is gone.
        """

        def reset() -> None:
            self.worker.drop_text()
            self.store.clear()
            self._action_queue.clear()
            self.policy.reset()

        self._on_worker(reset)

    def drop_queued_actions(self) -> None:
        """Discard actions precomputed by earlier [`select_action`] calls."""
        self._action_queue.clear()
        self.policy.drop_queued_actions()

    def count_queued_actions(self) -> int:
        """Return how many actions are computed and waiting to be served.

        Returns:
            `int`: The length of this wrapper's queue. The wrapped policy's own queue stays empty,
            because this wrapper owns the chunking.
        """
        return len(self._action_queue)

    def select_action(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Select a single action, computing a fresh chunk when the queue is empty.

        The queue lives here rather than in the wrapped policy, because the policy's own
        ``select_action`` would call its own ``predict_action_chunk`` and never publish a prefix.

        Args:
            batch (`dict[str, Tensor]`):
                A batch as the policy's own ``select_action`` would receive it.
            noise (`Tensor | None`, *optional*):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: One action, ``(B, action_dim)``.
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

        The caller's autocast state travels with the job. Autocast is thread-local, so a caller
        that enables it (as ``SyncInferenceEngine`` does for ``use_amp``) and then switches to
        threaded mode would otherwise get a decision in a different precision. The text requests
        that read this decision's prefix decode under the same state, so their KV matches it.

        Args:
            batch (`dict[str, Tensor]`):
                A batch as the policy's own ``predict_action_chunk`` would receive it.
            noise (`Tensor | None`, *optional*):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: The action chunk, ``(B, chunk_size, action_dim)``.
        """
        autocast = self._autocast()
        self.worker.text_context = autocast.context if autocast is not None else contextlib.nullcontext
        future = self.worker.submit_action(lambda: self._decide(batch, noise, autocast))
        return self.worker.wait(future)

    def submit_text(self, prompt_ids: Tensor, max_new_tokens: int) -> TextRequest:
        """Queue a text request against the prefix the latest decision published.

        Args:
            prompt_ids (`Tensor`):
                Prompt token ids.
            max_new_tokens (`int`):
                How many tokens to emit.

        Returns:
            `TextRequest`: The queued request. In threaded mode the worker advances it; otherwise call
            [`tick`] or [`~lerobot.inference.unified_cache.worker.UnifiedCacheWorker.drain_text`].

        Raises:
            RuntimeError: If no decision has run yet, so there is no prefix to share.
        """
        return self.worker.submit_text(prompt_ids, max_new_tokens)

    def tick(self) -> TickResult:
        """Let queued text advance by up to one tick's budget.

        See [`~lerobot.inference.unified_cache.worker.UnifiedCacheWorker.tick`] for the schedule.
        This is where text runs in a single-threaded control loop: call it in the gap between
        decisions, and it does nothing when nothing is queued.

        Returns:
            `TickResult`: What the tick did.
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
    def _decide(self, batch: dict[str, Tensor], noise: Tensor | None, autocast: _Autocast | None) -> Tensor:
        """Run one decision on the worker and publish the prefix it used.

        Decorated here rather than on [`predict_action_chunk`], because grad mode is
        thread-local and this body runs on the worker thread; autocast is replayed for the same
        reason.

        Args:
            batch (`dict[str, Tensor]`):
                The batch.
            noise (`Tensor | None`):
                Starting sample of the denoising loop, or ``None``.
            autocast (`_Autocast | None`):
                The caller's autocast state, or ``None`` if it could not be read.

        Returns:
            `Tensor`: The action chunk.
        """
        if getattr(self.policy, "training", False):
            # The policy's own ``predict_action_chunk`` begins with ``self.eval()``. The staged path
            # bypasses it, so a policy built from its config rather than ``from_pretrained`` would
            # otherwise run the prefix in training mode.
            self.policy.eval()
        with autocast.context() if autocast is not None else contextlib.nullcontext():
            prefix = self.adapter.prefill(batch)
            self.store.publish(prefix)
            return self.adapter.run_action(prefix, batch, noise)

    def _autocast(self) -> _Autocast | None:
        """Read the caller's autocast state for the policy's device type.

        Returns:
            `_Autocast | None`: The state, or ``None`` if the policy has no parameters or the
            device type has no autocast.
        """
        try:
            device_type = next(self.policy.parameters()).device.type
            return _Autocast(
                device_type, torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)
            )
        except (StopIteration, AttributeError, RuntimeError, TypeError):
            return None

    def _on_worker(self, fn: Callable[[], None]) -> None:
        """Run housekeeping that must not overlap a forward pass.

        Inline, nothing is in flight and ``fn`` just runs. In threaded mode it goes through the
        worker's queue, so it runs between tokens; from the worker thread itself it runs inline,
        since that is already between tokens.

        Args:
            fn (`Callable[[], None]`):
                The housekeeping.
        """
        if self.worker.running and not self.worker.on_worker_thread():
            self.worker.wait(self.worker.submit_action(fn, record=False))
        else:
            fn()

    def __repr__(self) -> str:
        """Return a one-line summary naming the wrapped policy and the text budget.

        Returns:
            `str`: The representation.
        """
        return (
            f"{type(self).__name__}({type(self.policy).__name__}, "
            f"text_token_budget={self.worker.text_token_budget})"
        )


__all__ = ["UnifiedCachePolicy"]
