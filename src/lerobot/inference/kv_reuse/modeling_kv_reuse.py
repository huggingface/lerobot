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

"""Inter-frame KV cache reuse, as a wrapper around any policy that has an adapter.

A VLA rebuilds its whole prefix on every decision, and most of that prefix is image tokens from
cameras that barely moved since the last decision. One call here does: split the batch, ask each
camera whether it moved, compare the non-image prefix inputs, pick a level, run only what that
level needs, publish what it computed. The levels are
:class:`~lerobot.inference.kv_reuse.planner.ReuseLevel`'s business and the model-specific work is
the adapter's, a :class:`~lerobot.inference.kv_reuse.adapter.KVReuseAdapter`; what lives here is
the bookkeeping, which is where the ways to get this subtly wrong are concentrated.

Three decisions in this module are load-bearing and are not obvious:

**The cached frame is never re-based on a reuse hit.**
    :attr:`~lerobot.inference.kv_reuse.cache.ViewEntry.image` is always the frame the cached vision
    tokens were actually computed from, not the most recent frame seen. If it were re-based, a
    camera drifting by just under ``tau`` on every call would be reused forever while its true
    deviation from the cached features grew without bound, and ``tau`` would stop bounding
    anything.

**Reuse is all-or-nothing per call, never per batch element.**
    The prefix KV is one tensor for the whole batch, so "reuse for element 0 only" is not
    expressible. Any element that moved forces the whole call to recompute.

**``off`` is a true bypass.**
    It calls the policy directly and touches neither the cache nor the frame check, because it is
    the number every speedup is divided by: a baseline carrying any of the treatment's bookkeeping
    would overstate the gain.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Self

import torch
from torch import Tensor

from .adapter import KVReuseAdapter, Observation, PrefixKV, make_kv_reuse_adapter
from .cache import ReuseCache, ViewEntry
from .configuration_kv_reuse import KVReuseConfig
from .frame_check import CameraDecision, check_camera
from .planner import ReuseLevel, plan_level


@dataclass
class KVReuseStats:
    """What reuse did, accumulated over a run.

    Plain counters: nothing here reads the clock or synchronises the accelerator, so collecting
    them does not perturb what they describe.

    Attributes:
        calls: Chunk calls served.
        levels: How many calls took each :class:`~lerobot.inference.kv_reuse.planner.ReuseLevel`,
            keyed by the level's value.
        forced_refreshes: Calls that recomputed because a refresh was owed.
        cameras_checked: Camera checks performed, summed over calls, excluding
            :attr:`~lerobot.inference.kv_reuse.adapter.KVReuseAdapter.padded_cameras`.
        cameras_reused: Those checks that came out reusable. Padded cameras are left out of both
            counts deliberately: one is a constant image and matches forever, so counting it
            would overstate the vision-skip rate by a camera's worth.
        max_patch_delta: Worst patch delta observed per camera, in uint8 levels. Compare against
            the ``tau`` in force: a value far below it means ``tau`` has room, a value hugging it
            means the gate is deciding on noise.
        rel_rms: One relative-RMS deviation from the reference path per verification call, in the
            order they ran. Empty unless ``verify_every`` is set.
        max_abs: The matching maximum absolute deviations.
    """

    calls: int = 0
    levels: Counter[str] = field(default_factory=Counter)
    forced_refreshes: int = 0
    cameras_checked: int = 0
    cameras_reused: int = 0
    max_patch_delta: dict[str, float] = field(default_factory=dict)
    rel_rms: list[float] = field(default_factory=list)
    max_abs: list[float] = field(default_factory=list)

    @property
    def reuse_rate(self) -> float:
        """Fraction of camera checks that came out reusable.

        Returns:
            A value in ``[0, 1]``, or ``0.0`` before any check has run.
        """
        if self.cameras_checked == 0:
            return 0.0
        return self.cameras_reused / self.cameras_checked

    def summary(self) -> dict[str, Any]:
        """Return a flat, JSON-serialisable summary.

        Returns:
            The counters, the reuse rate, and the worst verified deviation, or ``None`` for the
            last of those when no verification ran.
        """
        return {
            "calls": self.calls,
            "levels": dict(self.levels),
            "forced_refreshes": self.forced_refreshes,
            "reuse_rate": self.reuse_rate,
            "cameras_reused": self.cameras_reused,
            "cameras_checked": self.cameras_checked,
            "max_patch_delta": dict(self.max_patch_delta),
            "verifications": len(self.rel_rms),
            "rel_rms_max": max(self.rel_rms) if self.rel_rms else None,
            "max_abs_max": max(self.max_abs) if self.max_abs else None,
        }


class KVReusePolicy:
    """Wrap a policy so that unchanged camera views are not re-encoded on every call.

    Attribute access falls through to the wrapped policy, so an instance can stand in for one in
    a control loop: ``config``, ``to``, ``eval`` and the rest keep working. The reuse settings
    live under :attr:`reuse_config`, so they never shadow the policy's own ``config``. The
    methods defined here are the ones reuse has to intercept.

    Example:
        ```python
        from lerobot.inference import KVReuseConfig, KVReusePolicy
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        policy = PI05Policy.from_pretrained("lerobot/pi05_libero")
        policy = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact"))

        action = policy.select_action(batch)
        print(policy.stats.summary())
        ```

    Note:
        Reuse assumes a frame is the unit of inference. It is therefore rejected for checkpoints
        that keep an observation history, and for real-time chunking, which conditions a chunk on
        the previous one; the adapter raises in both cases.
    """

    def __init__(
        self,
        policy: Any,
        config: KVReuseConfig | None = None,
        *,
        adapter: KVReuseAdapter | None = None,
    ) -> None:
        """Install the reuse layer around a policy.

        Args:
            policy: The policy to wrap. Left unmodified.
            config: Reuse settings. Defaults to :class:`KVReuseConfig`'s own defaults, which
                never approximate.
            adapter: The model adapter. Resolved from ``policy.config.type`` when omitted.

        Raises:
            NotImplementedError: If no adapter is registered for this policy type.
        """
        self.policy = policy
        self.reuse_config = config if config is not None else KVReuseConfig()
        self.adapter = adapter if adapter is not None else make_kv_reuse_adapter(policy)
        self.cache = ReuseCache()
        self.stats = KVReuseStats()

        self._n_action_steps: int | None = getattr(getattr(policy, "config", None), "n_action_steps", None)
        self._action_queue: deque[Tensor] = deque()
        self._since_full = 0
        self._force_next = False
        self._prefix_ids: Tensor | None = None
        self._task_ids: tuple[str, ...] | None = None
        self._last_level: ReuseLevel | None = None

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
        module: ``policy = policy.to(device)`` is how LeRobot's own rollout path prepares a
        policy, and falling through would silently rebind the name to the unwrapped policy and
        turn reuse off with no error.

        Cached vision tokens, the prefix KV and any queued actions were built on the old device
        and in the old dtype, so they are dropped: the next call rebuilds rather than comparing a
        cached frame against one that lives somewhere else. Stats are kept; a move is not an
        episode boundary.

        Args:
            *args: As :meth:`torch.nn.Module.to`.
            **kwargs: As :meth:`torch.nn.Module.to`.

        Returns:
            This wrapper.
        """
        self.policy.to(*args, **kwargs)
        self.cache.clear()
        self._action_queue.clear()
        self._since_full = 0
        self._prefix_ids = None
        self._task_ids = None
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

        Reuse is an inference-time optimisation and is not used by the training step, which calls
        ``forward`` and so bypasses the wrapper; this exists so that the save/restore of a
        training flag around an eval does not drop the wrapper.

        Args:
            mode: Whether to enable training mode.

        Returns:
            This wrapper.
        """
        self.policy.train(mode)
        return self

    @property
    def last_level(self) -> ReuseLevel | None:
        """The level the most recent call took, or ``None`` before the first call."""
        return self._last_level

    def reset(self) -> None:
        """Reset at an episode boundary, dropping the cache and every comparison baseline.

        Without this, the first frame of a new episode would be compared against the last frame
        of the previous one: a different scene, and often a visually similar one, so the hit would
        be plausible and wrong.
        """
        self.policy.reset()
        self.cache.clear()
        self._action_queue.clear()
        self._since_full = 0
        self._force_next = False
        self._prefix_ids = None
        self._task_ids = None
        self._last_level = None

    def drop_queued_actions(self) -> None:
        """Discard actions precomputed by earlier :meth:`select_action` calls.

        Also forces the next call to recompute in full. The caller is signalling that the
        conditioning changed; anything the adapter does not surface as a state or task change
        would otherwise be served from cache.
        """
        self._action_queue.clear()
        self._force_next = True
        self.policy.drop_queued_actions()

    def count_queued_actions(self) -> int:
        """Return how many actions are computed and waiting to be served.

        Returns:
            The length of this wrapper's queue. The wrapped policy's own queue stays empty,
            because reuse owns the chunking.
        """
        return len(self._action_queue)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Select a single action, computing a fresh chunk when the queue is empty.

        The queue lives here rather than in the wrapped policy, because the policy's own
        ``select_action`` would call its own ``predict_action_chunk`` and bypass reuse entirely.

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

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Predict a chunk of actions, reusing whatever this frame allows.

        Args:
            batch: A batch as the policy's own ``predict_action_chunk`` would receive it.
            noise: Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            The action chunk, ``(B, chunk_size, action_dim)``.
        """
        if self.reuse_config.reuse_mode == "off":
            actions = self.policy.predict_action_chunk(batch, noise=noise)
            self.stats.calls += 1
            self.stats.levels[ReuseLevel.FULL.value] += 1
            self._last_level = ReuseLevel.FULL
            return actions

        self.stats.calls += 1
        self._since_full += 1

        obs = self.adapter.to_obs(batch)
        if noise is None and self._verification_due():
            # The reference re-run in `_verify` must see the same sample as this call, or the
            # recorded deviation measures the sampler instead of the reuse. Drawn through the
            # adapter so it is the model's own shape, on the model's own device.
            noise = self.adapter.sample_noise(obs)
        cameras = self._check_cameras(obs)
        refresh_due = self._refresh_due()

        level = plan_level(
            cameras,
            state_same=_same_ids(self._prefix_ids, obs.prefix_ids),
            task_same=self._task_ids is not None and self._task_ids == obs.task_ids,
            refresh_due=refresh_due,
            state_in_prefix=self.adapter.state_in_prefix,
        )
        if self.cache.prefix() is None:
            # Nothing to reuse yet. On a cold cache every camera already reads as changed, so this
            # is normally FULL already, but an empty camera set could route elsewhere and reusing
            # a prefix that does not exist is a crash.
            level = ReuseLevel.FULL

        actions = self._run(level, obs, noise)

        if level is ReuseLevel.FULL:
            if refresh_due:
                self.stats.forced_refreshes += 1
            self._since_full = 0
        self._last_level = level
        self.stats.levels[level.value] += 1
        self._verify(obs, noise, actions)
        return actions

    def _run(self, level: ReuseLevel, obs: Observation, noise: Tensor | None) -> Tensor:
        """Execute one level.

        Args:
            level: The level to run.
            obs: The observation.
            noise: Starting sample of the denoising loop, or ``None``.

        Returns:
            The action chunk.
        """
        if level is ReuseLevel.L0:
            # No vision tower and no prefix forward, and nothing to publish: the cached prefix is
            # still the one this frame would have built.
            prefix = self.cache.prefix()
            assert prefix is not None  # guarded in predict_action_chunk
            return self.adapter.run_action(prefix, obs, noise)

        if level is ReuseLevel.L1:
            # Every camera was reusable, so only the prefix has to be rebuilt: no tower call.
            views = {camera: self._cached_tokens(camera) for camera in self.adapter.cameras()}
        else:
            views = self.adapter.embed_views(obs)

        prefix = self.adapter.build_prefix(views, obs)
        self._publish(prefix, views, obs, level)
        return self.adapter.run_action(prefix, obs, noise)

    def _cached_tokens(self, camera: str) -> Tensor:
        """Return one camera's cached vision tokens.

        Args:
            camera: Feature name of the camera.

        Returns:
            The cached tokens.

        Raises:
            RuntimeError: If the camera has no cache entry, which would mean the planner picked a
                level the cache cannot serve.
        """
        entry = self.cache.get_view(camera)
        if entry is None:
            raise RuntimeError(f"no cached vision tokens for {camera!r}; cannot reuse")
        return entry.tokens

    def _publish(
        self, prefix: PrefixKV, views: dict[str, Tensor], obs: Observation, level: ReuseLevel
    ) -> None:
        """Publish the new prefix, and the views only if they were actually recomputed.

        At ``L1`` the views came out of the cache, so their entries are left exactly as they are,
        reference frame included: see the module docstring on re-basing.

        Args:
            prefix: The prefix KV just built.
            views: Vision tokens per camera, as used to build ``prefix``.
            obs: The observation.
            level: The level that produced ``views``.
        """
        self.cache.set_prefix(prefix)
        self._prefix_ids = obs.prefix_ids.detach().clone()
        self._task_ids = obs.task_ids

        if level is ReuseLevel.L1:
            return

        for camera in self.adapter.cameras():
            self.cache.put_view(
                camera,
                ViewEntry(image=obs.images[camera].detach().clone(), tokens=views[camera]),
            )

    def _check_cameras(self, obs: Observation) -> dict[str, bool]:
        """Decide per camera whether its cached tokens are reusable, aggregated over the batch.

        Per batch element rather than over the stacked tensor, because the aggregation rule is
        "every element must allow it": one moved element has to force a recompute. The *reason*
        a camera is reusable is recorded as a patch delta, not kept as a decision, because the
        plan is the same either way.

        Args:
            obs: The observation.

        Returns:
            Per camera, whether it is reusable, in prefix order.
        """
        config = self.reuse_config
        level_scale = self.adapter.image_level_scale
        padded = set(self.adapter.padded_cameras)
        reusable: dict[str, bool] = {}

        for camera in self.adapter.cameras():
            current = obs.images[camera]
            entry = self.cache.get_view(camera)
            tau = config.tau_for(camera)
            unchanged = True

            for index in range(current.shape[0]):
                previous = None
                if entry is not None and entry.image.shape[0] > index:
                    previous = entry.image[index]
                decision, delta = check_camera(
                    previous,
                    current[index],
                    config.reuse_mode,
                    tau,
                    config.patch_size,
                    level_scale=level_scale,
                )
                if delta is not None and delta.numel():
                    worst = float(delta.max())
                    seen = self.stats.max_patch_delta.get(camera)
                    self.stats.max_patch_delta[camera] = worst if seen is None else max(seen, worst)
                if decision is CameraDecision.CHANGED:
                    unchanged = False

            reusable[camera] = unchanged
            if camera not in padded:
                self.stats.cameras_checked += 1
                self.stats.cameras_reused += int(unchanged)

        return reusable

    def _refresh_due(self) -> bool:
        """Report whether a forced full recompute is owed on this call.

        Returns:
            ``True`` when :meth:`drop_queued_actions` asked for one, or when ``refresh_every``
            calls have passed since the last full recompute.
        """
        if self._force_next:
            self._force_next = False
            return True
        every = self.reuse_config.refresh_every
        return every > 0 and self._since_full >= every

    def _verification_due(self) -> bool:
        """Report whether the current call is one ``verify_every`` selects.

        Returns:
            ``True`` on every ``verify_every``-th call once :attr:`KVReuseStats.calls` has been
            incremented for it; ``False`` when verification is off.
        """
        every = self.reuse_config.verify_every
        return every > 0 and self.stats.calls % every == 0

    def _verify(self, obs: Observation, noise: Tensor | None, actions: Tensor) -> None:
        """Every ``verify_every``-th call, re-run the reference path and record the deviation.

        Deliberately with the same ``noise``, or the comparison would measure the sampler instead
        of the reuse. In ``exact`` mode both recorded numbers must be ``0``.

        Args:
            obs: The observation.
            noise: The noise the measured call used.
            actions: The actions the measured call produced.
        """
        if not self._verification_due():
            return
        reference = self.adapter.full(obs, noise)
        diff = (actions.float() - reference.float()).flatten()
        denominator = float(reference.float().pow(2).mean().sqrt())
        rms = float(diff.pow(2).mean().sqrt())
        if rms == 0.0:
            # An all-zero reference matched exactly is exactness, not an undefined ratio.
            rel_rms = 0.0
        elif denominator > 0.0:
            rel_rms = rms / denominator
        else:
            rel_rms = math.inf
        self.stats.rel_rms.append(rel_rms)
        self.stats.max_abs.append(float(diff.abs().max()))

    def __repr__(self) -> str:
        """Return a one-line summary naming the wrapped policy and the mode.

        Returns:
            The representation.
        """
        return f"{type(self).__name__}({type(self.policy).__name__}, reuse_mode={self.reuse_config.reuse_mode!r})"


def _same_ids(previous: Tensor | None, current: Tensor) -> bool:
    """Compare against what the *cached prefix* was built from, not against the last call.

    Same reasoning as the reference frame: comparing against the previous call would let the state
    creep away from the state the cached KV encodes, one sub-threshold step at a time. On an ``L0``
    hit the two coincide, so only a prefix rebuild updates the baseline.

    Args:
        previous: The ids the cached prefix was built from, or ``None`` on a cold cache.
        current: This call's ids.

    Returns:
        Whether they are identical.
    """
    return previous is not None and previous.shape == current.shape and torch.equal(previous, current)


__all__ = ["KVReusePolicy", "KVReuseStats"]
