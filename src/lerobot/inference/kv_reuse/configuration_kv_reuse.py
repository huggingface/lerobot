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

"""Configuration for inter-frame KV cache reuse."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, get_args

KVReuseMode = Literal["off", "exact", "strict"]
"""How a camera is allowed to be considered unchanged.

``off``
    Bypass. The wrapped policy is called unmodified, so this is the baseline every speedup
    should be measured against.
``exact``
    Reuse only on a byte-identical image. Produces bit-identical actions.
``strict``
    Also reuse when every patch of the image moved by at most ``tau`` uint8 levels. Approximate;
    see [`KVReuseConfig.strict_tau`]. At the default ``tau`` of ``0`` this reduces to
    ``exact``, for a little more work, so it is worth selecting only alongside a calibrated
    ``tau``.
"""


@dataclass(frozen=True)
class KVReuseConfig:
    """Settings for [`~lerobot.inference.kv_reuse.modeling_kv_reuse.KVReusePolicy`].

    Frozen, because a run's reuse settings must not drift mid-episode: the cached features were
    computed under the settings in force when they were admitted.

    Args:
        reuse_mode (`KVReuseMode`, *optional*, defaults to `"exact"`):
            See [`KVReuseMode`]. The default never approximates: it reuses a camera's features only when
            the tensor they were computed from is unchanged. Opting into ``"strict"`` is opting into a
            calibrated tolerance.
        strict_tau (`dict[str, float]`, *optional*):
            Per-camera reuse threshold, in **uint8 levels**, keyed by the camera's feature name. Only read in
            ``"strict"`` mode.
        strict_tau_default (`float`, *optional*, defaults to 0.0):
            Threshold for cameras absent from ``strict_tau``. ``tau`` must be at most the camera's own noise
            floor, or the gate stops bounding anything: a camera drifting by just under ``tau`` on every call
            would be reused forever while its true deviation from the cached features grew without bound. On a
            lossless source the floor is ``0`` and ``"exact"`` already admits everything ``"strict"`` could;
            on a compressed source it is not what [`~lerobot.inference.kv_reuse.frame_check.patch_delta`]
            returns over a stationary scene, since block refresh and exposure drift are spatially correlated
            and survive a patch mean. ``docs/source/kv_reuse.mdx`` has the procedure and the trap.
        refresh_every (`int`, *optional*, defaults to 10):
            Force a full recompute every ``refresh_every`` calls, so no cache entry can be chained
            indefinitely. ``0`` disables the forced refresh, which is only sound in ``"exact"`` mode.
        verify_every (`int`, *optional*, defaults to 0):
            Every ``verify_every``-th call, re-run the unmodified policy on the same observation and the same
            noise and record the relative deviation in
            [`~lerobot.inference.kv_reuse.modeling_kv_reuse.KVReuseStats`]. ``0`` disables it. This
            roughly triples the cost of the calls it runs on, and is how a ``tau`` is justified on a new
            camera rather than assumed.
        patch_size (`int`, *optional*, defaults to 14):
            Side of the block the ``"strict"`` check averages over, in pixels. A patch mean rather than a
            per-pixel max, because a single hot pixel is sensor noise while a moved object dirties a whole
            block. The statistic shrinks with patch area, so a ``tau`` is only meaningful alongside the
            ``patch_size`` it was measured at.
    """

    reuse_mode: KVReuseMode = "exact"

    strict_tau: dict[str, float] = field(default_factory=dict)
    strict_tau_default: float = 0.0

    refresh_every: int = 10
    verify_every: int = 0
    patch_size: int = 14

    def __post_init__(self) -> None:
        """Reject settings that would silently produce meaningless reuse.

        Raises:
            ValueError: If ``reuse_mode`` is not a [`KVReuseMode`], if ``patch_size`` is not
                positive, if ``refresh_every`` or ``verify_every`` is negative, or if any
                threshold is negative.
        """
        if self.reuse_mode not in get_args(KVReuseMode):
            raise ValueError(f"reuse_mode must be one of {get_args(KVReuseMode)}, got {self.reuse_mode!r}")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.refresh_every < 0:
            raise ValueError(f"refresh_every must be non-negative, got {self.refresh_every}")
        if self.verify_every < 0:
            raise ValueError(f"verify_every must be non-negative, got {self.verify_every}")
        negative = {cam: tau for cam, tau in self.strict_tau.items() if tau < 0}
        if negative:
            raise ValueError(f"strict_tau values must be non-negative, got {negative}")
        if self.strict_tau_default < 0:
            raise ValueError(f"strict_tau_default must be non-negative, got {self.strict_tau_default}")

    def tau_for(self, camera: str) -> float:
        """Return the ``"strict"`` threshold for one camera, in uint8 levels.

        Args:
            camera (`str`):
                Feature name of the camera.

        Returns:
            `float`: ``strict_tau[camera]`` when present, else ``strict_tau_default``.
        """
        return self.strict_tau.get(camera, self.strict_tau_default)


__all__ = ["KVReuseConfig", "KVReuseMode"]
