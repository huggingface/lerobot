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

"""What is remembered between two decisions: per-camera vision features and the live prefix KV.

Cached prefix KV is never modified in place. A rebuild *replaces* the slot rather than writing into
it, so an action head still holding the previous object keeps a consistent view of it -- which is
what makes replaying one cached prefix across several calls safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class ViewEntry:
    """What is remembered about one camera between calls.

    Args:
        image (`torch.Tensor`):
            The frame ``tokens`` were computed from, ``(B, C, H, W)``, in model space. This is the comparison
            reference and is deliberately **not** re-based to the most recent frame seen: see
            [`~lerobot.inference.kv_reuse.modeling_kv_reuse.KVReusePolicy.reset`].
        tokens (`torch.Tensor`):
            Vision features for ``image``. They depend on that image alone, which is what makes them exactly
            reusable whenever the image is unchanged.
    """

    image: torch.Tensor
    tokens: torch.Tensor


@dataclass
class ReuseCache:
    """Vision features per camera, plus the most recently built prefix KV."""

    _views: dict[str, ViewEntry] = field(default_factory=dict)
    _prefix: Any = None

    def get_view(self, camera: str) -> ViewEntry | None:
        """Return the cached entry for one camera, or ``None`` if there is none.

        Args:
            camera (`str`):
                Feature name of the camera.

        Returns:
            `ViewEntry | None`: The entry, or ``None``.
        """
        return self._views.get(camera)

    def put_view(self, camera: str, entry: ViewEntry) -> None:
        """Replace the cached entry for one camera.

        Args:
            camera (`str`):
                Feature name of the camera.
            entry (`ViewEntry`):
                The new entry.
        """
        self._views[camera] = entry

    def prefix(self) -> Any:
        """Return the live prefix KV, or ``None`` on a cold cache.

        Returns:
            `Any`: The prefix KV in the adapter's own layout, or ``None``.
        """
        return self._prefix

    def set_prefix(self, kv: Any) -> None:
        """Publish a freshly built prefix KV, retiring the previous one.

        Args:
            kv (`Any`):
                The prefix key/value cache, in whatever layout the adapter uses.
        """
        self._prefix = kv

    def clear(self) -> None:
        """Drop everything, at an episode boundary."""
        self._views.clear()
        self._prefix = None


__all__ = ["ReuseCache", "ViewEntry"]
