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

"""Versioned, reference-counted prefix KV, so several consumers can read one frame's prefix.

Prefix KV is never modified in place. Publishing a frame registers a *new* version, and a reader
holds a reference to the version it started on, so a version survives until it is neither the
latest nor referenced.

The reference counting is not a memory optimisation, it is the correctness mechanism. A text
decode that spans several frames would otherwise read whatever prefix happened to be current when
each of its tokens ran — answering about a frame nobody asked about, which is a wrong answer
rather than a crash and so would not show up as a failure.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PrefixVersion:
    """One immutable version of a frame's prefix KV.

    Args:
        version (`int`):
            Monotonic id. Never reused, including across [`PrefixStore.clear`], so a
            stale id held across an episode boundary cannot address a fresh entry.
        kv (`Any`):
            The prefix KV in the adapter's own layout. Opaque here.
        refs (`int`, *optional*, defaults to 0):
            Outstanding readers.
    """

    version: int
    kv: Any
    refs: int = 0


@dataclass
class PrefixStore:
    """A small set of live prefix versions, with the most recent one marked as latest.

    Every operation holds one lock. In threaded mode the worker publishes and releases while the
    caller's thread submits, so a version has to be looked up and pinned as one step: see
    [`acquire_latest`].

    Args:
        published (`int`, *optional*, defaults to 0):
            Prefixes genuinely built and published. This is the prefill count: one per frame under
            the unified cache, versus one per consumer without it, which is the arithmetic being
            saved.
    """

    _versions: dict[int, PrefixVersion] = field(default_factory=dict)
    _latest: int | None = None
    _next_version: int = 1
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    published: int = 0
    """Prefixes genuinely built and published. This is the prefill count: one per frame under the
    unified cache, versus one per consumer without it, which is the arithmetic being saved."""

    def publish(self, kv: Any) -> PrefixVersion:
        """Register ``kv`` as the latest version and return it.

        Publishing the *same object* again returns the existing version rather than making a new
        one. An adapter that hands back a cached prefix for an unchanged frame, or a caller that
        publishes the frame it already published, must not mint a version — that would retire a
        version every call while readers still hold the old id (all correct, but it would report a
        prefill that did not happen and keep dead entries alive).

        Args:
            kv (`Any`):
                The prefix KV.

        Returns:
            `PrefixVersion`: The version holding ``kv``.
        """
        with self._lock:
            current = self._latest_entry()
            if current is not None and current.kv is kv:
                return current

            entry = PrefixVersion(version=self._next_version, kv=kv)
            self._versions[entry.version] = entry
            self._next_version += 1
            self.published += 1

            previous, self._latest = self._latest, entry.version
            if previous is not None:
                self._maybe_free(previous)
            return entry

    def latest(self) -> PrefixVersion | None:
        """Return the most recently published version, or ``None`` on an empty store.

        Returns:
            `PrefixVersion | None`: The version, or ``None``.
        """
        with self._lock:
            return self._latest_entry()

    def acquire(self, version: int) -> PrefixVersion:
        """Take a reference, so this version survives until the reader releases it.

        Args:
            version (`int`):
                The version id.

        Returns:
            `PrefixVersion`: The version.

        Raises:
            KeyError: If the version was freed or never existed.
        """
        with self._lock:
            entry = self._versions[version]
            entry.refs += 1
            return entry

    def acquire_latest(self) -> PrefixVersion | None:
        """Take a reference on the latest version, or return ``None`` on an empty store.

        One step rather than [`latest`] followed by [`acquire`], because between the two a
        publish on the worker thread would retire the version just read, and the acquire would
        then fail on a version that was latest a moment ago.

        Returns:
            `PrefixVersion | None`: The pinned version, or ``None``.
        """
        with self._lock:
            entry = self._latest_entry()
            if entry is not None:
                entry.refs += 1
            return entry

    def release(self, version: int) -> None:
        """Drop a reference, freeing the version if it is no longer needed.

        Args:
            version (`int`):
                The version id.

        Raises:
            KeyError: If the version was freed or never existed.
            ValueError: If the version has no outstanding references, which means a reader
                released twice and some other reader's entry is now free to be dropped early.
        """
        with self._lock:
            entry = self._versions[version]
            if entry.refs == 0:
                raise ValueError(f"release() on version {version} with no outstanding references")
            entry.refs -= 1
            self._maybe_free(version)

    def live_versions(self) -> int:
        """Return how many versions are currently held.

        Bounded by the number of in-flight readers plus one. A reader that is never drained pins
        its version for as long as it lives, which is the caller's to bound.

        Returns:
            `int`: The count.
        """
        with self._lock:
            return len(self._versions)

    def clear(self) -> None:
        """Drop everything, at an episode boundary.

        References are dropped with the versions: a reader bound to a pre-reset frame has nothing
        to say about the new episode, and [`~lerobot.inference.unified_cache.worker.UnifiedCacheWorker`]
        discards its queue in the same step.
        """
        with self._lock:
            self._versions.clear()
            self._latest = None

    def _latest_entry(self) -> PrefixVersion | None:
        """Return the latest version without taking the lock; the caller holds it.

        Returns:
            `PrefixVersion | None`: The version, or ``None``.
        """
        return self._versions.get(self._latest) if self._latest is not None else None

    def _maybe_free(self, version: int) -> None:
        """Free a version once it is neither latest nor referenced. The caller holds the lock.

        Args:
            version (`int`):
                The version id.
        """
        entry = self._versions.get(version)
        if entry is not None and version != self._latest and entry.refs == 0:
            del self._versions[version]


__all__ = ["PrefixStore", "PrefixVersion"]
