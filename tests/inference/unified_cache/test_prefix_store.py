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

import pytest
import torch

from lerobot.inference.unified_cache.prefix_store import PrefixStore


def _kv(value):
    return torch.tensor([float(value)])


def test_an_empty_store_has_no_latest():
    assert PrefixStore().latest() is None


def test_publishing_counts_a_prefill_and_makes_the_version_latest():
    store = PrefixStore()

    first = store.publish(_kv(1))
    second = store.publish(_kv(2))

    assert (first.version, second.version) == (1, 2)
    assert store.latest() is second
    assert store.published == 2


def test_republishing_the_same_object_is_not_a_new_prefill():
    # A caller that publishes the frame it already published, or an adapter that hands back a
    # cached prefix for an unchanged frame, must not mint a version: that would report prefills
    # that did not happen and retire versions readers still hold.
    store = PrefixStore()
    kv = _kv(1)

    first = store.publish(kv)
    again = store.publish(kv)

    assert again is first
    assert store.published == 1
    assert store.live_versions() == 1


def test_an_unreferenced_version_is_dropped_as_soon_as_it_stops_being_latest():
    store = PrefixStore()

    for value in range(5):
        store.publish(_kv(value))

    assert store.live_versions() == 1


def test_a_referenced_version_survives_later_frames():
    store = PrefixStore()
    held = store.publish(_kv(1))
    store.acquire(held.version)

    store.publish(_kv(2))

    assert store.live_versions() == 2
    assert store.acquire(held.version).kv.item() == 1.0


def test_releasing_the_last_reference_frees_a_stale_version():
    store = PrefixStore()
    held = store.publish(_kv(1))
    store.acquire(held.version)
    store.publish(_kv(2))

    store.release(held.version)

    assert store.live_versions() == 1
    with pytest.raises(KeyError):
        store.acquire(held.version)


def test_the_latest_version_is_kept_even_with_no_readers():
    store = PrefixStore()
    entry = store.publish(_kv(1))
    store.acquire(entry.version)

    store.release(entry.version)

    assert store.latest() is entry


def test_releasing_twice_is_refused():
    # A double release would let somebody else's entry be freed while they are still reading it,
    # which is a wrong answer rather than a crash. Refuse at the point of the mistake.
    store = PrefixStore()
    entry = store.publish(_kv(1))
    store.acquire(entry.version)
    store.release(entry.version)

    with pytest.raises(ValueError, match="no outstanding references"):
        store.release(entry.version)


def test_acquiring_a_version_that_never_existed_is_refused():
    with pytest.raises(KeyError):
        PrefixStore().acquire(99)


def test_clear_drops_everything_and_versions_keep_climbing():
    # A version id is never reused, so a reference held across an episode boundary cannot address
    # a fresh entry: it raises instead of silently reading the new episode's frame.
    store = PrefixStore()
    stale = store.publish(_kv(1))
    store.acquire(stale.version)

    store.clear()

    assert store.latest() is None
    assert store.live_versions() == 0
    assert store.publish(_kv(2)).version > stale.version
    with pytest.raises(KeyError):
        store.acquire(stale.version)
