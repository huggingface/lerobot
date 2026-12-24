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

import torch

from lerobot.inference.kv_reuse.cache import ReuseCache, ViewEntry


def _entry(value):
    return ViewEntry(image=torch.full((1, 3, 4, 4), float(value)), tokens=torch.tensor([value]))


def test_a_cold_cache_has_nothing_to_serve():
    cache = ReuseCache()

    assert cache.get_view("observation.images.top") is None
    assert cache.prefix() is None


def test_views_round_trip_and_are_replaced_in_place():
    cache = ReuseCache()
    cache.put_view("top", _entry(1))
    cache.put_view("top", _entry(2))

    assert cache.get_view("top").tokens.item() == 2


def test_a_rebuilt_prefix_replaces_the_slot_rather_than_mutating_it():
    # What an action head holding a prefix across a rebuild depends on: the rebuild rebinds the
    # slot, so the object the reader already has keeps describing the frame it was built from.
    cache = ReuseCache()
    cache.set_prefix("kv-1")
    held = cache.prefix()
    cache.set_prefix("kv-2")

    assert held == "kv-1"
    assert cache.prefix() == "kv-2"


def test_clear_drops_both_the_views_and_the_prefix():
    cache = ReuseCache()
    cache.put_view("top", _entry(1))
    cache.set_prefix("kv-1")

    cache.clear()

    assert cache.get_view("top") is None
    assert cache.prefix() is None
