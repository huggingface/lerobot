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

"""Fixtures over the fakes in `fakes.py`; see that module for what they preserve of a real VLA."""

import pytest

from tests.inference.unified_cache.fakes import FakeAdapter, FakePolicy, make_batch


@pytest.fixture
def make_wrapped():
    """Build a `UnifiedCachePolicy` over the fake policy, returning the wrapper."""
    from lerobot.inference.unified_cache import UnifiedCachePolicy

    def _make(**kwargs):
        adapter_kwargs = {"on_text_step": kwargs.pop("on_text_step", None)}
        policy = FakePolicy()
        adapter = FakeAdapter(policy, **adapter_kwargs)
        return UnifiedCachePolicy(policy, adapter=adapter, **kwargs)

    return _make


@pytest.fixture
def make_worker():
    """Build a worker over the fake adapter plus an empty store, returning both."""
    from lerobot.inference.unified_cache.prefix_store import PrefixStore
    from lerobot.inference.unified_cache.worker import UnifiedCacheWorker

    def _make(**kwargs):
        adapter = FakeAdapter(FakePolicy(), on_text_step=kwargs.pop("on_text_step", None))
        store = PrefixStore()
        return UnifiedCacheWorker(adapter, store, **kwargs), store, adapter

    return _make


@pytest.fixture
def batch_factory():
    return make_batch
