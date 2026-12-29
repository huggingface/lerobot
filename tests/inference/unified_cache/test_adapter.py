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

"""Resolving an adapter from a policy: the registry and the shape check, without any weights."""

import pytest

from lerobot.inference.unified_cache import adapter as adapter_module
from lerobot.inference.unified_cache.adapter import (
    check_adapter,
    make_unified_cache_adapter,
    register_unified_cache_adapter,
)
from tests.inference.unified_cache.fakes import FakeAdapter, FakePolicy


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    """Keep registrations made by one test out of the next."""
    monkeypatch.setattr(adapter_module, "_ADAPTERS", {})


def test_a_registered_factory_is_used_for_its_policy_type():
    register_unified_cache_adapter("fake_vla", FakeAdapter)

    adapter = make_unified_cache_adapter(FakePolicy())

    assert isinstance(adapter, FakeAdapter)


def test_an_unregistered_policy_type_is_refused_by_name():
    with pytest.raises(NotImplementedError, match="'fake_vla'"):
        make_unified_cache_adapter(FakePolicy())


def test_a_policy_without_a_config_type_is_refused():
    class Bare:
        pass

    with pytest.raises(TypeError, match="config.type"):
        make_unified_cache_adapter(Bare())


def test_pi05_resolves_to_its_built_in_adapter():
    # The import is lazy so pi0.5's dependencies are only needed when it is actually shared;
    # the resolution itself must still be known without them.
    assert adapter_module._BUILTIN_ADAPTERS["pi05"].startswith(
        "lerobot.inference.unified_cache.adapters.pi05:"
    )


def test_a_factory_that_returns_an_incomplete_adapter_is_refused():
    class ActionOnly:
        def prefill(self, batch):
            return batch

        def run_action(self, prefix, batch, noise):
            return prefix

    register_unified_cache_adapter("fake_vla", lambda policy: ActionOnly())

    with pytest.raises(TypeError, match="missing text_step"):
        make_unified_cache_adapter(FakePolicy())


def test_the_shape_check_names_every_missing_stage():
    class Nothing:
        pass

    with pytest.raises(TypeError, match="prefill, run_action, text_step"):
        check_adapter(Nothing())


def test_the_shape_check_returns_a_complete_adapter_unchanged():
    adapter = FakeAdapter(FakePolicy())

    assert check_adapter(adapter) is adapter
