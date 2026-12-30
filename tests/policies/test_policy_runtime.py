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
"""Policy runtimes: discovery through entry points, the hook every policy builder calls, and
the config fields that select one without ever being saved with or read from a checkpoint."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import lerobot.policies.factory as policy_factory
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.runtime import (
    RUNTIME_ENTRY_POINT_GROUP,
    PolicyRuntime,
    available_runtimes,
    load_runtime,
    prepare_policy_runtime,
)


class RecordingRuntime:
    """A runtime that records what it was given and wraps the policy."""

    name = "recording"
    calls: list = []

    def prepare(self, policy, *, mode, sample_batch=None, **kwargs):
        RecordingRuntime.calls.append({"mode": mode, "sample_batch": sample_batch, "kwargs": kwargs})
        policy.prepared_by = self.name
        return policy


class _EntryPoint:
    def __init__(self, name, target):
        self.name, self._target, self.value = name, target, f"tests:{name}"

    def load(self):
        return self._target


@pytest.fixture
def installed(monkeypatch):
    """Install runtimes for the test: name -> registered object."""
    registry = {}
    monkeypatch.setattr(
        "lerobot.policies.runtime.available_runtimes",
        lambda: {name: _EntryPoint(name, target) for name, target in registry.items()},
    )
    RecordingRuntime.calls = []
    return registry


def test_the_entry_point_group_is_read(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        "lerobot.policies.runtime.entry_points", lambda group: seen.setdefault("group", group) and []
    )
    assert available_runtimes() == {}
    assert seen["group"] == RUNTIME_ENTRY_POINT_GROUP == "lerobot.runtimes"


def test_an_unknown_runtime_names_the_installed_ones(installed):
    installed["recording"] = RecordingRuntime
    with pytest.raises(ValueError, match=r"Unknown policy runtime 'other'.*\['recording'\]"):
        load_runtime("other")


def test_a_registered_class_is_instantiated_and_an_instance_used_as_is(installed):
    instance = RecordingRuntime()
    installed["by_class"] = RecordingRuntime
    installed["by_instance"] = instance
    assert isinstance(load_runtime("by_class"), RecordingRuntime)
    assert load_runtime("by_instance") is instance
    assert isinstance(instance, PolicyRuntime)


def test_a_runtime_without_prepare_is_refused(installed):
    installed["broken"] = SimpleNamespace(name="broken")
    with pytest.raises(TypeError, match="no prepare"):
        load_runtime("broken")


def test_without_a_runtime_the_policy_is_returned_unchanged(installed):
    policy = torch.nn.Linear(1, 1)
    assert prepare_policy_runtime(policy, SimpleNamespace(type="x", runtime=None), mode="inference") is policy
    assert RecordingRuntime.calls == []


def test_the_runtime_gets_the_mode_the_sample_batch_and_the_options(installed):
    installed["recording"] = RecordingRuntime
    cfg = SimpleNamespace(type="x", runtime="recording", runtime_kwargs={"precision": "bf16"})
    policy = prepare_policy_runtime(torch.nn.Linear(1, 1), cfg, mode="training", sample_batch={"a": 1})
    assert policy.prepared_by == "recording"
    assert RecordingRuntime.calls == [
        {"mode": "training", "sample_batch": {"a": 1}, "kwargs": {"precision": "bf16"}}
    ]


def test_a_runtime_must_return_a_module(installed):
    installed["bad"] = SimpleNamespace(name="bad", prepare=lambda policy, **kw: "not a policy")
    with pytest.raises(TypeError, match="returned a str"):
        prepare_policy_runtime(
            torch.nn.Linear(1, 1), SimpleNamespace(type="x", runtime="bad"), mode="inference"
        )


def _make_policy(monkeypatch, cfg, **kwargs):
    ds_meta = SimpleNamespace(
        features={"action": {"dtype": "float32", "shape": (2,), "names": None}}, stats={}
    )
    monkeypatch.setattr(
        policy_factory, "get_policy_class", lambda _: MagicMock(return_value=torch.nn.Linear(1, 1))
    )
    monkeypatch.setattr(policy_factory, "validate_visual_features_consistency", lambda *a: None)
    return policy_factory.make_policy(cfg, ds_meta=ds_meta, **kwargs)


def _cfg(**overrides):
    return SimpleNamespace(
        type="mock",
        device="cpu",
        pretrained_path=None,
        use_peft=False,
        input_features={},
        output_features={},
        **overrides,
    )


def test_make_policy_hands_the_built_policy_to_the_runtime(monkeypatch, installed):
    installed["recording"] = RecordingRuntime
    policy = _make_policy(monkeypatch, _cfg(runtime="recording", runtime_kwargs={"k": 1}))
    assert policy.prepared_by == "recording"
    assert RecordingRuntime.calls == [{"mode": "inference", "sample_batch": None, "kwargs": {"k": 1}}]
    _make_policy(monkeypatch, _cfg(runtime="recording", runtime_kwargs={}), runtime_mode="training")
    assert RecordingRuntime.calls[-1]["mode"] == "training"


def test_make_policy_without_a_runtime_does_not_look_for_one(monkeypatch):
    monkeypatch.setattr("lerobot.policies.runtime.available_runtimes", lambda: pytest.fail("looked up"))
    assert isinstance(_make_policy(monkeypatch, _cfg()), torch.nn.Linear)


def test_a_runtime_is_refused_with_a_deferred_weight_load(monkeypatch, installed):
    installed["recording"] = RecordingRuntime
    monkeypatch.setattr(
        policy_factory, "get_policy_class", lambda _: MagicMock(return_value=torch.nn.Linear(1, 1))
    )
    with pytest.raises(ValueError, match="deferred"):
        _make_policy(monkeypatch, _cfg(runtime="recording", runtime_kwargs={}), defer_weight_load=True)
    assert RecordingRuntime.calls == []


def test_the_runtime_is_never_saved_with_a_checkpoint(tmp_path):
    cfg = ACTConfig(runtime="recording", runtime_kwargs={"precision": "bf16"})
    cfg._save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert "runtime" not in saved and "runtime_kwargs" not in saved


def test_a_checkpoint_cannot_choose_the_runtime_but_the_caller_can(tmp_path):
    ACTConfig()._save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    saved.update(runtime="planted", runtime_kwargs={"x": 1})
    (tmp_path / "config.json").write_text(json.dumps(saved))
    loaded = PreTrainedConfig.from_pretrained(tmp_path)
    assert loaded.runtime is None and loaded.runtime_kwargs == {}
    chosen = PreTrainedConfig.from_pretrained(
        tmp_path, cli_overrides=["--runtime=recording", '--runtime_kwargs={"precision": "bf16", "n": 2}']
    )
    assert chosen.runtime == "recording" and chosen.runtime_kwargs == {"precision": "bf16", "n": 2}


def test_a_training_checkpoint_does_not_carry_the_runtime():
    from lerobot.utils.hub import sanitize_checkpoint_consent

    saved = {
        "policy": {
            "type": "act",
            "runtime": "recording",
            "runtime_kwargs": {"x": 1},
            "trust_remote_code": True,
        }
    }
    assert sanitize_checkpoint_consent(saved, remove=True)
    assert saved == {"policy": {"type": "act"}}
    loaded = {"policy": {"type": "act", "runtime": "planted", "runtime_kwargs": {}}}
    assert sanitize_checkpoint_consent(loaded)
    assert loaded == {"policy": {"type": "act"}}
