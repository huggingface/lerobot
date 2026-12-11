#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import platform
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from lerobot.policies.pi0 import modeling_pi0
from lerobot.policies.pi05 import modeling_pi05


@pytest.mark.parametrize(
    ("module", "config_class", "model_class"),
    [
        (modeling_pi0, modeling_pi0.PI0Config, modeling_pi0.PI0Pytorch),
        (modeling_pi05, modeling_pi05.PI05Config, modeling_pi05.PI05Pytorch),
    ],
)
@pytest.mark.parametrize(
    ("system", "device", "triton_available", "compile_model", "should_compile", "should_warn"),
    [
        ("Windows", "cuda", False, True, False, True),
        ("Windows", "cuda:1", False, True, False, True),
        ("Windows", "cpu", False, True, True, False),
        ("Windows", "cuda", True, True, True, False),
        ("Windows", "cuda", False, False, False, False),
        ("Linux", "cuda", False, True, True, False),
    ],
)
def test_pi_compile_preserves_eager_methods_when_windows_cuda_has_no_triton(
    monkeypatch,
    caplog,
    module,
    config_class,
    model_class,
    system,
    device,
    triton_available,
    compile_model,
    should_compile,
    should_warn,
):
    # Build real core modules with a small stand-in for the expensive vision-language backbone.
    monkeypatch.setattr(module, "PaliGemmaWithExpertModel", lambda *args, **kwargs: nn.Module())
    monkeypatch.setattr(module, "get_gemma_config", lambda name: SimpleNamespace(width=8))
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "triton", ModuleType("triton") if triton_available else None)

    compiled = []

    def fake_compile(fn, *, mode):
        compiled.append((fn.__name__, mode))
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    cfg = config_class(device=device, compile_model=compile_model, compile_mode="max-autotune")
    model = model_class(cfg)

    expected = [("sample_actions", "max-autotune"), ("forward", "max-autotune")] if should_compile else []
    assert compiled == expected
    assert cfg.compile_model is compile_model
    assert model.sample_actions.__func__ is model_class.sample_actions
    assert model.forward.__func__ is model_class.forward
    warnings = [record for record in caplog.records if "Triton" in record.getMessage()]
    assert len(warnings) == int(should_warn)
    if should_warn:
        assert "eager" in warnings[0].getMessage()
        assert "--policy.compile_model=false" in warnings[0].getMessage()
