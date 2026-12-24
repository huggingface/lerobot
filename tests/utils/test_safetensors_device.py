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

import hashlib

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from lerobot.policies import pretrained
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.device_utils import resolve_safetensors_device


@pytest.mark.parametrize(
    "version", ["2.7.0", "2.11.0", "2.12.1", "2.13.0", "2.14.0.dev20260713", "2.14.0", "2.15.0"]
)
@pytest.mark.parametrize("device", ["mps", "mps:0", torch.device("mps")])
def test_device_resolution_preserves_mps_placement(monkeypatch, version, device):
    # Custom assign-based loaders such as Praxis use this as their final target.
    monkeypatch.setattr(torch, "__version__", version)
    assert resolve_safetensors_device(device) == str(device)


@pytest.mark.parametrize(
    "version,mps_read_device",
    [
        ("2.11.0", "cpu"),
        ("2.13.0", "cpu"),
        ("2.14.0.dev20260713", "cpu"),
        ("2.14.0", "mps"),
        ("2.15.0", "mps"),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "mps", "mps:0", "cuda:2", "xpu"])
def test_copy_loader_selects_safe_read_device(tmp_path, monkeypatch, version, mps_read_device, device):
    monkeypatch.setattr(torch, "__version__", version)
    seen = []

    def load_model(model, filename, strict, device):
        seen.append(device)
        return [], []

    monkeypatch.setattr(pretrained, "load_model_as_safetensor", load_model)
    PreTrainedPolicy._load_weight_files(nn.Module(), [tmp_path / "model.safetensors"], device, True)
    expected = "cpu" if device.startswith("mps") and mps_read_device == "cpu" else device
    assert seen == [expected]


@pytest.mark.parametrize("version", ["2.11.0", "2.15.0"])
@pytest.mark.parametrize("device", ["cpu", torch.device("cpu"), "cuda:2", "xpu"])
def test_other_explicit_checkpoint_devices_are_unchanged(monkeypatch, version, device):
    monkeypatch.setattr(torch, "__version__", version)
    assert resolve_safetensors_device(device) == str(device)


def test_bare_cuda_checkpoint_reads_keep_current_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert resolve_safetensors_device("cuda") == "cuda:3"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("initial_device", ["cpu", "mps"])
def test_mps_checkpoint_cast_preserves_parameter_values(tmp_path, dtype, sharded, initial_device):
    shapes = [(16, 4, 1, 2, 2), (16, 16), (4, 3, 3, 3, 3)]
    source = {}
    for index, shape in enumerate(shapes):
        source[f"weight{index}"] = torch.linspace(-1 + index, 1 + index, torch.Size(shape).numel()).reshape(
            shape
        )
    states = [{name: value} for name, value in source.items()] if sharded else [source]
    files = [tmp_path / f"model-{index}.safetensors" for index in range(len(states))]
    for file, state in zip(files, states, strict=True):
        save_file(state, file)
    before = [hashlib.sha256(file.read_bytes()).hexdigest() for file in files]

    # Exercise CPU construction in the configured dtype followed by a final device
    # move, as used by policies such as Long-WAM in from_pretrained.
    model = nn.Module()
    for name, value in source.items():
        model.register_parameter(name, nn.Parameter(torch.zeros_like(value, dtype=dtype)))
    model.to(initial_device)
    restored = PreTrainedPolicy._load_weight_files(model, files, "mps", strict=True)
    assert restored is model
    restored.to("mps")
    for name, value in restored.state_dict().items():
        assert value.device.type == "mps" and value.dtype == dtype
        torch.testing.assert_close(value.cpu(), source[name].to(dtype), atol=0, rtol=0, msg=name)
    assert [hashlib.sha256(file.read_bytes()).hexdigest() for file in files] == before
