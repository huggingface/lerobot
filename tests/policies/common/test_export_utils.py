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

from collections import UserDict
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

from lerobot.policies.common.export_utils import load_modules, parameters_on_meta
from tests.utils import DEVICE


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.randn(5, 4))
        self.register_buffer("scales", torch.arange(3.0), persistent=False)
        self.blocks = nn.ModuleList(nn.Linear(4, 4).to(torch.bfloat16) for _ in range(2))
        self.norm = self.same_norm = nn.BatchNorm1d(4, affine=False)
        self.head = nn.Linear(4, 5, bias=False)
        self.head.weight = self.embed.weight
        self.register_state_dict_post_hook(self.copy_values)

    @staticmethod
    def copy_values(module, state_dict, prefix, local_metadata):  # as NAT-VLA does for its LSTM
        state_dict |= {name: value.clone() for name, value in state_dict.items()}

    def _convert_openpi_state_dict(self, state_dict):  # as pi0.5's, which looks at every item
        return dict(state_dict.items())

    def train(self, mode=True):
        super().train(mode)
        self.head.eval()  # frozen
        return self


class File(UserDict):
    """A checkpoint that reads a tensor when it is asked for it."""

    def __getitem__(self, name):
        self.__dict__.setdefault("read", []).append(name)
        return super().__getitem__(name)


def test_load_modules_loads_only_the_listed_modules():
    checkpoint = File({name: weight.float() for name, weight in Policy().state_dict().items()})
    # A saved policy holds a weight that two modules share only once.
    del checkpoint["embed.weight"]
    with parameters_on_meta():
        policy = Policy()

    load_modules(policy, checkpoint, ["embed", "blocks.1"], DEVICE)

    assert sorted(checkpoint.read) == ["blocks.1.bias", "blocks.1.weight", "head.weight"]
    expected = {
        "embed.weight": checkpoint["head.weight"].to(DEVICE),
        "blocks.1.weight": checkpoint["blocks.1.weight"].to(DEVICE, torch.bfloat16),
        "blocks.1.bias": checkpoint["blocks.1.bias"].to(DEVICE, torch.bfloat16),
    }
    torch.testing.assert_close(dict(policy.named_parameters()), expected, rtol=0, atol=0)
    # Not the memory of the checkpoint, which can be the file.
    assert policy.embed.weight.data_ptr() != checkpoint["head.weight"].data_ptr()
    assert not policy.embed.weight.requires_grad and not policy.training
    for module in (policy.blocks[0], policy.norm, policy.same_norm, policy.head):
        with pytest.raises(NotImplementedError):
            module(torch.ones(1, 4, device=DEVICE))
    assert torch.equal(policy.scales, torch.arange(3.0, device=DEVICE))


def test_parameters_on_meta_leaves_other_threads_alone():
    with parameters_on_meta(), ThreadPoolExecutor(1) as pool:
        assert not pool.submit(nn.Linear, 1, 1).result().weight.is_meta


def test_parameters_on_meta_ends_with_a_build_that_fails():
    with pytest.raises(RuntimeError), parameters_on_meta():
        raise RuntimeError
    assert not nn.Linear(1, 1).weight.is_meta


def test_load_modules_loads_the_whole_policy_for_its_empty_name():
    checkpoint = File(Policy().state_dict())
    with parameters_on_meta():
        policy = Policy()

    load_modules(policy, checkpoint, [""], "cpu")

    assert checkpoint.read.count("head.weight") == 1
    torch.testing.assert_close(policy.state_dict(), checkpoint, rtol=0, atol=0)
    assert policy.head.weight is policy.embed.weight


def test_load_modules_refuses_a_checkpoint_that_lacks_a_listed_weight():
    checkpoint = Policy().state_dict()
    del checkpoint["blocks.1.weight"], checkpoint["blocks.1.bias"]
    with parameters_on_meta():
        policy = Policy()
    # As pi0.5's, for its projection of past states.
    policy._convert_openpi_state_dict = lambda names: names | {"blocks.1.weight": policy.blocks[1].weight}

    with pytest.raises(RuntimeError, match="lacks blocks.1.weight, blocks.1.bias"):
        load_modules(policy, checkpoint, ["blocks.1"], "cpu")


def test_load_modules_loads_what_an_outer_module_owns_itself():
    with parameters_on_meta():
        policy = nn.Sequential(Policy())
    policy[0].register_buffer("offset", torch.zeros(1))  # as ACT's `vae_encoder_pos_enc`
    checkpoint = nn.Sequential(Policy()).state_dict() | {"0.offset": torch.ones(1)}

    load_modules(policy, checkpoint, ["0.embed"], "cpu")

    expected = {name: checkpoint[name] for name in ("0.embed.weight", "0.offset")}
    torch.testing.assert_close(policy.state_dict(), expected, rtol=0, atol=0)


def test_load_modules_refuses_an_empty_list():
    with parameters_on_meta():
        policy = Policy()

    with pytest.raises(ValueError, match="no weights"):
        load_modules(policy, Policy().state_dict(), [], "cpu")


def test_load_modules_needs_a_new_policy_for_each_call():
    checkpoint = Policy().state_dict()
    with parameters_on_meta():
        policy = Policy()
    load_modules(policy, checkpoint, ["embed"], "cpu")

    for used in (policy, Policy()):
        with pytest.raises(ValueError, match="new policy"):
            load_modules(used, checkpoint, ["embed", "blocks.1"], "cpu")


def test_load_modules_refuses_a_call_inside_the_block():
    checkpoint = Policy().state_dict()
    with parameters_on_meta():
        policy = Policy()

        with pytest.raises(ValueError, match="outside of"):
            load_modules(policy, checkpoint, ["blocks.1"], "cpu")
