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
"""`check_input` raises in eager code, and `torch.export` traces past the check of a tensor."""

import pytest
import torch

from lerobot.policies.common.input_checks import check_input


class Positive(torch.nn.Module):
    def forward(self, x):
        check_input(len(x) == 4, "x must have 4 values")
        check_input(x > 0, "x must be positive")
        return x * 2


def test_the_check_raises_in_eager_code_and_export_traces_past_it():
    good, bad = torch.ones(4), torch.tensor([1.0, -1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="x must be positive"):
        Positive()(bad)
    program = torch.export.export(Positive(), (good,), strict=False).module()
    assert torch.equal(program(bad), bad * 2)
    # Export knows the value of a plain bool.
    with pytest.raises(ValueError, match="x must have 4 values"):
        torch.export.export(Positive(), (torch.ones(5),), strict=False)
