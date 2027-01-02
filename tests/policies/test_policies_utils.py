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

from lerobot.policies.utils import is_exporting


def test_is_exporting_tells_export_from_compile():
    class Module(torch.nn.Module):
        def forward(self, x):
            return x + 1 if is_exporting() else x

    x = torch.zeros(1)
    assert torch.compile(Module(), backend="eager")(x) == 0
    assert torch.export.export(Module(), (x,), strict=False).module()(x) == 1
