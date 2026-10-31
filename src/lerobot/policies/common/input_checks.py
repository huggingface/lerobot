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

"""Input checks of a policy, which an exported program leaves out."""

from collections.abc import Callable

import torch
from torch import Tensor


def check_input(condition: Tensor | bool, message: str | Callable[[], str]) -> None:
    """Raise `ValueError` with `message` unless `condition` holds (for every element of a tensor).

    Export leaves out the check of a tensor: PyTorch up to 2.11 cannot save or decompose a program that holds one, and
    ExecuTorch ignores it or cannot lower the program. So run the policy once on the same inputs before you export it.
    """
    if isinstance(condition, Tensor) and torch.compiler.is_exporting():
        return
    if not (condition.all() if isinstance(condition, Tensor) else condition):
        raise ValueError(message() if callable(message) else message)
