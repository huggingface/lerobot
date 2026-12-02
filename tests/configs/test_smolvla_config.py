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

import pytest

from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@pytest.mark.parametrize("n_action_steps", [0, -1])
def test_smolvla_rejects_nonpositive_action_steps(n_action_steps: int) -> None:
    with pytest.raises(ValueError, match="n_action_steps must be positive"):
        SmolVLAConfig(device="cpu", chunk_size=4, n_action_steps=n_action_steps)


@pytest.mark.parametrize("n_action_steps", [1, 4])
def test_smolvla_accepts_valid_action_steps(n_action_steps: int) -> None:
    config = SmolVLAConfig(device="cpu", chunk_size=4, n_action_steps=n_action_steps)
    assert config.n_action_steps == n_action_steps


def test_smolvla_rejects_action_steps_larger_than_the_chunk() -> None:
    with pytest.raises(ValueError, match="chunk size is the upper bound"):
        SmolVLAConfig(device="cpu", chunk_size=4, n_action_steps=5)
