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
import torch

from lerobot.policies.act.modeling_act import ACTTemporalEnsembler


@pytest.mark.parametrize(
    ("coeff", "dtype"),
    [(-1.0, torch.float32), (-0.2, torch.float16), (0.0, torch.float32), (0.01, torch.float32)],
)
def test_temporal_ensemble_matches_softmax(coeff: float, dtype: torch.dtype) -> None:
    """Compare overlapping predictions with a stable offline average through a full chunk."""
    chunk_size = 100
    ensembler = ACTTemporalEnsembler(coeff, chunk_size)
    chunks = torch.rand((chunk_size + 2, 2, chunk_size, 3), generator=torch.Generator().manual_seed(0))
    chunks = (2 * chunks - 1).to(dtype)

    for step, chunk in enumerate(chunks):
        actual = ensembler.update(chunk)
        # Gather predictions for the current step, oldest first.
        starts = torch.arange(max(0, step - chunk_size + 1), step + 1)
        predictions = chunks[starts, :, step - starts, :].double()
        weights = torch.softmax(-coeff * starts.double(), dim=0)
        expected = (predictions * weights[:, None, None]).sum(dim=0)
        torch.testing.assert_close(
            actual, expected.to(dtype), atol=max(1e-5, torch.finfo(dtype).eps), rtol=1e-4
        )
