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

"""Seeded plan-level invariants for uneven, non-power-of-two rank counts."""

import random

import pytest

from lerobot.utils.eval_plan import rank_eval_plan, weighted_mean


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_uneven_world_sizes_and_zero_sample_ranks(seed):
    rng = random.Random(seed)
    for _ in range(100):
        world = rng.choice([3, 5, 6, 7, 9, 17])
        batch = rng.randint(1, 32)
        # Exercise boundaries around a full global batch, not just small datasets.
        size = rng.choice(
            [
                0,
                world - 1,
                world,
                world + 1,
                world * batch - 1,
                world * batch,
                world * batch + 1,
                rng.randint(0, 300),
            ]
        )
        plans = [rank_eval_plan(size, batch, rank, world) for rank in range(world)]
        expected_passes = (size + world * batch - 1) // (world * batch)
        assert all(len(plan) == expected_passes for plan in plans)
        observed = []
        weighted_sum = 0.0
        count = 0
        for rank, plan in enumerate(plans):
            expected_shard = list(range(rank, size, world))
            real = []
            for step in plan:
                assert 0 < len(step.indices) <= batch
                if step.num_real:
                    assert step.num_real == len(step.indices)
                    real.extend(step.indices)
                    # Non-uniform deterministic per-sample values, including negatives.
                    values = [(i % 13) - 6 for i in step.indices]
                    weighted_sum += (sum(values) / len(values)) * step.num_real
                    count += step.num_real
                else:
                    assert all(0 <= i < size for i in step.indices)
            assert real == expected_shard
            observed.extend(real)
        assert sorted(observed) == list(range(size))
        assert count == size
        expected = sum((i % 13) - 6 for i in range(size)) / size if size else 0.0
        assert weighted_mean(weighted_sum, count) == pytest.approx(expected)
