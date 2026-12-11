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

"""Distributed evaluation plans: equal forward counts per rank, every real sample counted exactly once."""

import itertools

import pytest
import torch

from lerobot.utils.eval_plan import rank_eval_plan, weighted_mean

SIZES = [0, 1, 2, 3, 5, 7, 8, 9, 13, 24]
WORLDS = [1, 2, 4]
BATCHES = [1, 2, 3, 4, 8]


def all_plans(num_samples, batch_size, world_size):
    return [rank_eval_plan(num_samples, batch_size, r, world_size) for r in range(world_size)]


@pytest.mark.parametrize("num_samples,world,batch", list(itertools.product(SIZES, WORLDS, BATCHES)))
def test_equal_forward_counts_and_each_sample_counted_once(num_samples, world, batch):
    plans = all_plans(num_samples, batch, world)
    counts = {len(p) for p in plans}
    assert len(counts) == 1, f"forward counts differ across ranks: {[len(p) for p in plans]}"
    real = [i for p in plans for step in p for i in step.indices[: step.num_real]]
    assert sorted(real) == list(range(num_samples)), "every sample must be counted exactly once"
    for p in plans:
        for step in p:
            assert 0 <= step.num_real <= batch
            assert len(step.indices) <= batch
            assert all(0 <= i < max(num_samples, 1) for i in step.indices)


@pytest.mark.parametrize("num_samples,world,batch", list(itertools.product(SIZES, WORLDS, BATCHES)))
def test_padding_forwards_carry_no_metric_weight(num_samples, world, batch):
    plans = all_plans(num_samples, batch, world)
    total_real = sum(step.num_real for p in plans for step in p)
    assert total_real == num_samples
    for rank, p in enumerate(plans):
        real_steps = [step for step in p if step.num_real]
        expected_source = real_steps[-1].indices if real_steps else (0,)
        for step in p:
            if step.num_real == 0:
                assert step.indices == expected_source, (
                    f"rank {rank} pads with {step.indices}, not {expected_source}"
                )


def test_padded_duplicates_do_not_change_the_metric():
    """5 samples, batch 2, 2 ranks: rank 0 shards [0, 2, 4] (2 batches), rank 1 shards [1, 3] (1 batch).

    Rank 1 needs one padding forward. It repeats its last real batch with zero metric weight, so sample 3 is
    not counted twice and the forward counts still match.
    """
    plans = all_plans(5, 2, 2)
    assert [[(s.indices, s.num_real) for s in p] for p in plans] == [
        [((0, 2), 2), ((4,), 1)],
        [((1, 3), 2), ((1, 3), 0)],
    ]
    assert sorted(i for p in plans for s in p for i in s.indices[: s.num_real]) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("world,batch", list(itertools.product(WORLDS, BATCHES)))
def test_plan_level_sample_mean_is_batch_and_world_size_invariant(world, batch):
    """Plan-level check (no model): for losses that are means over samples, batch-loss x num_real summed over
    the plan and divided by the real count equals the per-sample mean, for any world and batch size.
    The end-to-end check of the training helper is in tests/training/test_distributed_eval_loss.py."""
    values = torch.arange(1.0, 12.0)  # 11 samples, not divisible by the batch size or the world size
    n = len(values)
    reference = values.mean().item()
    loss_sum, count = 0.0, 0.0
    for p in all_plans(n, batch, world):
        for step in p:
            if step.num_real:
                loss_sum += float(values[list(step.indices[: step.num_real])].mean()) * step.num_real
                count += step.num_real
    assert weighted_mean(loss_sum, count) == pytest.approx(reference)


def test_unequal_valid_token_counts_are_weighted_by_samples_not_tokens():
    """Documents a limitation (plan-level arithmetic, no model): masked-token batch losses are means over their
    own valid tokens (ACT-style normalization). The metric weights each batch by its sample count, so it is not
    the token-exact mean. This pins the documented semantics; it does not claim the metric is token-exact.
    """
    torch.manual_seed(0)
    token_errors = [torch.tensor([1.0, 1.0, 1.0, 1.0]), torch.tensor([4.0]), torch.tensor([2.0, 2.0])]
    batch_loss = [e.mean() for e in token_errors]  # batch of 1 sample per entry
    sample_weighted = weighted_mean(sum(float(b) * 1 for b in batch_loss), 3)
    token_exact = torch.cat(token_errors).mean().item()
    assert sample_weighted == pytest.approx((1.0 + 4.0 + 2.0) / 3)
    assert token_exact != pytest.approx(sample_weighted)  # the documented limitation


def test_weighted_mean_empty_is_zero():
    assert weighted_mean(0.0, 0) == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"num_samples": 4, "batch_size": 0, "rank": 0, "world_size": 1},
        {"num_samples": 4, "batch_size": 2, "rank": 2, "world_size": 2},
        {"num_samples": -1, "batch_size": 2, "rank": 0, "world_size": 1},
    ],
)
def test_invalid_arguments_are_rejected(bad):
    with pytest.raises(ValueError):
        rank_eval_plan(**bad)
