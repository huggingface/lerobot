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

"""Rank-local evaluation plans that keep forward passes in lockstep without padding the metric.

Every rank runs the same number of forward passes (required by FSDP2, whose forwards all-gather parameters),
but only real samples count toward the metric. A rank with fewer real batches repeats its last real batch,
or sample 0 when it has none, as a padding forward whose contribution is weighted by zero. No sample is
ever counted twice.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalBatch:
    """One forward pass of a rank: the dataset indices it runs on and how many of them are real samples."""

    indices: tuple[int, ...]
    num_real: int


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def rank_eval_plan(num_samples: int, batch_size: int, rank: int, world_size: int) -> list[EvalBatch]:
    """Return the forward passes of `rank`: equally many on every rank, with real samples counted exactly once.

    Sample ``i`` belongs to rank ``i % world_size`` (strided sharding, so the rank shards differ in size by at
    most one sample). Each rank's shard is cut into batches of `batch_size`. The number of forward passes is
    ``ceil(ceil(num_samples / world_size) / batch_size)`` on every rank.

    Args:
        num_samples: Length of the evaluation dataset.
        batch_size: Samples per forward pass.
        rank: Rank of the calling process, in ``[0, world_size)``.
        world_size: Number of processes evaluating together.

    Returns:
        `list[EvalBatch]`: The forward passes of `rank`, in order.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is not in [0, {world_size}).")
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}.")

    shard = list(range(rank, num_samples, world_size))
    real = [tuple(shard[start : start + batch_size]) for start in range(0, len(shard), batch_size)]
    passes_per_rank = _ceil_div(_ceil_div(num_samples, world_size), batch_size)
    plan = [EvalBatch(indices=batch, num_real=len(batch)) for batch in real]
    padding_source = real[-1] if real else (0,)
    while len(plan) < passes_per_rank:
        plan.append(EvalBatch(indices=padding_source, num_real=0))
    return plan


def weighted_mean(loss_sum: float, count: float) -> float:
    """Sample-weighted mean of batch losses, returning 0.0 when no sample was evaluated."""
    return loss_sum / count if count > 0 else 0.0
