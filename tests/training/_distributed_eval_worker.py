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

"""Per-rank worker for test_distributed_eval_loss.py: runs the real evaluation helper under accelerate.

The policy's loss is a per-sample mean. The `stochastic` mode also draws noise inside the forward (weighted by
zero, so the loss is unchanged) and carries a buffer that only training mode may update, to check that padding
forwards leave RNG and buffers alone.
"""

import json
import os
import sys

import torch
from torch.utils.data import DataLoader, Dataset


class _ValueDataset(Dataset):
    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        return {"v": torch.tensor([float(i + 1)]), "index": torch.tensor(i)}


class _ToyPolicy(torch.nn.Module):
    """Batch loss = mean of the values through an identity linear layer, so it is a per-sample mean."""

    def __init__(self, stochastic: bool = False):
        super().__init__()
        self.stochastic = stochastic
        self.lin = torch.nn.Linear(1, 1)
        self.register_buffer("forward_count", torch.zeros(1))
        with torch.no_grad():
            self.lin.weight.fill_(1.0)
            self.lin.bias.fill_(0.0)

    def forward(self, batch):
        x = batch["v"]
        if self.stochastic:
            x = x + 0.0 * torch.randn_like(x)  # consumes RNG, contributes nothing to the value
            if self.training:
                self.forward_count += 1  # a buffer that only training mode may touch
        return self.lin(x).mean(), {}


def _buffer_digest(module: torch.nn.Module) -> float:
    return float(sum(b.double().sum().item() for b in module.buffers()))


def main(
    out_path: str, num_samples: int, batch_size: int, mode: str, num_workers: int, stochastic: bool
) -> None:
    from accelerate import Accelerator

    from lerobot.scripts.lerobot_train import _distributed_eval_loss

    accelerator = Accelerator(cpu=True)
    policy = _ToyPolicy(stochastic=stochastic)
    policy.eval()
    if mode == "ddp":
        policy = torch.nn.parallel.DistributedDataParallel(policy)
    elif mode == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        fully_shard(policy, mesh=init_device_mesh("cpu", (accelerator.num_processes,)))
    elif mode != "plain":
        raise ValueError(f"unknown mode {mode!r}")
    loader = DataLoader(
        _ValueDataset(num_samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers else None,
    )
    rng_before = torch.get_rng_state().clone()
    buffers_before = _buffer_digest(policy)
    loss = _distributed_eval_loss(policy, loader, lambda batch: batch, accelerator, torch.device("cpu"))
    rng_unchanged = bool(torch.equal(rng_before, torch.get_rng_state()))
    buffers_unchanged = _buffer_digest(policy) == buffers_before
    with open(f"{out_path}.{accelerator.process_index}.json", "w") as f:
        json.dump(
            {
                "rank": accelerator.process_index,
                "loss": loss,
                "rng_unchanged": rng_unchanged,
                "buffers_unchanged": buffers_unchanged,
            },
            f,
        )


if __name__ == "__main__":
    main(
        sys.argv[1],
        int(os.environ["EVAL_NUM_SAMPLES"]),
        int(os.environ["EVAL_BATCH_SIZE"]),
        os.environ["EVAL_MODE"],
        int(os.environ.get("EVAL_NUM_WORKERS", "0")),
        os.environ.get("EVAL_STOCHASTIC", "0") == "1",
    )
