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

"""The training eval loss equals the single-process per-sample mean for sample-mean losses, for every world size
and batch size tested here. Multi-rank cases run as real Gloo processes on CPU, in plain, real DDP and FSDP2 modes.
"""

import glob
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

pytest.importorskip("accelerate", reason="accelerate is required (install lerobot[training])")

from accelerate import Accelerator  # noqa: E402

from lerobot.scripts.lerobot_train import _distributed_eval_loss  # noqa: E402
from tests.training._distributed_eval_worker import _ToyPolicy, _ValueDataset  # noqa: E402

WORKER = Path(__file__).with_name("_distributed_eval_worker.py")
# (world, num_samples, batch_size) triples where at least one rank must run a padding forward (checked in the test).
PADDING_CASES = [(2, 5, 2), (2, 5, 1), (2, 7, 3), (4, 5, 1), (4, 9, 2)]


def _reference(num_samples: int) -> float:
    return sum(range(1, num_samples + 1)) / num_samples


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("num_samples", [1, 7, 11])
@pytest.mark.parametrize("batch_size", [1, 2, 3, 4])
def test_single_process_loss_is_the_per_sample_mean(num_samples, batch_size, num_workers):
    accelerator = Accelerator(cpu=True)
    if accelerator.num_processes != 1:
        pytest.skip("single-process reference")
    loader = DataLoader(
        _ValueDataset(num_samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers else None,
    )
    loss = _distributed_eval_loss(_ToyPolicy(), loader, lambda b: b, accelerator, torch.device("cpu"))
    assert loss == pytest.approx(_reference(num_samples), rel=1e-6)


def test_single_process_eval_does_not_touch_rng_or_buffers():
    accelerator = Accelerator(cpu=True)
    if accelerator.num_processes != 1:
        pytest.skip("single-process check")
    policy = _ToyPolicy(stochastic=True).eval()
    loader = DataLoader(_ValueDataset(7), batch_size=3, shuffle=False)
    rng_before = torch.get_rng_state().clone()
    buffers_before = {k: v.clone() for k, v in policy.named_buffers()}
    loss = _distributed_eval_loss(policy, loader, lambda b: b, accelerator, torch.device("cpu"))
    assert torch.equal(rng_before, torch.get_rng_state())
    assert all(torch.equal(buffers_before[k], v) for k, v in policy.named_buffers())
    assert loss == pytest.approx(_reference(7), rel=1e-6)



@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_single_process_eval_does_not_touch_mps_rng():
    accelerator = Accelerator(cpu=True)
    if accelerator.num_processes != 1:
        pytest.skip("single-process check")
    device = torch.device("mps")
    policy = _ToyPolicy(stochastic=True).to(device).eval()
    loader = DataLoader(_ValueDataset(7), batch_size=3, shuffle=False)
    rng_before = torch.mps.get_rng_state().clone()
    loss = _distributed_eval_loss(policy, loader, lambda b: b, accelerator, device)
    assert torch.equal(rng_before, torch.mps.get_rng_state())
    assert loss == pytest.approx(_reference(7), rel=1e-6)

def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _run_ranks(
    tmp_path: Path,
    world: int,
    num_samples: int,
    batch_size: int,
    mode: str,
    num_workers: int = 0,
    stochastic: bool = False,
) -> list[dict]:
    port = _free_port()
    out = tmp_path / "result"
    procs = []
    for rank in range(world):
        env = {
            **os.environ,
            "RANK": str(rank),
            "WORLD_SIZE": str(world),
            "LOCAL_RANK": str(rank),
            "LOCAL_WORLD_SIZE": str(world),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "EVAL_NUM_SAMPLES": str(num_samples),
            "EVAL_BATCH_SIZE": str(batch_size),
            "EVAL_MODE": mode,
            "EVAL_NUM_WORKERS": str(num_workers),
            "EVAL_STOCHASTIC": "1" if stochastic else "0",
        }
        procs.append(
            subprocess.Popen(
                [sys.executable, str(WORKER), str(out)],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        )
    errors = []
    for proc in procs:
        try:
            _, err = proc.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
            errors.append("timeout")
        if proc.returncode:
            errors.append(err.decode(errors="replace")[-500:])
    assert not errors, errors
    results = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(f"{out}.*.json"))]
    assert len(results) == world
    return results


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("num_samples,batch_size", [(7, 2), (7, 3), (11, 2), (5, 4)])
@pytest.mark.parametrize("mode", ["plain", "ddp", "fsdp2"])
def test_multi_rank_loss_matches_single_process_reference(tmp_path, world, num_samples, batch_size, mode):
    for result in _run_ranks(tmp_path, world, num_samples, batch_size, mode):
        assert result["loss"] == pytest.approx(_reference(num_samples), rel=1e-6)


@pytest.mark.parametrize("world,num_samples,batch_size", PADDING_CASES)
@pytest.mark.parametrize("mode", ["plain", "fsdp2"])
def test_padding_forwards_keep_loss_rng_and_buffers_intact(tmp_path, world, num_samples, batch_size, mode):
    """Padding forwards run on the stochastic policy: the loss stays exact, and neither the RNG stream nor the
    buffers change on any rank. DataLoader workers (2 per rank) feed the batches."""
    from lerobot.utils.eval_plan import rank_eval_plan

    padding = sum(
        1
        for r in range(world)
        for step in rank_eval_plan(num_samples, batch_size, r, world)
        if step.num_real == 0
    )
    assert padding > 0, "this case must exercise padding forwards"
    for result in _run_ranks(tmp_path, world, num_samples, batch_size, mode, num_workers=2, stochastic=True):
        assert result["loss"] == pytest.approx(_reference(num_samples), rel=1e-6)
        assert result["rng_unchanged"], f"rank {result['rank']} advanced the RNG"
        assert result["buffers_unchanged"], f"rank {result['rank']} changed a buffer"
