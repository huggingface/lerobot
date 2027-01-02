#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import lerobot.utils.logging_utils as logging_utils
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker


@pytest.fixture
def mock_metrics():
    return {"loss": AverageMeter("loss", ":.3f"), "accuracy": AverageMeter("accuracy", ":.2f")}


def test_average_meter_initialization():
    meter = AverageMeter("loss", ":.2f")
    assert meter.name == "loss"
    assert meter.fmt == ":.2f"
    assert meter.val == 0.0
    assert meter.avg == 0.0
    assert meter.sum == 0.0
    assert meter.count == 0.0


def test_average_meter_update():
    meter = AverageMeter("accuracy")
    meter.update(5, n=2)
    assert meter.val == 5
    assert meter.sum == 10
    assert meter.count == 2
    assert meter.avg == 5


def test_average_meter_reset():
    meter = AverageMeter("loss")
    meter.update(3, 4)
    meter.reset()
    assert meter.val == 0.0
    assert meter.avg == 0.0
    assert meter.sum == 0.0
    assert meter.count == 0.0


def test_average_meter_str():
    meter = AverageMeter("metric", ":.1f")
    meter.update(4.567, 3)
    assert str(meter) == "metric:4.6"


def test_metrics_tracker_initialization(mock_metrics):
    tracker = MetricsTracker(
        batch_size=32, num_frames=1000, num_episodes=50, metrics=mock_metrics, initial_step=10
    )
    assert tracker.steps == 10
    assert tracker.samples == 10 * 32
    assert tracker.episodes == tracker.samples / (1000 / 50)
    assert tracker.epochs == tracker.samples / 1000
    assert "loss" in tracker.metrics
    assert "accuracy" in tracker.metrics


def test_metrics_tracker_step(mock_metrics):
    tracker = MetricsTracker(
        batch_size=32, num_frames=1000, num_episodes=50, metrics=mock_metrics, initial_step=5
    )
    tracker.step()
    assert tracker.steps == 6
    assert tracker.samples == 6 * 32
    assert tracker.episodes == tracker.samples / (1000 / 50)
    assert tracker.epochs == tracker.samples / 1000


def test_metrics_tracker_initialization_with_dp_world(mock_metrics):
    tracker = MetricsTracker(
        batch_size=32,
        num_frames=1000,
        num_episodes=50,
        metrics=mock_metrics,
        initial_step=10,
        dp_world_size=2,
    )
    assert tracker.steps == 10
    assert tracker.samples == 10 * 32 * 2
    assert tracker.episodes == tracker.samples / (1000 / 50)
    assert tracker.epochs == tracker.samples / 1000


def test_metrics_tracker_step_with_dp_world(mock_metrics):
    tracker = MetricsTracker(
        batch_size=32,
        num_frames=1000,
        num_episodes=50,
        metrics=mock_metrics,
        initial_step=5,
        dp_world_size=2,
    )
    tracker.step()
    assert tracker.steps == 6
    assert tracker.samples == (5 * 32 * 2) + (32 * 2)
    assert tracker.episodes == tracker.samples / (1000 / 50)
    assert tracker.epochs == tracker.samples / 1000


def test_metrics_tracker_getattr(mock_metrics):
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=mock_metrics)
    assert tracker.loss == mock_metrics["loss"]
    assert tracker.accuracy == mock_metrics["accuracy"]
    with pytest.raises(AttributeError):
        _ = tracker.non_existent_metric


def test_metrics_tracker_setattr(mock_metrics):
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=mock_metrics)
    tracker.loss = 2.0
    assert tracker.loss.val == 2.0


def test_metrics_tracker_str(mock_metrics):
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=mock_metrics)
    tracker.loss.update(3.456, 1)
    tracker.accuracy.update(0.876, 1)
    output = str(tracker)
    assert "loss:3.456" in output
    assert "accuracy:0.88" in output


def test_metrics_tracker_to_dict(mock_metrics):
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=mock_metrics)
    tracker.loss.update(5, 2)
    metrics_dict = tracker.to_dict()
    assert isinstance(metrics_dict, dict)
    assert metrics_dict["loss"] == 5  # average value
    assert metrics_dict["steps"] == tracker.steps


def test_metrics_tracker_reset_averages(mock_metrics):
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=mock_metrics)
    tracker.loss.update(10, 3)
    tracker.accuracy.update(0.95, 5)
    tracker.reset_averages()
    assert tracker.loss.avg == 0.0
    assert tracker.accuracy.avg == 0.0


def test_average_meter_invalid_reduction():
    with pytest.raises(ValueError):
        AverageMeter("loss", reduction="median")


def test_average_meter_reduction_stored():
    meter = AverageMeter("updt_s", reduction="max")
    assert meter.reduction == "max"


def test_metrics_tracker_reduce_across_ranks_outside_distributed():
    metrics = {"update_s": AverageMeter("update_s", reduction="max")}
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=metrics)
    tracker.update_s = 0.5
    tracker.reduce_across_ranks()  # no-op without an initialized process group
    assert tracker.update_s.avg == 0.5


@pytest.mark.gpu
def test_metrics_tracker_reduce_across_ranks_invokes_all_reduce(monkeypatch):
    captured = {}

    def fake_all_reduce(tensor, op):
        captured["op"] = op
        captured["values"] = tensor.clone()
        # Pretend the slowest rank reported 0.9 instead of this rank's 0.4.
        tensor.fill_(0.9)

    monkeypatch.setattr(logging_utils.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(logging_utils.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(logging_utils.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(logging_utils.dist, "all_gather_object", lambda out, local: None)

    metrics = {
        "loss": AverageMeter("loss"),  # reduction="none" -> not touched
        "update_s": AverageMeter("update_s", reduction="max"),
    }
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=metrics)
    tracker.metrics["late_max"] = AverageMeter("late_max", reduction="max")
    tracker.metrics["late_local"] = AverageMeter("late_local")
    tracker.late_max = 0.6
    tracker.late_local = 0.3
    tracker.loss = 1.0
    tracker.update_s = 0.4
    tracker.reduce_across_ranks()

    assert captured["op"] == logging_utils.dist.ReduceOp.MAX
    assert torch.allclose(captured["values"], torch.tensor([0.6, 0.4], device=captured["values"].device))
    assert tracker.update_s.avg == pytest.approx(0.9)
    assert tracker.late_max.avg == pytest.approx(0.9)
    assert tracker.late_local.avg == pytest.approx(0.3)
    # Metrics without a reduction stay untouched.
    assert tracker.loss.avg == 1.0
    # Invariant: avg == sum / count must hold after reduce, so subsequent .update() calls
    # accumulate against the cluster view rather than the stale per-rank sum.
    meter = tracker.update_s
    assert meter.sum / meter.count == pytest.approx(meter.avg)


def test_metrics_tracker_update_metrics_registers_and_averages():
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics={})
    tracker.update_metrics({"latent_loss": 0.2, "action_loss": 0.4})
    tracker.update_metrics({"latent_loss": 0.4, "action_loss": 0.6})

    # New keys are auto-registered as mean-reduced meters and averaged over the window.
    assert tracker.metrics["latent_loss"].reduction == "mean"
    assert tracker.metrics["latent_loss"].avg == pytest.approx(0.3)
    assert tracker.metrics["action_loss"].avg == pytest.approx(0.5)
    assert tracker.to_dict()["latent_loss"] == pytest.approx(0.3)


def test_metrics_tracker_update_metrics_skips_non_numeric():
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics={})
    tracker.update_metrics({"loss": 0.5, "head_mode": "sparse", "enabled": True})

    # strings and bools ignored
    assert "loss" in tracker.metrics
    assert "head_mode" not in tracker.metrics
    assert "enabled" not in tracker.metrics


def test_metrics_tracker_update_metrics_does_not_override_caller_meter():
    # A policy that echoes "loss" in its output dict must not overwrite the caller-owned,
    # already-aggregated loss meter.
    metrics = {"loss": AverageMeter("loss", ":.3f", reduction="mean")}
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=metrics)
    tracker.loss = 1.0  # caller-set optimized loss
    tracker.update_metrics({"loss": 99.0, "latent_loss": 0.2})

    assert tracker.metrics["loss"].avg == pytest.approx(1.0)  # snapshot ignored
    assert tracker.metrics["latent_loss"].avg == pytest.approx(0.2)


def test_distributed_policy_metrics_align_by_name(monkeypatch):
    tracker = MetricsTracker(batch_size=1, num_frames=8, num_episodes=2, metrics={})
    tracker.update_metrics({"flow_loss": 2.0, "shared": 3.0})
    tracker.update_metrics({"shared": 6.0})
    peer = {"shared": (9.0, 1), "text_loss": (8.0, 1)}

    def gather(out, local):
        out[:] = [local, peer]

    monkeypatch.setattr(logging_utils.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(logging_utils.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(logging_utils.dist, "all_gather_object", gather)
    monkeypatch.setattr(logging_utils.dist, "all_reduce", lambda tensor, op: None)
    tracker.reduce_across_ranks()

    assert tracker.flow_loss.avg == 2.0
    assert tracker.text_loss.avg == 8.0
    assert tracker.shared.avg == 6.0

    tracker.reset_averages()
    tracker.update_metrics({"text_loss": 4.0})
    peer = {"flow_loss": (5.0, 1)}
    tracker.reduce_across_ranks()
    assert tracker.flow_loss.avg == 5.0
    assert tracker.text_loss.avg == 4.0


def test_repeated_policy_metric_reduction_counts_each_update_once(monkeypatch):
    tracker = MetricsTracker(batch_size=1, num_frames=8, num_episodes=2, metrics={})

    def gather(out, local):
        out[:] = [local, local]  # The peer reports the same observations.

    monkeypatch.setattr(logging_utils.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(logging_utils.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(logging_utils.dist, "all_gather_object", gather)

    tracker.update_metrics({"shared": 1.0})
    tracker.reduce_across_ranks()
    tracker.reduce_across_ranks()
    tracker.update_metrics({"shared": 5.0})
    tracker.reduce_across_ranks()
    assert tracker.shared.avg == 3.0


def test_local_meter_keeps_value_when_peer_reports_same_policy_key(monkeypatch):
    tracker = MetricsTracker(1, 8, 2, {"local": AverageMeter("local")})
    tracker.local = 1.0

    def gather(out, local):
        out[:] = [local, {"local": (8.0, 1), "peer_only": (4.0, 1)}]

    monkeypatch.setattr(logging_utils.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(logging_utils.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(logging_utils.dist, "all_gather_object", gather)

    tracker.reduce_across_ranks()
    assert tracker.local.avg == 1.0
    assert tracker.peer_only.avg == 4.0

    tracker.update_metrics({"peer_only": 10.0})
    tracker.reduce_across_ranks()
    assert tracker.local.avg == 1.0
    assert tracker.peer_only.avg == 7.0


def test_metrics_tracker_reduce_across_ranks_mean_and_gloo_device(monkeypatch):
    calls: list[tuple[torch.device, object, list[float]]] = []

    def fake_all_reduce(tensor, op):
        calls.append((tensor.device, op, tensor.tolist()))
        # Simulate two ranks: rank 0 had tensor values, rank 1 had [3.0] for mean and [5.0] for sum.
        if op == dist.ReduceOp.SUM:
            tensor.add_(torch.tensor([3.0], dtype=tensor.dtype, device=tensor.device))
        elif op == dist.ReduceOp.MAX:
            tensor.fill_(9.0)

    monkeypatch.setattr(logging_utils.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(logging_utils.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(logging_utils.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(logging_utils.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(logging_utils.dist, "all_gather_object", lambda out, local: None)
    monkeypatch.setattr(logging_utils.torch.cuda, "is_available", lambda: True)

    metrics = {
        "loss": AverageMeter("loss", reduction="mean"),
        "steps_done": AverageMeter("steps_done", reduction="sum"),
        "update_s": AverageMeter("update_s", reduction="max"),
    }
    tracker = MetricsTracker(batch_size=32, num_frames=1000, num_episodes=50, metrics=metrics)
    tracker.loss = 1.0
    tracker.steps_done = 2.0
    tracker.update_s = 0.4
    tracker.reduce_across_ranks()

    assert all(device.type == "cpu" for device, _, _ in calls)
    assert all(op != dist.ReduceOp.AVG for _, op, _ in calls)
    assert tracker.loss.avg == pytest.approx(2.0)  # (1.0 + 3.0) / 2
    assert tracker.loss.sum / tracker.loss.count == pytest.approx(2.0)
    assert tracker.steps_done.avg == pytest.approx(5.0)  # 2.0 + 3.0
    assert tracker.update_s.avg == pytest.approx(9.0)


@pytest.mark.parametrize(
    ("backend", "cuda_available", "expected_type"),
    [
        ("gloo", True, "cpu"),
        ("gloo", False, "cpu"),
        ("nccl", True, "cuda"),
        ("cpu:gloo,cuda:nccl", True, "cuda"),
    ],
)
def test_reduce_device_follows_backend(monkeypatch, backend, cuda_available, expected_type):
    monkeypatch.setattr(logging_utils.dist, "get_backend", lambda: backend)
    monkeypatch.setattr(logging_utils.torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(logging_utils.torch.cuda, "current_device", lambda: 0)

    assert logging_utils._reduce_device().type == expected_type


def _gloo_reduce_worker(rank: int, world_size: int, store_path: str) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        metrics = {
            "loss": AverageMeter("loss", reduction="mean"),
            "tokens": AverageMeter("tokens", reduction="sum"),
            "step_s": AverageMeter("step_s", reduction="max"),
            "local_only": AverageMeter("local_only", reduction="none"),
        }
        tracker = MetricsTracker(batch_size=4, num_frames=16, num_episodes=2, metrics=metrics)
        tracker.loss = 1.0 if rank == 0 else 3.0
        tracker.tokens = 10.0 if rank == 0 else 20.0
        tracker.step_s = 0.2 if rank == 0 else 0.8
        tracker.local_only = float(rank + 1)

        tracker.reduce_across_ranks()

        assert tracker.loss.avg == pytest.approx(2.0)
        assert tracker.loss.sum / tracker.loss.count == pytest.approx(2.0)
        assert tracker.tokens.avg == pytest.approx(30.0)
        assert tracker.step_s.avg == pytest.approx(0.8)
        assert tracker.local_only.avg == pytest.approx(float(rank + 1))
    finally:
        dist.destroy_process_group()


def test_metrics_tracker_reduce_across_ranks_gloo_multiprocess(tmp_path: Path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo distributed backend is not available")
    store_path = str(tmp_path / "filestore")
    mp.spawn(_gloo_reduce_worker, args=(2, store_path), nprocs=2, join=True)
