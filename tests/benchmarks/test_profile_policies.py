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

import copy
import itertools
import json
import statistics
from types import SimpleNamespace

import pytest
import torch

# The profiling script builds a dataset through the training config.
pytest.importorskip("datasets", reason="benchmarks/profile_policies.py needs the dataset extra")

from benchmarks import profile_policies  # noqa: E402
from benchmarks.profile_policies import (
    break_even_calls,
    cold_start_overhead_ms,
    compare_outputs,
    compare_saved_outputs,
    compare_with_baseline,
    make_inference_step,
    measure,
    percentile,
)

pytestmark = pytest.mark.dataset


class FakeClock:
    """Advance a fake clock by a chosen duration each time the measured step runs."""

    def __init__(self, costs):
        self.now = 0.0
        self.costs = iter(costs)

    def perf_counter(self):
        return self.now

    def step(self, batch):
        self.now += next(self.costs)
        return torch.ones(1, 2, 3)


def run_with_clock(monkeypatch, costs, warmup, iterations, **kwargs):
    clock = FakeClock(costs)
    monkeypatch.setattr(profile_policies.time, "perf_counter", clock.perf_counter)
    return measure(clock.step, {}, torch.device("cpu"), warmup, iterations, label="test", **kwargs)


def test_percentile_uses_the_smallest_sample_at_or_above_the_quantile():
    samples = list(range(1, 101))
    assert percentile(samples, 0.95) == 95
    assert percentile(samples, 0.99) == 99
    # With fewer than 100 samples the 99th percentile is the maximum.
    assert percentile([1.0, 2.0, 3.0], 0.99) == 3.0


def test_measure_times_warmup_separately_from_steady_state(monkeypatch):
    result = run_with_clock(monkeypatch, [0.5, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1], warmup=3, iterations=4)

    assert result["status"] == "success"
    assert result["warmup_samples_ms"] == pytest.approx([500.0, 200.0, 100.0])
    assert result["first_call_ms"] == pytest.approx(500.0)
    # Steady-state statistics only use the samples taken after warm-up.
    assert result["samples_ms"] == pytest.approx([100.0] * 4)
    assert result["mean_ms"] == pytest.approx(100.0)
    assert result["median_ms"] == pytest.approx(100.0)
    assert result["std_ms"] == pytest.approx(0.0)
    assert result["min_ms"] == pytest.approx(100.0)
    assert result["max_ms"] == pytest.approx(100.0)
    # The session time is the running sum of every call, warm-up included.
    assert result["session_cumulative_ms"] == pytest.approx(
        [500.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0]
    )


def test_measure_without_warmup_reports_no_first_call(monkeypatch):
    result = run_with_clock(monkeypatch, [0.1, 0.1], warmup=0, iterations=2)

    assert result["warmup_samples_ms"] == []
    assert result["first_call_ms"] is None
    assert result["cold_start_overhead_ms"] is None


def test_measure_saves_the_first_steady_state_output_off_device(monkeypatch, tmp_path):
    path = tmp_path / "inference_output.pt"
    run_with_clock(monkeypatch, [0.1, 0.1], warmup=1, iterations=1, output_path=path)

    saved = torch.load(path, weights_only=True)
    assert isinstance(saved, torch.Tensor)
    assert saved.device.type == "cpu"
    assert torch.equal(saved, torch.ones(1, 2, 3))


def test_measure_rejects_invalid_counts():
    with pytest.raises(ValueError, match="warmup must be nonnegative"):
        measure(lambda batch: None, {}, torch.device("cpu"), -1, 1)
    with pytest.raises(ValueError, match="iterations must be positive"):
        measure(lambda batch: None, {}, torch.device("cpu"), 1, 0)


def test_measure_on_cpu_never_synchronizes_cuda(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("torch.cuda.synchronize must not be called for a CPU device")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    run_with_clock(monkeypatch, [0.1, 0.1], warmup=1, iterations=1)


def test_cold_start_overhead_is_the_warmup_time_beyond_steady_state():
    assert cold_start_overhead_ms([100.0, 10.0, 10.0], 10.0) == pytest.approx(90.0)
    assert cold_start_overhead_ms([10.0], 10.0) == pytest.approx(0.0)
    assert cold_start_overhead_ms([], 10.0) is None


def synthetic_run(steady_ms, cold_start_ms, calls):
    """Build a noise-free session of `calls` calls whose first call carries `cold_start_ms` extra."""
    samples = [steady_ms + cold_start_ms] + [steady_ms] * (calls - 1)
    return {
        "median_ms": steady_ms,
        "cold_start_overhead_ms": cold_start_overhead_ms(samples[:1], steady_ms),
        "session_cumulative_ms": list(itertools.accumulate(samples)),
    }


def test_break_even_matches_the_closed_form():
    # The candidate saves 2 ms per call but pays 9 ms more before reaching steady state.
    comparison = break_even_calls(synthetic_run(10.0, 0.0, 30), synthetic_run(8.0, 9.0, 30))

    assert comparison["status"] == "break_even_reached"
    assert comparison["steady_state_speedup"] == pytest.approx(1.25)
    assert comparison["estimated_break_even_call"] == 5
    assert comparison["measured_break_even_call"] == 5


def test_break_even_needs_one_more_call_when_the_session_costs_are_equal():
    comparison = break_even_calls(synthetic_run(10.0, 0.0, 30), synthetic_run(8.0, 8.0, 30))

    # Four calls cost exactly the same in both runs, so only the fifth one is strictly ahead.
    assert comparison["estimated_break_even_call"] == 5
    assert comparison["measured_break_even_call"] == 5


def test_break_even_beyond_the_tested_grid_is_reported_as_not_reached():
    comparison = break_even_calls(synthetic_run(10.0, 0.0, 4), synthetic_run(8.0, 9.0, 4))

    assert comparison["estimated_break_even_call"] == 5
    assert comparison["measured_break_even_call"] is None
    assert comparison["measured_calls_compared"] == 4
    assert comparison["status"] == "no_break_even_on_tested_grid"


def test_break_even_without_steady_state_speedup():
    comparison = break_even_calls(synthetic_run(10.0, 0.0, 10), synthetic_run(10.0, 0.0, 10))
    assert comparison["status"] == "no_steady_state_speedup"
    assert comparison["estimated_break_even_call"] is None

    comparison = break_even_calls(synthetic_run(10.0, 0.0, 10), synthetic_run(12.0, 0.0, 10))
    assert comparison["status"] == "no_steady_state_speedup"


def test_break_even_when_the_candidate_starts_faster():
    comparison = break_even_calls(synthetic_run(10.0, 5.0, 10), synthetic_run(8.0, 3.0, 10))

    assert comparison["status"] == "faster_from_first_call"
    assert comparison["estimated_break_even_call"] == 1
    assert comparison["measured_break_even_call"] == 1


def test_break_even_ignores_a_latency_difference_within_the_sample_noise():
    # 0.5 ms gained per call is smaller than the spread of the samples of either run.
    baseline = {**synthetic_run(10.0, 0.0, 10), "std_ms": 2.0}
    candidate = {**synthetic_run(9.5, 9.0, 10), "std_ms": 1.5}

    comparison = break_even_calls(baseline, candidate)

    assert comparison["status"] == "within_measurement_noise"
    assert comparison["latency_gain_ms"] == pytest.approx(0.5)
    assert comparison["latency_noise_ms"] == 2.0
    assert comparison["estimated_break_even_call"] is None
    # The measured cumulative time is still reported.
    assert comparison["measured_break_even_call"] is None


def test_break_even_is_inconclusive_without_warmup_samples():
    baseline = synthetic_run(10.0, 0.0, 10)
    baseline["cold_start_overhead_ms"] = None

    comparison = break_even_calls(baseline, synthetic_run(8.0, 9.0, 10))

    assert comparison["status"] == "inconclusive"
    assert comparison["estimated_break_even_call"] is None


def test_measured_break_even_is_the_last_call_after_which_the_candidate_stays_ahead():
    baseline = synthetic_run(10.0, 0.0, 6)
    candidate = synthetic_run(10.0, 0.0, 6)
    # Faster at call 2, slower again at call 4, ahead from call 5 on.
    candidate["session_cumulative_ms"] = [20.0, 19.0, 29.0, 40.0, 49.0, 58.0]
    candidate["median_ms"] = 9.9

    comparison = break_even_calls(baseline, candidate)

    assert comparison["measured_break_even_call"] == 5


class QueuedPolicy:
    """Serve later calls from an action queue until reset, like chunking policies do."""

    config = SimpleNamespace(type="act")

    def __init__(self):
        self.queued = False
        self.resets = 0

    def reset(self):
        self.queued = False
        self.resets += 1

    def eval(self):
        return self

    def select_action(self, batch):
        if self.queued:
            return torch.zeros(1)
        self.queued = True
        return torch.ones(1)


class IdentityAutocast:
    def autocast(self):
        return torch.inference_mode()


def test_inference_step_resets_the_action_queue_before_every_call(monkeypatch):
    policy = QueuedPolicy()
    step = make_inference_step(policy, IdentityAutocast())

    for _ in range(5):
        assert torch.equal(step({}), torch.ones(1))

    assert policy.resets == 5


def test_compare_outputs():
    baseline = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    result = compare_outputs(baseline, baseline.clone())

    assert result["bitwise_equal"] and result["allclose"]
    assert result["same_shape"] and result["same_dtype"]
    assert result["baseline_finite"] and result["candidate_finite"]
    assert result["max_abs_error"] == 0.0

    # allclose accepts |a - b| <= atol + rtol * |b|: 0.02 on a 2.0 entry is within the default
    # rtol=1e-2 with atol=1e-3 (0.021); 0.5 is not.
    result = compare_outputs(baseline, baseline + torch.tensor([[0.0, 0.02], [0.0, 0.0]]))
    assert not result["bitwise_equal"] and result["allclose"]
    assert result["max_abs_error"] == pytest.approx(0.02, abs=1e-6)
    assert result["mean_abs_error"] == pytest.approx(0.005, rel=1e-3)
    assert result["relative_l2_error"] == pytest.approx(0.02 / 30**0.5, rel=1e-3)

    result = compare_outputs(baseline, baseline + torch.tensor([[0.0, 0.5], [0.0, 0.0]]))
    assert not result["allclose"]

    # The same 0.02 difference is a mismatch under a tighter tolerance.
    assert not compare_outputs(
        baseline, baseline + torch.tensor([[0.0, 0.02], [0.0, 0.0]]), rtol=1e-3, atol=1e-5
    )["allclose"]

    result = compare_outputs(baseline, torch.tensor([[1.0, 2.0], [3.0, float("nan")]]))
    assert not result["candidate_finite"]
    assert not result["allclose"]

    result = compare_outputs(baseline, baseline.float().to(torch.bfloat16))
    assert not result["same_dtype"]


def saved_run(seed=1000, **overrides):
    row = {
        "dataset": "lerobot/pusht",
        "dataset_revision": None,
        "dataset_episodes": [0],
        "batch_size": 1,
        "seed": seed,
        "warmup": 3,
        "inference": {"status": "success"},
    }
    row.update(overrides)
    return row


def test_compare_saved_outputs_requires_matching_runs(tmp_path):
    baseline_row, row = saved_run(), saved_run(seed=7)
    for directory in (tmp_path / "baseline", tmp_path / "candidate"):
        directory.mkdir()
        torch.save(torch.ones(1, 2), directory / "inference_output.pt")

    result = compare_saved_outputs(baseline_row, row, tmp_path / "baseline", tmp_path / "candidate")

    assert result == {"status": "unverified", "reason": "dataset, batch size, seed and warm-up must match"}

    row["seed"] = 1000
    result = compare_saved_outputs(baseline_row, row, tmp_path / "baseline", tmp_path / "candidate")
    assert result["status"] == "within_tolerance"
    assert result["same_sampling_noise"] is False

    (tmp_path / "candidate" / "inference_output.pt").unlink()
    result = compare_saved_outputs(baseline_row, row, tmp_path / "baseline", tmp_path / "candidate")
    assert result["status"] == "unverified"
    assert "before outputs were saved" in result["reason"]


def test_compare_saved_outputs_reports_a_mismatch_and_honors_the_tolerance(tmp_path):
    baseline_row, row = saved_run(), saved_run()
    for directory, value in ((tmp_path / "baseline", 1.0), (tmp_path / "candidate", 1.005)):
        directory.mkdir()
        torch.save(torch.full((1, 2), value), directory / "inference_output.pt")

    result = compare_saved_outputs(baseline_row, row, tmp_path / "baseline", tmp_path / "candidate")

    assert result["status"] == "within_tolerance"
    assert result["rtol"] == 1e-2 and result["atol"] == 1e-3

    result = compare_saved_outputs(
        baseline_row, row, tmp_path / "baseline", tmp_path / "candidate", rtol=1e-3, atol=1e-5
    )
    assert result["status"] == "mismatch"
    assert result["max_abs_error"] == pytest.approx(0.005, abs=1e-6)


def test_compare_with_baseline_handles_an_untimed_baseline(tmp_path):
    row = saved_run(inference=synthetic_run(10.0, 0.0, 10))
    legacy = {"inference": {"status": "success", "median_ms": 10.0}}

    comparison = compare_with_baseline(legacy, row, tmp_path, tmp_path)

    assert comparison == {
        "inference": {"status": "inconclusive", "reason": "baseline warm-up calls were not timed"}
    }


def test_compare_outputs_with_different_shapes():
    result = compare_outputs(torch.ones(1, 2), torch.ones(1, 3))

    assert not result["same_shape"]
    assert not result["allclose"]
    assert result["reason"] == "outputs have different shapes"


def test_compare_with_baseline_skips_unmeasured_and_failed_modes(tmp_path):
    for directory in (tmp_path / "baseline", tmp_path / "candidate"):
        directory.mkdir()
        torch.save(torch.ones(1), directory / "inference_output.pt")
    baseline_row = saved_run(
        inference=synthetic_run(10.0, 0.0, 10), training={"status": "failed", "error": "oom"}
    )
    row = copy.deepcopy(baseline_row)
    row["inference"] = synthetic_run(8.0, 9.0, 10)

    comparison = compare_with_baseline(baseline_row, row, tmp_path / "baseline", tmp_path / "candidate")

    assert set(comparison) == {"inference", "training"}
    assert comparison["inference"]["estimated_break_even_call"] == 5
    assert comparison["inference"]["output_consistency"]["status"] == "within_tolerance"
    assert comparison["training"] == {"status": "failed", "reason": "one of the runs failed"}


def test_results_are_json_serializable(monkeypatch, tmp_path):
    result = run_with_clock(monkeypatch, [0.5, 0.1, 0.1], warmup=1, iterations=2)
    comparison = break_even_calls(result, copy.deepcopy(result))

    assert (
        json.loads(json.dumps({"inference": result, "baseline_comparison": comparison}))["inference"]
        == result
    )


def test_statistics_match_the_standard_library(monkeypatch):
    samples = [5.0, 7.0, 9.0, 1.0, 3.0]
    result = run_with_clock(monkeypatch, [0.001] + samples, warmup=1, iterations=len(samples))

    assert result["mean_ms"] == pytest.approx(statistics.fmean(samples) * 1000)
    assert result["median_ms"] == pytest.approx(statistics.median(samples) * 1000)
    assert result["std_ms"] == pytest.approx(statistics.stdev(samples) * 1000)
