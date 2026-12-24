# Policy profiling

Profile fresh-action inference and training updates for LeRobot policies on one fixed dataset batch, without changing the normal training loop. Reward models have a separate registry and are outside this benchmark.

```bash
uv sync --locked --extra training
uv run python benchmarks/profile_policies.py \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/pusht --dataset.episodes='[0]' \
  --batch_size=1 --output_dir=profiling-results/act
```

Use `--profile_mode=inference|training|both` (default `both`), `--warmup` (3), `--iterations` (10), and `--trace=true` for a separate Torch trace (open in [Perfetto](https://ui.perfetto.dev/)). All ordinary policy, processor, dataset and optimizer CLI arguments are accepted. This is a single-device benchmark; streaming, distributed training, PEFT and resume are unsupported.

## Measurements

`result.json` holds raw latency samples, mean, median, p95 and p99 (ms), peak allocated/reserved CUDA memory (bytes), and policy, dataset, commit, device, dtype, batch size and configuration metadata (with a fingerprint for comparing setups).

- **Inference:** reset policy state and call `select_action` per sample, so action-queue hits never make it look faster. LingBot keeps its fixed per-episode prompt.
- **Training:** reuse `lerobot_train.update_policy` (backward, clipping, optimizer, scheduler). Gaussian actor uses the SAC update.
- **Timing:** excludes downloads, setup, preprocessing, batch copies and tracing; the accelerator is synchronized around each call. This measures model calls on a fixed batch, not data throughput or task success.
- **Percentiles:** the smallest sample at or above the quantile. With 10 samples, p99 is the maximum.

## Cold start

Warm-up calls are timed as well, but kept apart from the steady-state samples:

- `warmup_samples_ms`: one synchronized latency per warm-up call, in order.
- `first_call_ms`: the first call after setup. Lazy `torch.compile`, kernel autotuning and allocator growth land here, so report it separately from steady state.
- `session_cumulative_ms`: running sum of every timed call, warm-up included. Batch copies between calls are not part of it.
- `cold_start_overhead_ms`: warm-up time minus the same number of calls at the steady-state median.

The first call is not the time from launching the process: model loading, dataset access and preprocessing stay outside the timing, as for every other sample. With the default of three warm-up calls the overhead estimate is coarse; raise `--warmup` for a longer view.

## Comparing two configurations

Run the reference configuration once, then point a second run at its `result.json`:

```bash
uv run python benchmarks/profile_policies.py \
  --policy.type=smolvla --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero_plus --dataset.episodes='[0]' \
  --batch_size=1 --policy.compile_model=true --policy.compile_mode=default \
  --baseline=profiling-results/smolvla/result.json --output_dir=profiling-results/smolvla-compiled
```

Each run keeps its own process, so compiled code, caches and memory statistics of the two configurations never mix. `baseline_comparison` in the new `result.json` reports, per measured mode:

- `steady_state_speedup`: baseline median latency over candidate median latency.
- `estimated_break_even_call`: with a session of `N` calls costing `cold_start_overhead_ms + N × median`, the first `N` at which the candidate is strictly cheaper. It needs a steady-state speedup: the status is `no_steady_state_speedup` when the candidate is not faster, and `within_measurement_noise` when the median gain is not larger than the standard deviation of either run's samples. No estimate is given in those cases.
- `measured_break_even_call`: the earliest call after which the candidate's measured cumulative time stays below the baseline's for the rest of the shorter run. It is reported even when the latency difference is within noise, so read it together with the status. `no_break_even_on_tested_grid` means the candidate was never ahead on the measured calls; raise `--warmup` and `--iterations` to reach the estimate.
- `output_consistency` (inference only): the action tensor of the first steady-state call is saved as `inference_output.pt`, and the two are compared with `torch.allclose` (rtol and atol from `--output_rtol` and `--output_atol`, 1e-2 and 1e-3 by default), maximum and mean absolute error and relative L2 error. The comparison needs the same dataset revision, episodes, batch size, seed and warm-up count, so that both runs feed the same observation; otherwise it is `unverified`.

The status of the output comparison is `within_tolerance` or `mismatch`. It is not a pass or fail of the candidate: each run samples its own action noise, and a compiled policy can draw a different sequence than an eager one with the same seed. On SmolVLA, two runs that differed by 1.7 in maximum absolute error produced outputs within 0.007 of each other once the same noise was passed to both. The default tolerance accepts the floating-point reordering of `torch.compile`, which changed the actions by up to about 0.007 on that model; use a tighter one to compare runs of the same configuration. Matching outputs on one fixed input do not show that task success rates match.

Repeated runs of one configuration differ by a few percent in median latency on the same GPU, more than the spread of the samples inside a run. A speedup of that order therefore needs several runs of both configurations before it means anything, and the first-call time of a compiled policy depends on whether the Inductor cache was already warm.

Neither number is a control frequency: a policy that executes `n_action_steps` actions per chunk amortizes one call over that many steps.

## CI

[`model_profiling.yml`](../.github/workflows/model_profiling.yml) runs weekly and on manual dispatch. It profiles each policy listed in [`policies.json`](policies.json) (extra to install plus CLI arguments) in its own environment with a 10-minute limit, and uploads `model-profiling-<policy>` artifacts holding `result.json`, effective configs and optional traces. Failures are recorded and do not stop other policies.

Aggregation, history, regression comparison and notifications live outside this repository in the [health dashboard Space](https://huggingface.co/spaces/lerobot/health-dashboard), which reads these artifacts.
