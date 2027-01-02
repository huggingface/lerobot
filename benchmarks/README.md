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

`result.json` holds raw latency samples, median and p95 (ms), peak allocated/reserved CUDA memory (bytes), and policy, dataset, commit, device, dtype, batch size and configuration metadata (with a fingerprint for comparing setups).

- **Inference:** reset policy state and call `predict_action_chunk` on the frames each policy reads at inference (`inference_frame_offsets`), so every call generates a chunk. LingBot keeps its fixed per-episode prompt.
- **Training:** reuse `lerobot_train.update_policy` (backward, clipping, optimizer, scheduler). Gaussian actor uses the SAC update.
- **Timing:** excludes downloads, setup, preprocessing, batch copies, warmup and tracing; the accelerator is synchronized around each call. This measures model calls on a fixed batch, not data throughput or task success.

## CI

[`model_profiling.yml`](../.github/workflows/model_profiling.yml) runs weekly and on manual dispatch. It profiles each policy listed in [`policies.json`](policies.json) (extra to install plus CLI arguments) in its own environment with a 10-minute limit, and uploads `model-profiling-<policy>` artifacts holding `result.json`, effective configs and optional traces. Failures are recorded and do not stop other policies.

Aggregation, history, regression comparison and notifications live outside this repository in the [health dashboard Space](https://huggingface.co/spaces/lerobot/health-dashboard), which reads these artifacts.
