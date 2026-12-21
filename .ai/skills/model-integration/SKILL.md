---
name: model-integration
description: >
  Use when adding a new policy to LeRobot (an imitation-learning model, a VLA, a world action model),
  porting a model from a paper or a GitHub repository, converting released weights into a LeRobot
  checkpoint, or checking a policy port before review.
---

## Goal

Add a model to LeRobot as an in-tree policy that loads the released weights, reproduces the paper's number on an in-tree benchmark, and trains with `lerobot-train`.

[`docs/source/bring_your_own_policies.mdx`](../../../docs/source/bring_your_own_policies.mdx) is the contract: the three building blocks, naming, optional dependencies, wiring, benchmark and PR checklist. Read it first. This skill is the workflow around it.

## Setup

1. **Sources.** Search for the paper, the code repository and the released weights (Hub ids or URLs).
2. **Scope.** Which variants and checkpoints to support, in which order.
3. **In-tree or plugin.** In-tree (Path B of the guide) is for a model with released weights and a benchmark result worth shipping with the library. Otherwise suggest an out-of-tree plugin (Path A).

Read the upstream code; don't run it, or its tests, until the user agrees.

## Port the model, not its runtime

An upstream repository contains the model (its modules, weights and losses) and the code that runs it: how checkpoints are stored, how images are resized, where normalization stats come from, which augmentations are applied, how chunks are executed at eval. Port the model as it is. For each piece of the code that runs it, first check whether LeRobot already has a feature that does the same job:

- **Checkpoint format, sidecar files:** the native layout that `save_pretrained` writes, with weights converted offline.
- **Save and load:** the base `PreTrainedPolicy`. Files a processor step needs are saved by its `save_artifacts`.
- **Image and text preprocessing:** a `ProcessorStep`, wrapping the stock `transformers` processor when there is one (`lingbot_vla_v2` does this with `AutoImageProcessor`).
- **Image augmentation:** `--dataset.image_transforms` (`backend=gpu` runs it batched on the device). It is applied by the trainer and not saved with the checkpoint.
- **Normalization stats:** the dataset stats the trainer passes in. `lerobot-edit-dataset --operation.type recompute_stats` recomputes them offline, including for relative actions.
- **Frame history, action chunks:** `observation_delta_indices` and `action_delta_indices` on the config.
- **Optimizer and schedule:** `get_optimizer_preset` and `get_scheduler_preset` on the config.
- **Chunk execution, eval protocol, caches:** the `select_action` queue, `chunk_inference_spec`, `drop_queued_actions`, and `lerobot-eval`.
- **Benchmark environments:** an in-tree `lerobot.sim` integration or an EnvHub environment (see [`simulation-integration`](../simulation-integration/SKILL.md)).
- **Licence of the weights:** the config's `license` field and a callout in the model card.

Upstream usually had a good reason for its own version (fast in its dataloader workers, required by its serving stack). Use the LeRobot feature. When it falls short for this model, describe the gap in the PR, so that the maintainers can address it in the core, rather than working around it inside the policy.

## Research

- **Model:** every component, the pretrained weights it starts from (the Hub repo upstream loads, e.g. `google/paligemma-3b-pt-224`), and whether it exists in `transformers` or `diffusers` at the versions `pyproject.toml` pins.
- **Training and inference:** the losses, which parts are frozen during training, and the number of denoising steps at inference.
- **Disagreements between sources:** the paper, the code and the released config often give different values (e.g. the paper reports 10 denoising steps, the released config uses 5). Follow what the released weights were trained with, and note each difference.
- **Runtime:** how upstream does each item of the list above: where preprocessing runs and on which dtype, where the stats come from, which augmentations, the eval cadence and seeds.
- **Data in and out:** cameras, image size, frames and their stride, state layout, prompt template, action chunk size, actions run per chunk, normalization, gripper conventions.
- **Checkpoints:** format and key layout, sizes, gating. Read each `config.json` and processor file: anything not in the native layout needs converting. `huggingface_hub.HfApi().get_safetensors_metadata(repo_id)` reads safetensors headers without downloading the weights.
- **Benchmark:** which of the paper's reported results are on benchmarks LeRobot already supports (`docs/source/_toctree.yml` lists them under "Benchmarks"). Reproduce the most challenging one, such as RoboCasa365, RoboTwin 2.0 or LIBERO-plus.
- **Licences:** code, weights, every backbone and anything vendored. In-tree, the code ships with LeRobot (Apache-2.0) and the converted weights are republished on the Hub: flag to the user and the maintainers anything that doesn't allow that, or restricts commercial use.
- **Similar LeRobot policies:** the two or three policies in `src/lerobot/policies/` whose architecture is closest to the model's. Use them as a guide: they may have solved the same problems.

## Key principles

**1. Reuse before you write.**

- Take each component from `transformers` or `diffusers` when it exists there. When it needs changes, subclass it and override only what differs, as `policies/pi_gemma.py` does for PaliGemma.
- Never import from another policy's package, except to build on the in-tree policy the model extends (`fineart_vla` on `pi05`). Code meant for several policies goes in a shared module.
- When you copy upstream code, copy only the pieces that are needed, document the source.

**2. Don't assume a device.** The same code runs on CPU, on one GPU and on several GPUs.

- Take the device and dtype from the config, an existing tensor or `next(self.parameters())`, never from a `"cuda"` literal.
- Never write `config.device` or other run-specific values into the config: they get saved into every checkpoint.
- Keep optional kernels such as flash-attention optional, with a fallback (SDPA).

**3. No special cases in shared code.**

- The factory finds a policy by its naming conventions ([In-tree layout](../../../docs/source/bring_your_own_policies.mdx#in-tree-layout) and [Wiring](../../../docs/source/bring_your_own_policies.mdx#wiring)). Nothing in `configs/`, `scripts/`, `processor/` or `policies/factory.py` needs to mention the new policy.
- Don't leave process-wide state changed: global `torch` settings, patched `transformers` classes, logger filters.
- Optional dependencies follow [Heavy / optional dependencies](../../../docs/source/bring_your_own_policies.mdx#heavy--optional-dependencies). The module must import without its extra installed.

**4. The config is the single source of truth.** It is what users set and what gets saved with the checkpoint.

- Every field is used: changing it changes the behaviour.
- Only the user sets values. `__post_init__` may fill in empty fields; nothing else writes to the config.
- Values the dataset already gives (fps, action dimension) are read from it, not duplicated as fields.
- Building a config downloads nothing.

**5. Training and inference see the same data.**

- Preprocessing is written once and used by both paths.
- The delta indices match the frames the model reads at inference. If the model keeps a history, the stride it was trained with must equal how often it predicts at inference (`n_action_steps`): check it in `__post_init__`.
- Thresholds and clips sit on the correct side of the normalizer: a gripper threshold written for normalized values is wrong after unnormalization.

**6. Faithful to upstream, proven with numbers.**

- Keep the upstream module structure and parameter names, so the weights load with near-identity keys.
- Document every deviation in the policy's MDX page. Fix upstream bugs only on purpose, each with a test.
- A number counts once you reproduced it yourself: component parity, the benchmark score, a training run.

## Verify

Prove each claim with the cheapest run that can fail. Changing one input, or passing an obviously wrong value, answers a doubt in seconds. For example, pass stats with a min of -123: if the printed normalizer doesn't show it, the policy overwrites the stats. Fill a field with garbage: if the loss doesn't change, the model never reads it.

1. **Component parity:** each component against the upstream reference, on the real weights, on CPU in float32, with both sides loading the same original weights and the same input.
2. **Tests,** on tiny configs built offline, each catching a real failure: the loss goes down on a fixed batch; `make_policy`, save, reload, `select_action` with the processors; one test per upstream bug fixed. Run them alone: `uv run pytest tests/policies/<name> -x`.
3. **Benchmark:** `lerobot-eval` on the converted checkpoint, at least 50 episodes per suite. Also try a batch size above 1 and an `n_action_steps` override. Put the command, the hardware and the results in the MDX page.
4. **Training round trip:** `lerobot-train` for a few steps, with a save, on a small Hub dataset whose cameras and frame rate differ from the paper's. Reload the saved checkpoint with its saved processors, from an absolute and from a relative path, and run it. Check that the saved JSON files contain no local paths. Save and reload is where new policies break most often.
5. **Pre-commit:** `pre-commit run --all-files` (ruff, typos, bandit, mypy).

Before handing over, go through the PR checklist at the end of the guide.
