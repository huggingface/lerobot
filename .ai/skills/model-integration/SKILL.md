---
name: model-integration
description: >
  Use when adding a new policy to LeRobot (an imitation-learning model, a VLA, a world action model),
  porting a model from a paper or a GitHub repository, or converting released weights into a LeRobot
  checkpoint.
---

## Goal

Add a model to LeRobot as an in-tree policy that loads the released weights, reproduces the paper's number on an
in-tree benchmark, and trains with `lerobot-train`.

[`docs/source/bring_your_own_policies.mdx`](../../../docs/source/bring_your_own_policies.mdx) is the contract: the
three building blocks, naming, optional dependencies, wiring, benchmark and PR checklist. Read it first. This skill is
the workflow around it.

## Setup: gather before starting

1. **Sources.** Ask for the paper, the code repository and the released weights (Hub ids or URLs).
2. **Scope.** Which variants and checkpoints to support, in which order.
3. **In-tree or plugin.** In-tree (Path B of the guide) is for a model with released weights and a benchmark result
   worth shipping with the library. Otherwise suggest an out-of-tree plugin (Path A).

Read the upstream code; don't run it, or its tests, until the user agrees.

## Research

Report each point with `file:line` references into the upstream code.

- **Architecture:** every component, its `from_pretrained` id, and whether it exists in `transformers` or `diffusers`
  at the versions `pyproject.toml` pins.
- **Data in and out:** cameras, image size and normalization, frames and their stride, state layout, prompt template,
  action chunk size, actions run per chunk, normalization scheme, gripper conventions.
- **Training and inference:** losses, frozen parts, precision, denoising steps, and every difference between the
  paper, the code and the released config.
- **Checkpoints:** format and key layout. `huggingface_hub.HfApi().get_safetensors_metadata(repo_id)` reads
  safetensors headers without downloading the weights.
- **Benchmark:** from the paper's tables, the in-tree benchmark that carries its claim. That is the number to
  reproduce.
- **Licences:** code, weights, every backbone and anything vendored: can it ship under Apache-2.0, can the weights be
  republished.
- **In-tree neighbours:** the two or three closest policies in `src/lerobot/policies/`.

Then write a plan (what is reused from where, files, config shape, weight conversion, verification) and confirm it
with the user before writing code.

## Key principles

**1. Reuse before you write.** Take each component from `transformers` or `diffusers` when it exists there. When it
needs changes, subclass it and override only what differs (`policies/pi_gemma.py` does this for PaliGemma). Shared
policy code lives in `policies/common/` (flow matching is in `flow_matching.py`). Never import from another policy's
package; the one exception is subclassing the in-tree policy the model is built on (`fineart_vla` on `pi05`). Copy
upstream code only when nothing else fits, and keep it short, attributed and lint-clean.

**2. Run on any device.** The same code trains on several GPUs and runs its tests on CPU.

- No hardcoded `"cuda"`; take the device and dtype from an existing tensor or `next(self.parameters())`.
- Load weights on CPU and let the trainer place the model (`resolve_safetensors_device()`): on several GPUs,
  `config.device` sends every process to GPU 0.
- Never write `config.device` or other run-specific state into the config: it is saved with the checkpoint.
- Default to `float32`. Mixed precision comes from `--accelerator.mixed_precision=bf16`, not from an unconditional
  `torch.autocast` or a `bfloat16` default.
- Keep flash-attention optional, with an SDPA fallback.

**3. Follow the conventions; don't special-case.** The factory finds a policy by its name: `register_subclass`,
`<Name>Config`, `<Name>Policy`, `make_<name>_pre_post_processors`. Nothing in `configs/`, `scripts/` or
`policies/factory.py` mentions the policy. Override only `forward`, `select_action`, `predict_action_chunk`, `reset`
and `get_optim_params`. Optional dependencies go in an extra built from the `*-dep` aliases and added to `all`, with
imports behind `if TYPE_CHECKING or _x_available:` and `require_package(...)`.

**4. The config is the single source of truth.** Every field is read by the code, and `__post_init__` never
overwrites a field the user can set, otherwise `--policy.<field>=...` is silently ignored. Derive what you can from the
dataset instead of asking the user to keep two values in sync. Configs build offline with their defaults: load
backbones in the policy, not in the config.

**5. Train and inference see the same data.** The delta indices match the frames the model reads at inference.
Preprocessing is written once and used by both paths. Numeric steps sit on the correct side of the normalizer (a
threshold written for normalized values is wrong after unnormalization). Keep tensors on the GPU and batched: no
round trips through numpy or PIL in `forward`.

**6. Ship a native, self-contained checkpoint.** Convert the released weights offline with a script that isn't part of
the PR: it maps the keys, loads them with `strict=True` and saves with `save_pretrained` plus the processors. No
foreign-format loader or `torch.load` in-tree. The checkpoint reloads from a Hub id, an absolute path and a relative
path, and every custom processor step saves its settings (`get_config`).

**7. Faithful to upstream, proven with numbers.** Keep the upstream module structure and parameter names so the
weights load with near-identity keys. Document every deviation in the policy's MDX page, and fix upstream bugs only on
purpose, each with a test. A number counts once you reproduced it: component parity, the benchmark score, a training
run.

## Integration checklist

- [ ] `src/lerobot/policies/<name>/`: `__init__.py` (eager re-export), `configuration_<name>.py`,
      `modeling_<name>.py`, `processor_<name>.py`, `README.md` symlinked to `docs/source/policy_<name>_README.md`
- [ ] Wiring: `policies/__init__.py` (config only), `templates/lerobot_modelcard_template.md`, the root `README.md`
      models table, `docs/source/<name>.mdx` in `_toctree.yml`
- [ ] Extra in `pyproject.toml`, then `uv lock`
- [ ] Apache-2.0 header on every new file, tests included
- [ ] Conversion script and component parity (kept out of the PR)
- [ ] Tests, benchmark result, published checkpoint

## Verify

1. **Component parity:** each component against the upstream reference, on the real weights, on CPU in float32, with
   both sides loading the same original weights and the same input.
2. **Tests,** on tiny configs built offline, each catching a real failure: the loss goes down on a fixed batch;
   `make_policy`, save, reload from a relative path, `select_action` with the processors; one test per upstream bug
   fixed. Run them alone: `uv run pytest tests/policies/<name> -x`.
3. **Benchmark:** `lerobot-eval` on the converted checkpoint, at least 50 episodes per suite. Put the command, the
   hardware and the results in the MDX page.
4. **Training:** `lerobot-train` for a few steps on a small Hub dataset with a save, then load the checkpoint and run
   it. Save and reload is where new policies break most often.

Hand the branch to the user. Push, upload to the Hub or open a PR only when the user asks.
