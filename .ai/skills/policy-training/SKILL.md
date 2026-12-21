---
name: policy-training
description: >
  Use when training or fine-tuning a policy on a LeRobot dataset, choosing a GPU or running the training on
  Hugging Face Jobs, resuming a run, or finding out why a trained policy doesn't work on the robot or in simulation.
---

## Goal

A policy trained on the user's dataset that succeeds at the task, measured on the robot or in simulation.

[`docs/source/train_policy.mdx`](../../../docs/source/train_policy.mdx) is the reference for the command and its options, [`docs/source/policies.mdx`](../../../docs/source/policies.mdx) for choosing a policy, and the policy's own page for its recommended settings. Read them first. This skill is the workflow around them.

## Setup

1. **The dataset.** Its Hub id. Check it briefly: number of episodes, fps, camera names.
2. **The policy.** From scratch (`--policy.type`) or fine-tuned from a pretrained checkpoint (`--policy.path`). Small datasets of one task suit a small policy from scratch; for a large dataset of several tasks, fine-tuning a pretrained checkpoint is often faster and will generalize better. A fine-tuned policy inherits the licence of its checkpoint, and of the dataset: check that it allows what the user plans, for example publishing the policy or commercial use.
3. **Where to train.** The user's own GPU, Hugging Face Jobs, or several GPUs. Check that the policy fits the memory with [Which GPU do I need?](../../../docs/source/hardware_guide.mdx).
4. **How success is measured.** Agree on it with the user before training: on the real robot, which only the user can run ([`run_policy.mdx`](../../../docs/source/run_policy.mdx)); in a simulation, which you can run yourself with `lerobot-eval` (a benchmark, or a twin of their setup built with [`real2sim`](../real2sim/SKILL.md) skill, which is extra work); or both.
5. **Push to the Hub.** The user must be logged in (`hf auth login`) with a token that has write access to `--policy.repo_id`, and have enough Hub storage for the policy and its checkpoints, which are often larger than the policy itself.

## Training on Hugging Face Jobs

When the user has no suitable GPU, or the policy needs more memory than they have, train on [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs.md): add `--job.target=<flavor>` to the same `lerobot-train` command. The job runs in the cloud, billed per second, and uploads the policy to `--policy.repo_id` when it ends. `hf jobs hardware` lists the flavors and their prices. The details (timeouts, private dataset upload, following and cancelling a job) are in the "Go further" section of [`train_policy.mdx`](../../../docs/source/train_policy.mdx).

- For training curves, follow [Step 4: Watch training](../../../docs/source/train_policy.mdx#step-4-watch-training).
- Add `--save_checkpoint_to_hub=true` for a long run, so that checkpoints survive a failure and the run can be resumed from the Hub.
- Ask the user whether they have a preferred flavor; otherwise suggest one that fits the policy and the dataset size. Give the estimate of principle 1 before starting.

## Key principles

**1. Measure before a long run.** It's always better to run a few steps first, on the hardware of the real run, and read the time per step and the peak memory from the log. Then choose the number of steps from the dataset size ([Training time](../../../docs/source/hardware_guide.mdx#training-time)), this lets you estimate the duration, cost and the storage the checkpoints will use before starting.

**2. Keep the policy's own settings.** When fine-tuning, `--policy.path` loads the checkpoint's configuration, and the policy's page lists the settings it was trained with. Change only what the dataset requires.

**3. The dataset defines what the policy sees.** Its fps, cameras, state and actions become the policy's inputs and outputs, and its stats normalize them. Fix the dataset rather than working around it in the training command.

- **Action space.** Joint positions or an end-effector pose, and absolute (the LeRobot default), relative to the current state, or a delta from the previous step. [Action representations](../../../docs/source/action_representations.mdx) explains each and how to switch.
- **Stats.** When a policy needs stats the dataset doesn't hold, recompute them with `lerobot-edit-dataset --operation.type recompute_stats`: see [Using relative actions in LeRobot](../../../docs/source/action_representations.mdx#using-relative-actions-in-lerobot) for relative actions, and [Quantile statistics](../../../docs/source/pi05.mdx#quantile-statistics) for quantiles.

**4. Deployment matches training.** The robot or simulation sends the same cameras, under the same names ([`rename_map.mdx`](../../../docs/source/rename_map.mdx)), at the dataset's fps, with the same state and action layout. The processors saved with the checkpoint are the ones to run it with.

**5. Success rate, not loss.** A falling loss shows the policy learns the data, not that it does the task. Judge it by its success rate, measured as agreed. When a simulation is available, it runs many episodes without the user and compares checkpoints before anyone uses the robot.

## Verify

1. **Probe:** a short run on the real hardware completes, and its log shows the time per step and the memory.
2. **Training:** the run reaches its last step, the curves look healthy, and the policy is on the Hub.
3. **Reload:** the uploaded policy loads with `--policy.path=<repo_id>` and predicts actions for a frame of the dataset.
4. **Success rate,** if agreed, in simulation, at least 50 episodes with `lerobot-eval`; Or on the real robot, give the user the ready to use command to paste in a terminal.

When it doesn't work, check the deployment before training again: camera names and order, the control rate against the dataset's fps, the state and action layout, and the checkpoint that is loaded. See [Troubleshooting](../../../docs/source/troubleshooting.mdx).
