---
name: policy-training
description: >
  Use when training or fine-tuning a policy on a LeRobot dataset, choosing a GPU or running the training on
  Hugging Face Jobs, resuming a run, or finding out why a trained policy doesn't work on the robot or in simulation.
---

## Goal

A policy trained on the user's dataset that succeeds at the task, measured on the robot or in simulation.

[`docs/source/train_policy.mdx`](../../../docs/source/train_policy.mdx) is the reference for the command and its options, [`docs/source/policies.mdx`](../../../docs/source/policies.mdx) for choosing a policy, and the policy's own page for its recommended settings. Read them first. This skill is the workflow around them.

## Setup: gather before starting

1. **The dataset.** Its Hub id, and whether it was checked ([`check_dataset.mdx`](../../../docs/source/check_dataset.mdx)): number of episodes, fps, cameras.
2. **The policy.** From scratch (`--policy.type`) or fine-tuned from a pretrained checkpoint (`--policy.path`). Small datasets of one task suit a small policy from scratch; a VLA starts from its released checkpoint.
3. **Where to train.** The user's own GPU, Hugging Face Jobs, or several GPUs. Check that the policy fits the memory with [Which GPU do I need?](../../../docs/source/hardware_guide.mdx).
4. **How success is measured.** On the robot ([`run_policy.mdx`](../../../docs/source/run_policy.mdx)) or with `lerobot-eval` in a simulation.

## Training on Hugging Face Jobs

When the user has no suitable GPU, or the policy needs more memory than they have, train on [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs): add `--job.target=<flavor>` to the same `lerobot-train` command. The job runs in the cloud, billed per second, and uploads the policy to `--policy.repo_id` when it ends. `hf jobs hardware` lists the flavors and their prices. The details (timeouts, private dataset upload, following and cancelling a job) are in the "Go further" section of [`train_policy.mdx`](../../../docs/source/train_policy.mdx).

- Log in with a token that has write access (`hf auth login`).
- Log curves with `--trackio.enable=true --trackio.space_id=<user>/<space>`: a job's local Trackio database is lost when it ends.
- Add `--save_checkpoint_to_hub=true` for a long run, so that checkpoints survive a failure and the run can be resumed from the Hub.
- Tell the user the flavor and the estimated cost before starting a long job.

## Key principles

**1. Measure before the long run.** Run a few dozen steps first, on the hardware of the real run, and read the time per step and the peak memory from the log. Then choose the number of steps from the dataset size ([Training time](../../../docs/source/hardware_guide.mdx#training-time)) and give the user the duration and the cost.

**2. Keep the policy's own settings.** When fine-tuning, `--policy.path` loads the checkpoint's configuration, and the policy's page lists the settings it was trained with. Change only what the dataset requires, and say why.

**3. The dataset defines what the policy sees.** Its fps, cameras, state and actions become the policy's inputs and outputs, and its stats normalize them. Fix the dataset rather than working around it in the training command. When a policy needs stats the dataset doesn't hold (relative actions, exact quantiles), its page says how to compute them.

**4. Deployment matches training.** The robot or simulation sends the same cameras, under the same names ([`rename_map.mdx`](../../../docs/source/rename_map.mdx)), at the dataset's fps, with the same state and action layout. The processors saved with the checkpoint are the ones to run it with.

**5. Success rate, not loss.** A falling loss shows the policy learns the data, not that it does the task. Compare checkpoints by their success rate over several episodes, and report the episodes run with the number.

## Verify

1. **Probe:** a short run on the real hardware completes, and its log shows the time per step and the memory.
2. **Training:** the run reaches its last step, the curves look healthy, and the policy is on the Hub.
3. **Reload:** the uploaded policy loads with `--policy.path=<repo_id>` and predicts actions for a frame of the dataset.
4. **Success rate:** run it on the robot or in simulation, over at least 10 episodes, and report the command, the checkpoint and the result.

When it doesn't work, check the deployment before training again: camera names and order, the control rate against the dataset's fps, the state and action layout, and the checkpoint that is loaded. See [Troubleshooting](../../../docs/source/troubleshooting.mdx).
