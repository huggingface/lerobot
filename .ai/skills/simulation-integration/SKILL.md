---
name: simulation-integration
description: >
  Use when adding a simulation environment or a benchmark to LeRobot, wrapping a simulator (MuJoCo, Isaac,
  ManiSkill, ...) so LeRobot can evaluate policies in it or drive it as a robot, or publishing an environment on the
  Hub with EnvHub.
---

## Goal

A simulation that `lerobot-eval` evaluates policies in and that `lerobot-teleoperate`, `lerobot-record` and
`lerobot-rollout` drive as a robot (`--robot.type=sim`), in the user's process or served from its own Docker image.

## Choose where it lives

Ask the user, then follow that guide: it is the contract, and this skill doesn't repeat it.

- **EnvHub (default):** a Hugging Face Space holding an `env.py`. No pull request to LeRobot. Guide:
  [`docs/source/envhub.mdx`](../../../docs/source/envhub.mdx), whose complete example is the starting point to copy.
- **In-tree benchmark:** for a standard benchmark that LeRobot maintains and tests in its CI, like LIBERO or
  Meta-World. Guide: [`docs/source/adding_benchmarks.mdx`](../../../docs/source/adding_benchmarks.mdx).

## Key principles

**1. One environment, every command.** The `gym.Env` is the only integration. Every command builds it the same way,
so no command gets a wrapper of its own, and the observations and actions are identical in evaluation, recording and
rollout.

**2. LeRobot's conventions, inside the environment.** Observations are a dict of NumPy arrays (`pixels` with upright
`uint8` RGB images, one per camera, and `agent_pos` for the state), the action is a continuous `Box`, the task text is
`task_description`, and `info["is_success"]` is set on every step. Convert the simulator's outputs inside the
environment, so a policy trained on real-robot data runs in it without code changes.

**3. Reproducible.** `reset(seed=...)` fully determines an episode, and an episode ends the same way on every run.
Pin the simulator's version: success rates change with it.

**4. Runs in any process.** The server image holds neither torch nor the rest of LeRobot: the environment imports
only what its requirements list, and an in-tree integration never imports torch. Create GPU or EGL contexts on the first `reset()`, not in `__init__`, so an environment built in a worker process doesn't inherit
stale handles. A batched environment steps all its copies and never resets them automatically.

**5. Dependencies stay with the simulator.** They go in the Space's `requirements.txt` and `packages.txt`, or a
benchmark's extra and Docker stage, never in LeRobot's core dependencies. Check the licences of the scenes and robot
models you ship.

## Verify

Follow the guide's test section, in order:

1. Build it in-process and check the observation keys, shapes, task and `is_success` after a step.
2. Drive it as a robot (`SimRobot`), and look at the cameras with `--display_data=true`.
3. Serve it with `lerobot-env-server --docker=true` and run the same checks against the endpoint.
4. Evaluate a policy on it with `lerobot-eval`, and report the command and the success rate.

Hand the result to the user. Publish the Space, push or open a PR only when the user asks.
