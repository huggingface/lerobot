---
name: simulation-integration
description: >
  Use when adding a simulation environment or a benchmark to LeRobot, wrapping a simulator (MuJoCo, Isaac,
  ManiSkill, ...) so LeRobot can evaluate policies in it or drive it as a robot, or publishing an environment on the
  Hub with EnvHub.
---

## Goal

A simulation that `lerobot-eval` evaluates policies in and that `lerobot-teleoperate`, `lerobot-record` and `lerobot-rollout` drive as a robot (`--robot.type=sim`), in the user's process or served from its own Docker image.

When the simulation is a twin of the user's real robot setup, the [`real2sim`](../real2sim/SKILL.md) skill covers making it match reality; this one covers building it.

## Choose where it lives

Ask the user, then follow that guide: it is the contract, and this skill doesn't repeat it.

- **EnvHub (default):** a Hugging Face Space holding an `env.py`. No pull request to LeRobot. Guide: [`docs/source/envhub.mdx`](../../../docs/source/envhub.mdx), whose complete example is the starting point to copy.
- **In-tree benchmark:** for a standard benchmark that LeRobot maintains and tests in its CI, like LIBERO or Meta-World. Guide: [`docs/source/adding_benchmarks.mdx`](../../../docs/source/adding_benchmarks.mdx).

## Key principles

**1. One environment, every command.** The `gym.Env` is the only integration. Every command builds it the same way, so no command gets a wrapper of its own, and the observations and actions are identical in evaluation, recording and rollout.

**2. Respect LeRobot's environment conventions.** They are defined in [The environment](../../../docs/source/envhub.mdx#the-environment), and in-tree benchmarks follow the same ones. Convert the simulator's outputs to them inside the environment, so a policy trained on real-robot data runs in it without code changes.

**3. Reproducible.** `reset(seed=...)` fully determines an episode, and an episode ends the same way on every run. Pin the simulator's version: success rates change with it.

**4. Runs in any process.** The environment imports only what its requirements list: the server image holds neither torch nor the rest of LeRobot. Building it allocates nothing; it acquires its resources (simulator, GPU, files) on first use, so it can be built in one process and stepped in another. A simulator that steps the whole batch itself follows [Batches](../../../docs/source/envhub.mdx#batches).

**5. Dependencies stay with the simulator.** They go in the Space's `requirements.txt` and `packages.txt`, or a benchmark's extra and Docker stage, never in LeRobot's core dependencies. Check that the licences of the scenes and robot models allow the intended use: a public EnvHub Space redistributes them, and an in-tree benchmark ships them with LeRobot.

**6. As fast as its use needs.** Teleoperation only needs one environment in real time, while reinforcement learning, automatic data generation and large evaluations gain from many fast ones. Ask the user what the simulation is for before optimizing. When speed matters, measure it first, then look at:

- **Batching:** with a CPU simulator such as MuJoCo, LeRobot runs one environment per worker process. To run many environments on one GPU, use a simulator that steps them all in one world, such as [MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html), Isaac Lab or ManiSkill, and follow [Batches](../../../docs/source/envhub.mdx#batches): the batched version comes in addition to `make_env`, which sim robots still use, and both return the same observations. [`lerobot/so101-tabletop-mjwarp`](https://huggingface.co/spaces/lerobot/so101-tabletop-mjwarp) is an example.
- **Rendering** is usually the slowest part: render only the cameras the policy uses, at the resolution it expects, once per control step rather than every physics step.

**7. A clear landing page.** Visitors of an EnvHub Space see its `index.html`, not its README. The guide's example page is a minimum: add images or a short video from the environment's cameras, the task, the command to run it, the reference result if there is one, and links to the README and the dataset. Add a one-line `short_description` to the README's metadata: it appears on the Space's card.

## Verify

Follow the guide's test section, in order:

1. Build it in-process and check the observation keys, shapes, task and `is_success` after a step.
2. Drive it as a sim robot (`--robot.type=sim`), and look at the cameras with `--display_data=true`.
3. Serve it with `lerobot-env-server --docker=true` and run the same checks against the endpoint.
4. If there is a policy to evaluate, run it with `lerobot-eval` (at least 50 episodes), and report the command and the success rate.
