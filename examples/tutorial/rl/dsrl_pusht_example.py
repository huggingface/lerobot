#!/usr/bin/env python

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
"""Minimal DSRL demo on PushT (single process, CPU-friendly).

DSRL (Diffusion Steering via Reinforcement Learning, https://arxiv.org/abs/2506.15799) keeps a
pretrained diffusion policy *frozen* and learns a small SAC agent in the policy's initial-noise
space. With deterministic DDIM denoising the frozen policy is a map ``a = f_theta(s, w)`` from an
initial noise vector ``w`` (shape ``horizon * action_dim``) to an action chunk. DSRL learns:

* a noise actor ``pi_w(w | s)`` that picks the initial noise, and
* critics ``Q(s, w)`` plus a temperature, trained with SAC on the noise-space MDP ``(s, w, r, s')``.

The environment action is obtained by decoding the chosen noise through the frozen policy. Crucially,
the *learner* never runs diffusion decoding: the replay buffer stores the noise ``w`` as the transition
action, so critic/actor updates operate purely in noise space. Decoding happens only when the actor
selects an action to execute.

This script is a short smoke/demo of that loop (a handful of rollout steps and learner updates), not a
full training run. For real distributed training, run the learner and actor servers with a DSRL
algorithm config (``algorithm.type=dsrl``) and a frozen diffusion policy checkpoint
(``policy.pretrained_path``), starting the learner first:

    python -m lerobot.rl.learner --config_path path/to/train_dsrl.json
    python -m lerobot.rl.actor --config_path path/to/train_dsrl.json

Run:
    uv run python examples/tutorial/rl/dsrl_pusht_example.py
"""

import torch

from lerobot.envs import make_env, make_env_pre_post_processors, prepare_canonical_observation
from lerobot.envs.configs import PushtEnvConfig
from lerobot.policies import DiffusionConfig, make_policy, make_pre_post_processors
from lerobot.processor import policy_output_to_transition, transition_to_policy_action
from lerobot.rl.algorithms.dsrl import DSRLAlgorithm, DSRLAlgorithmConfig
from lerobot.rl.buffer import ReplayBuffer
from lerobot.utils.constants import ACTION
from lerobot.utils.random_utils import set_seed

PRETRAINED = "lerobot/diffusion_pusht"
NUM_ROLLOUT_STEPS = 32
NUM_UPDATES = 5
BATCH_SIZE = 32
DEVICE = "cpu"  # use "cuda" to accelerate the (frozen) diffusion decode and the SAC updates


def main():
    set_seed(0)

    # 1. Environment + the standard observation/action processor pipeline.
    env_cfg = PushtEnvConfig()
    envs = make_env(env_cfg, n_envs=1)
    env = next(iter(next(iter(envs.values())).values()))

    # 2. Load the pretrained diffusion policy. DSRL freezes it; only the noise actor/critics train.
    policy_cfg = DiffusionConfig(pretrained_path=PRETRAINED, device=DEVICE)
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
    policy.eval()

    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=PRETRAINED,
        preprocessor_overrides={"device_processor": {"device": DEVICE}},
    )

    # 3. Wrap the frozen policy in DSRL. This swaps the scheduler to deterministic DDIM, sets
    #    n_action_steps=1 (re-plan every step) and builds the noise actor + critics + temperature.
    algo_cfg = DSRLAlgorithmConfig.from_policy_config(policy.config)
    algo_cfg.num_inference_steps = 10
    algorithm = DSRLAlgorithm(policy=policy, config=algo_cfg)
    algorithm.make_optimizers_and_scheduler()
    print(f"noise_dim={algorithm.noise_dim} scheduler={type(policy.diffusion.noise_scheduler).__name__}")

    state_keys = [k for k in policy.config.input_features if k.startswith("observation.")]
    buffer = ReplayBuffer(capacity=10_000, device=DEVICE, state_keys=state_keys, use_drq=False)

    def normalize(obs):
        return pre(env_pre(prepare_canonical_observation(obs)))

    # 4. Rollout: pick noise with the noise actor, decode it through the frozen policy, step the env,
    #    and store the *noise* (not the decoded action) as the transition action.
    obs, _ = env.reset(seed=0)
    policy.reset()
    pre.reset()
    post.reset()
    total_reward = 0.0
    for step in range(NUM_ROLLOUT_STEPS):
        observation = normalize(obs)
        state = {k: v for k, v in observation.items() if k in policy.config.input_features}
        with torch.no_grad():
            action = transition_to_policy_action(
                policy_output_to_transition(algorithm.select_action(observation))
            )
        action = env_post({ACTION: post(action)})[ACTION]
        action_np = action.to("cpu").numpy()

        next_obs, reward, terminated, truncated, _ = env.step(action_np)
        next_observation = normalize(next_obs)
        next_state = {k: v for k, v in next_observation.items() if k in policy.config.input_features}
        buffer.add(
            state=state,
            action=algorithm.get_transition_action(action),  # the initial noise w
            reward=float(reward[0]),
            next_state=next_state,
            done=bool(terminated[0]),
            truncated=bool(truncated[0]),
        )
        total_reward += float(reward[0])
        obs = next_obs
        if terminated[0] or truncated[0]:
            obs, _ = env.reset()
            policy.reset()
        if step % 8 == 0:
            print(f"step {step:3d} reward={float(reward[0]):.4f} cumulative={total_reward:.4f}")

    # 5. Learner updates: SAC purely in noise space (no diffusion decode here).
    iterator = buffer.get_iterator(batch_size=BATCH_SIZE, async_prefetch=False)
    for _ in range(NUM_UPDATES):
        stats = algorithm.update(iterator)
    print("update stats:", {k: round(v, 4) for k, v in stats.to_log_dict().items()})
    print(f"buffer size={len(buffer)}; DSRL demo finished.")


if __name__ == "__main__":
    main()
