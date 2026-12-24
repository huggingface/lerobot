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

"""A policy small enough to assert on, standing in for a VLA.

The reuse layer's job is bookkeeping -- which cameras moved, which prefix is cached, what may be
skipped -- so these tests replace the model with an arithmetic one that runs on CPU in
microseconds. The one property that has to be preserved is the data flow: vision tokens depend on
their camera's image alone, the prefix depends on every camera's tokens plus the state, and the
actions depend on the prefix. Every reuse bug worth catching is a violation of that flow, and a
3-billion-parameter model is not needed to see it.

`FakePolicy.predict_action_chunk` is the reference path and is written out independently of the
adapter, so a reuse path that silently diverges from it cannot pass by construction.
"""

import pytest
import torch

from lerobot.inference.kv_reuse import Observation
from lerobot.inference.kv_reuse.frame_check import UINT8_LEVEL_SCALE
from lerobot.inference.kv_reuse.modeling_kv_reuse import KVReusePolicy

CAMERAS = ("observation.images.top", "observation.images.wrist")
CHUNK = 4
ACTION_DIM = 2
N_ACTION_STEPS = 3
IMAGE_SHAPE = (1, 3, 16, 16)
PATCH = 8


def _tokens(image: torch.Tensor) -> torch.Tensor:
    """Vision tokens for one camera, depending on that camera's image alone."""
    return image.flatten(1).sum(dim=1).reshape(-1, 1, 1)


def _prefix_of(views: dict[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
    """A prefix that every camera and the state contribute to, as a real one does."""
    total = sum(view.flatten(1).sum(dim=1) for view in views.values())
    return total + state.flatten(1).sum(dim=1)


def _actions_from(prefix: torch.Tensor, noise: torch.Tensor | None) -> torch.Tensor:
    """Actions that depend on the prefix, so a stale prefix is visible in the output."""
    actions = prefix.reshape(-1, 1, 1).expand(prefix.shape[0], CHUNK, ACTION_DIM).clone()
    return actions if noise is None else actions + noise


def make_batch(*, shift=0.0, state=0.0, task="pick up the cube", size=IMAGE_SHAPE):
    """Build a batch whose images are uniform, so a patch mean equals the per-pixel difference."""
    batch = {camera: torch.full(size, shift + index) for index, camera in enumerate(CAMERAS)}
    batch["state"] = torch.tensor([[state]])
    batch["task"] = [task]
    return batch


class FakePolicyConfig:
    type = "fake_vla"
    n_action_steps = N_ACTION_STEPS


class FakePolicy:
    def __init__(self, *, draw_noise=False):
        self.config = FakePolicyConfig()
        # A real policy draws fresh noise when the caller passes none. Off by default so the
        # existing tests stay deterministic; on for the tests about sharing that draw.
        self.draw_noise = draw_noise
        self.resets = 0
        self.drops = 0
        self.chunk_calls = 0
        self.greeting = "hello"
        self.moved = []
        self.training = True

    def to(self, *args, **kwargs):
        self.moved.append(args)
        return self

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def reset(self):
        self.resets += 1

    def drop_queued_actions(self):
        self.drops += 1

    def count_queued_actions(self):
        return 0

    def parameters(self, recurse=True):
        return iter([torch.nn.Parameter(torch.zeros(1))])

    def predict_action_chunk(self, batch, *, noise=None):
        self.chunk_calls += 1
        if noise is None and self.draw_noise:
            noise = torch.randn(batch["state"].shape[0], CHUNK, ACTION_DIM)
        views = {camera: _tokens(batch[camera]) for camera in CAMERAS}
        return _actions_from(_prefix_of(views, batch["state"]), noise)


class FakeAdapter:
    """A `KVReuseAdapter` over `FakePolicy`, counting what each level actually ran."""

    state_in_prefix = True
    image_level_scale = UINT8_LEVEL_SCALE

    def __init__(self, policy, *, cameras=CAMERAS, padded=(), state_in_prefix=True):
        self.policy = policy
        self.state_in_prefix = state_in_prefix
        self._cameras = list(cameras)
        self._padded = list(padded)
        self.padded_cameras = set(padded)
        self.embed_views_calls = 0
        self.build_prefix_calls = 0
        self.run_action_calls = 0
        self.full_calls = 0
        self.sample_noise_calls = 0

    def cameras(self):
        return self._cameras + self._padded

    def to_obs(self, batch):
        images = {camera: batch[camera] for camera in self._cameras}
        for camera in self._padded:
            # What a policy does for a configured-but-absent camera: a constant image, which
            # therefore matches forever and must not be counted as a reuse win.
            images[camera] = torch.zeros_like(batch[self._cameras[0]])
        state = batch["state"]
        return Observation(
            images=images,
            # Discretised, as a policy that formats its state into the prompt would deliver it.
            prefix_ids=(state * 100).round().to(torch.int64),
            task_ids=tuple(batch["task"]),
            raw=batch,
            meta={"state": state},
        )

    def embed_views(self, obs):
        self.embed_views_calls += 1
        return {camera: _tokens(obs.images[camera]) for camera in self.cameras()}

    def build_prefix(self, views, obs):
        self.build_prefix_calls += 1
        return _prefix_of(views, obs.meta["state"])

    def sample_noise(self, obs):
        self.sample_noise_calls += 1
        return torch.randn(obs.meta["state"].shape[0], CHUNK, ACTION_DIM)

    def run_action(self, prefix, obs, noise):
        self.run_action_calls += 1
        if noise is None and self.policy.draw_noise:
            noise = torch.randn(obs.meta["state"].shape[0], CHUNK, ACTION_DIM)
        return _actions_from(prefix, noise)

    def full(self, obs, noise):
        self.full_calls += 1
        return self.policy.predict_action_chunk(obs.raw, noise=noise)


@pytest.fixture
def make_wrapped():
    def _make(config=None, *, draw_noise=False, **adapter_kwargs):
        policy = FakePolicy(draw_noise=draw_noise)
        adapter = FakeAdapter(policy, **adapter_kwargs)
        return KVReusePolicy(policy, config, adapter=adapter)

    return _make


@pytest.fixture
def batch_factory():
    return make_batch
