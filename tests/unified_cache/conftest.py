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

What this wrapper does is scheduling and bookkeeping — who built the prefix, who may read it, who
runs next — so these tests replace the model with an arithmetic one that runs on CPU in
microseconds. Two properties of a real model have to survive, because every bug worth catching
here is a violation of one of them:

- A prefix depends on this frame's images and state, and the actions depend on the prefix. So a
  stale or wrongly shared prefix shows up in the output.
- A decoded token depends on the prefix *and* on the tokens emitted so far. So a request reading
  the wrong frame's prefix, or losing its own KV block, decodes differently — which is the failure
  that would otherwise be a plausible wrong answer rather than an error.

``FakeAdapter.text_step`` also records the ids it was fed and asserts nothing modified the prefix,
so the read-only contract is checked on every single decode rather than in one test.
"""

import pytest
import torch

from lerobot.policies.kv_reuse import Observation
from lerobot.policies.kv_reuse.frame_check import UINT8_LEVEL_SCALE

CAMERAS = ("observation.images.top", "observation.images.wrist")
CHUNK = 4
ACTION_DIM = 2
N_ACTION_STEPS = 3
IMAGE_SHAPE = (1, 3, 16, 16)
VOCAB = 16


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
    """Build a batch whose images are uniform, so one frame is one number."""
    batch = {camera: torch.full(size, shift + index) for index, camera in enumerate(CAMERAS)}
    batch["state"] = torch.tensor([[state]])
    batch["task"] = [task]
    return batch


def prompt(*ids):
    """Build prompt ids, as a tokeniser would hand them over."""
    return torch.tensor([list(ids)], dtype=torch.int64)


class FakePolicyConfig:
    type = "fake_vla"
    n_action_steps = N_ACTION_STEPS


class FakePolicy:
    def __init__(self):
        self.config = FakePolicyConfig()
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
        views = {camera: _tokens(batch[camera]) for camera in CAMERAS}
        return _actions_from(_prefix_of(views, batch["state"]), noise)


class FakeAdapter:
    """A `UnifiedCacheAdapter` over `FakePolicy`, recording what each stage actually ran."""

    state_in_prefix = True
    image_level_scale = UINT8_LEVEL_SCALE
    padded_cameras: set[str] = set()

    def __init__(self, policy, *, on_text_step=None):
        self.policy = policy
        self.embed_views_calls = 0
        self.build_prefix_calls = 0
        self.run_action_calls = 0
        self.full_calls = 0
        self.text_steps = 0
        self.fed: list[list[int]] = []
        self._on_text_step = on_text_step

    def cameras(self):
        return list(CAMERAS)

    def to_obs(self, batch):
        state = batch["state"]
        return Observation(
            images={camera: batch[camera] for camera in CAMERAS},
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

    def run_action(self, prefix, obs, noise):
        self.run_action_calls += 1
        return _actions_from(prefix, noise)

    def full(self, obs, noise):
        self.full_calls += 1
        return self.policy.predict_action_chunk(obs.raw, noise=noise)

    def text_step(self, prefix, text_kv, token_ids):
        """One decode step whose output depends on the prefix and on the history, not on time."""
        before = prefix.clone()
        self.text_steps += 1

        fed = [int(value) for value in token_ids.reshape(-1)]
        self.fed.append(fed)
        history = [*(text_kv or []), *fed]

        # A real `text_step` leaves the prefix alone because it never hands it to a layer that
        # appends; this asserts the same contract on the fake, on every call.
        assert torch.equal(prefix, before), "text_step modified the shared prefix"

        token = (int(prefix.sum()) + sum(history) + len(history)) % VOCAB
        logits = torch.zeros(1, VOCAB)
        logits[0, token] = 1.0

        if self._on_text_step is not None:
            self._on_text_step(self.text_steps)
        return logits, history


@pytest.fixture
def make_wrapped():
    """Build a `UnifiedCachePolicy` over the fake policy, returning the wrapper."""
    from lerobot.policies.unified_cache import UnifiedCachePolicy

    def _make(**kwargs):
        adapter_kwargs = {"on_text_step": kwargs.pop("on_text_step", None)}
        policy = FakePolicy()
        adapter = FakeAdapter(policy, **adapter_kwargs)
        return UnifiedCachePolicy(policy, adapter=adapter, **kwargs)

    return _make


@pytest.fixture
def make_worker():
    """Build a worker over the fake adapter plus an empty store, returning both."""
    from lerobot.policies.unified_cache.prefix_store import PrefixStore
    from lerobot.policies.unified_cache.worker import UnifiedCacheWorker

    def _make(**kwargs):
        adapter = FakeAdapter(FakePolicy(), on_text_step=kwargs.pop("on_text_step", None))
        store = PrefixStore()
        return UnifiedCacheWorker(adapter, store, **kwargs), store, adapter

    return _make


@pytest.fixture
def batch_factory():
    return make_batch
