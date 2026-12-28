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

"""The parts of the pi0.5 adapter that need no weights.

The parts that do are in `tests/policies/pi0_pi05/test_pi05_kv_reuse.py`.
"""

from types import SimpleNamespace

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.inference.kv_reuse.adapters.pi05 import PI05KVReuseAdapter, _task_identity
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.utils.constants import ACTION


def _stub_policy(**config_kwargs):
    # The guards run before the adapter touches the model, so a config is enough to exercise them.
    return SimpleNamespace(config=PI05Config(**config_kwargs), _rtc_enabled=lambda: False)


def _stub_policy_with_model(parameter: torch.nn.Parameter):
    # Enough of a `PI05Policy` for the adapter to construct: the model-side facts it reads at
    # `__init__`, and a parameter to resolve a device from.
    vision_config = SimpleNamespace(image_size=224, patch_size=14)
    paligemma = SimpleNamespace(config=SimpleNamespace(vision_config=vision_config))
    policy = _stub_policy(output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))})
    policy.model = SimpleNamespace(paligemma_with_expert=SimpleNamespace(paligemma=paligemma))
    policy.parameters = lambda: iter([parameter])
    return policy


def test_the_device_follows_the_policy_rather_than_being_frozen_at_construction():
    # `KVReusePolicy.to()` moves the policy after the adapter exists. Noise drawn on the device
    # seen at construction would then be on the wrong device from the first call.
    policy = _stub_policy_with_model(torch.nn.Parameter(torch.zeros(1)))
    adapter = PI05KVReuseAdapter(policy)
    assert adapter.device == torch.device("cpu")

    policy.parameters = lambda: iter([torch.nn.Parameter(torch.zeros(1, device="meta"))])

    assert adapter.device.type == "meta"


def test_the_adapter_draws_noise_in_the_models_own_shape():
    policy = _stub_policy_with_model(torch.nn.Parameter(torch.zeros(1)))
    policy.model.sample_noise = lambda shape, device: torch.zeros(shape, device=device)
    adapter = PI05KVReuseAdapter(policy)
    obs = SimpleNamespace(meta={"tokens": torch.zeros(2, 5, dtype=torch.int64)})

    noise = adapter.sample_noise(obs)

    assert noise.shape == (2, policy.config.chunk_size, policy.config.max_action_dim)


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Task: pick up the cube, State: 12 44 7;\nAction: ", "Task: pick up the cube"),
        # np.digitize(...) - 1 emits -1 for a value below the first bin.
        ("Task: pick up the cube, State: -1 0 255;\nAction: ", "Task: pick up the cube"),
        ("Task: pick up the cube;\nAction: ", "Task: pick up the cube;\nAction: "),
        ("pick up the cube", "pick up the cube"),
    ],
)
def test_the_task_identity_drops_the_state_block(prompt, expected):
    # The processor overwrites batch["task"] with the prompt it built, state included, so on a
    # moving robot the task looks different on every call. Comparing it whole would make every
    # call an episode change: correct actions, no reuse, and a policy slower than the one wrapped.
    assert _task_identity(prompt) == expected


def test_the_task_identity_does_not_truncate_a_task_that_says_state():
    # Anchored at the end and restricted to digits, so two different tasks cannot collapse to one
    # identity -- which would let a task switch reuse the previous task's prefix.
    prompt = "Task: report the State: of the valve, State: 3 4;\nAction: "

    assert _task_identity(prompt) == "Task: report the State: of the valve"


def test_the_prefix_ids_carry_the_prompt_and_its_mask():
    # A superset signal: a task change lands here too, so whole-prefix reuse under a stale task is
    # not reachable even if the prompt format drifts and the identity parse stops matching.
    tokens = torch.tensor([[5, 6, 0]])
    mask = torch.tensor([[True, True, False]])
    img_masks = torch.tensor([[True, False]])

    ids = PI05KVReuseAdapter._prefix_ids(tokens, mask, img_masks)  # noqa: SLF001

    assert ids.dtype == torch.int64
    assert ids.tolist() == [[5, 6, 0, 1, 1, 0, 1, 0]]


def test_a_camera_presence_mask_flip_changes_the_prefix_ids():
    # The pad masks shape the prefix attention and positions. A camera that drops out while its
    # pixels happen to stay byte-identical (an all-black frame replaced by the all-black padding)
    # must therefore rebuild the prefix rather than replay it.
    tokens = torch.tensor([[5, 6, 0]])
    mask = torch.tensor([[True, True, False]])

    present = PI05KVReuseAdapter._prefix_ids(tokens, mask, torch.tensor([[True, True]]))  # noqa: SLF001
    dropped = PI05KVReuseAdapter._prefix_ids(tokens, mask, torch.tensor([[True, False]]))  # noqa: SLF001

    assert not torch.equal(present, dropped)


@pytest.mark.parametrize("task", [None, "pick up the cube", ["pick up the cube", "open the drawer"]])
def test_the_task_ids_are_one_identity_per_batch_element(task):
    batch = {} if task is None else {"task": task}

    ids = PI05KVReuseAdapter._task_ids(batch, batch_size=2)  # noqa: SLF001

    assert len(ids) == 2


def test_a_memory_checkpoint_is_rejected():
    # An observation history means a frame is no longer the unit of inference, so a per-frame
    # cache does not describe the computation.
    policy = _stub_policy(use_visual_memory=True, use_proprioceptive_memory=True)

    with pytest.raises(NotImplementedError, match="observation history"):
        PI05KVReuseAdapter(policy)


def test_real_time_chunking_is_rejected():
    policy = _stub_policy()
    policy._rtc_enabled = lambda: True  # noqa: SLF001

    with pytest.raises(NotImplementedError, match="real-time chunking"):
        PI05KVReuseAdapter(policy)


def test_a_compiled_model_is_rejected():
    # compile_model fuses away the per-stage entry points reuse needs.
    policy = _stub_policy(compile_model=True)

    with pytest.raises(ValueError, match="compile_model"):
        PI05KVReuseAdapter(policy)
