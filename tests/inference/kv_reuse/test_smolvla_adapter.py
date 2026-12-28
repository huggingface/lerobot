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

"""The parts of the SmolVLA adapter that need no model.

The parts that do are in `tests/policies/smolvla/test_smolvla_kv_reuse.py`.
"""

from types import SimpleNamespace

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.inference.kv_reuse import adapter as adapter_module
from lerobot.inference.kv_reuse.adapters.smolvla import SmolVLAKVReuseAdapter
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

TOP = f"{OBS_IMAGES}.top"
WRIST = f"{OBS_IMAGES}.wrist"
EMPTY = f"{OBS_IMAGES}.empty_camera_0"


def _config(**kwargs):
    config = SmolVLAConfig(
        input_features={
            TOP: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
            WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        **kwargs,
    )
    config.validate_features()  # as `SmolVLAPolicy.__init__` does: adds the empty-camera features
    return config


def _stub_policy(**config_kwargs):
    # The guards run before the adapter touches the model, so a config is enough to exercise them.
    return SimpleNamespace(config=_config(**config_kwargs), _rtc_enabled=lambda: False)


def _stub_policy_with_model(parameter: torch.nn.Parameter | None = None, **config_kwargs):
    # Enough of a `SmolVLAPolicy` for the adapter to construct: the model-side facts it reads at
    # `__init__`, and a parameter to resolve a device from.
    policy = _stub_policy(**config_kwargs)
    vlm_config = SimpleNamespace(scale_factor=4, vision_config=SimpleNamespace(patch_size=16))
    policy.model = SimpleNamespace(vlm_with_expert=SimpleNamespace(config=vlm_config))
    parameter = torch.nn.Parameter(torch.zeros(1)) if parameter is None else parameter
    policy.parameters = lambda: iter([parameter])
    return policy


def test_the_registry_resolves_a_smolvla_policy_to_this_adapter(monkeypatch):
    monkeypatch.setattr(adapter_module, "_ADAPTERS", dict(adapter_module._ADAPTERS))

    adapter = adapter_module.make_kv_reuse_adapter(_stub_policy_with_model())

    assert isinstance(adapter, SmolVLAKVReuseAdapter)


def test_the_device_follows_the_policy_rather_than_being_frozen_at_construction():
    # `KVReusePolicy.to()` moves the policy after the adapter exists.
    policy = _stub_policy_with_model()
    adapter = SmolVLAKVReuseAdapter(policy)
    assert adapter.device == torch.device("cpu")

    policy.parameters = lambda: iter([torch.nn.Parameter(torch.zeros(1, device="meta"))])

    assert adapter.device.type == "meta"


def test_the_adapter_draws_noise_in_the_models_own_shape():
    policy = _stub_policy_with_model()
    policy.model.sample_noise = lambda shape, device: torch.zeros(shape, device=device)
    adapter = SmolVLAKVReuseAdapter(policy)
    obs = SimpleNamespace(meta={"tokens": torch.zeros(2, 5, dtype=torch.int64)})

    noise = adapter.sample_noise(obs)

    assert noise.shape == (2, policy.config.chunk_size, policy.config.max_action_dim)


def test_the_prefix_ids_carry_the_prompt_its_mask_and_the_state():
    # SmolVLA projects the state to its own prefix token, so the state belongs to the prefix
    # identity alongside the prompt. It is a float, which is why the ids are not an integer tensor.
    tokens = torch.tensor([[5, 6, 0]])
    mask = torch.tensor([[True, True, False]])
    state = torch.tensor([[0.25, -1.5]])
    img_masks = torch.tensor([[True, False]])

    ids = SmolVLAKVReuseAdapter._prefix_ids(tokens, mask, state, img_masks)  # noqa: SLF001

    assert ids.tolist() == [[5.0, 6.0, 0.0, 1.0, 1.0, 0.0, 0.25, -1.5, 1.0, 0.0]]


def test_a_camera_presence_mask_flip_changes_the_prefix_ids():
    # The pad masks shape the prefix attention and positions, so a camera that drops out while its
    # pixels stay byte-identical has to rebuild the prefix rather than replay it.
    tokens = torch.tensor([[5]])
    mask = torch.tensor([[True]])
    state = torch.tensor([[0.25]])

    present = SmolVLAKVReuseAdapter._prefix_ids(tokens, mask, state, torch.tensor([[True, True]]))  # noqa: SLF001
    dropped = SmolVLAKVReuseAdapter._prefix_ids(tokens, mask, state, torch.tensor([[True, False]]))  # noqa: SLF001

    assert not torch.equal(present, dropped)


def test_the_prefix_ids_tell_apart_states_that_differ_by_one_float32_ulp():
    # The comparison is exact equality, so the ids must not round the state on the way in: a state
    # that moved by less than a rounding step would otherwise reuse a prefix built for another one.
    tokens = torch.tensor([[5]])
    mask = torch.tensor([[True]])
    state = torch.tensor([[1.0]], dtype=torch.float32)
    nudged = torch.nextafter(state, torch.tensor([[2.0]], dtype=torch.float32))

    img_masks = torch.tensor([[True]])

    before = SmolVLAKVReuseAdapter._prefix_ids(tokens, mask, state, img_masks)  # noqa: SLF001
    after = SmolVLAKVReuseAdapter._prefix_ids(tokens, mask, nudged, img_masks)  # noqa: SLF001

    assert not torch.equal(before, after)


@pytest.mark.parametrize("task", [None, "pick up the cube", ["pick up the cube", "open the drawer"]])
def test_the_task_ids_are_one_identity_per_batch_element(task):
    batch = {} if task is None else {"task": task}

    ids = SmolVLAKVReuseAdapter._task_ids(batch, batch_size=2)  # noqa: SLF001

    assert len(ids) == 2
    assert all(isinstance(element, str) for element in ids)


def test_the_camera_order_is_the_present_cameras_then_as_many_absent_ones_as_there_are_slots():
    # Mirrors `prepare_images`: present cameras in config order, then absent ones padded with a
    # constant image, but only `empty_cameras` of them; any further absent camera is dropped.
    adapter = SmolVLAKVReuseAdapter(_stub_policy_with_model(empty_cameras=1))
    assert adapter.cameras() == [TOP, WRIST, EMPTY]  # the static guess before any batch

    order = adapter._resolve_order({TOP: None, WRIST: None})  # noqa: SLF001

    assert order == [TOP, WRIST, EMPTY]
    assert adapter.padded_cameras == {EMPTY}


def test_an_absent_camera_takes_the_padded_slot_and_pushes_the_empty_camera_out():
    adapter = SmolVLAKVReuseAdapter(_stub_policy_with_model(empty_cameras=1))

    order = adapter._resolve_order({TOP: None})  # noqa: SLF001

    assert order == [TOP, WRIST]
    assert adapter.padded_cameras == {WRIST}


def test_a_batch_without_any_camera_is_refused():
    adapter = SmolVLAKVReuseAdapter(_stub_policy_with_model())

    with pytest.raises(ValueError, match="no image features"):
        adapter._resolve_order({OBS_STATE: None})  # noqa: SLF001


@pytest.mark.parametrize(("resize", "expected"), [((512, 512), 64), ((128, 128), 4)])
def test_the_expected_token_count_follows_the_resize_and_the_pixel_shuffle(resize, expected):
    # SmolVLA resizes every camera to `resize_imgs_with_padding`, SigLIP patchifies at 16 and the
    # connector shuffles 4x4 patches into one token: 512 / 16 / 4 = 8 per side.
    adapter = SmolVLAKVReuseAdapter(_stub_policy_with_model(resize_imgs_with_padding=resize))

    assert adapter._expected_tokens == expected  # noqa: SLF001


def test_a_token_count_is_pinned_on_first_use_when_the_config_does_not_fix_the_input_size():
    adapter = SmolVLAKVReuseAdapter(_stub_policy_with_model(resize_imgs_with_padding=None))
    assert adapter._expected_tokens is None  # noqa: SLF001

    adapter._check_token_counts({TOP: torch.zeros(1, 9, 8)})  # noqa: SLF001

    assert adapter._expected_tokens == 9  # noqa: SLF001
    with pytest.raises(ValueError, match="Prefix token positions would be wrong"):
        adapter._check_token_counts({TOP: torch.zeros(1, 7, 8)})  # noqa: SLF001


def test_real_time_chunking_is_rejected():
    policy = _stub_policy()
    policy._rtc_enabled = lambda: True  # noqa: SLF001

    with pytest.raises(NotImplementedError, match="real-time chunking"):
        SmolVLAKVReuseAdapter(policy)


def test_a_compiled_model_is_rejected():
    # compile_model fuses away the per-stage entry points reuse needs.
    with pytest.raises(ValueError, match="compile_model"):
        SmolVLAKVReuseAdapter(_stub_policy(compile_model=True))


def test_a_policy_that_runs_without_a_kv_cache_is_rejected():
    # With `use_cache=False` the prefix is never materialised as K/V, so there is nothing to keep.
    with pytest.raises(ValueError, match="use_cache"):
        SmolVLAKVReuseAdapter(_stub_policy(use_cache=False))


def test_the_aloha_joint_remapping_is_rejected():
    # `adapt_to_pi_aloha` rewrites the state in place before the model sees it and the actions
    # after, in the policy's own call; the staged path does not replicate that.
    with pytest.raises(NotImplementedError, match="adapt_to_pi_aloha"):
        SmolVLAKVReuseAdapter(_stub_policy(adapt_to_pi_aloha=True))


def test_image_special_tokens_are_rejected():
    # The released checkpoints do not wrap each camera in <fake_token><global-img> ... <fake_token>,
    # so the adapter does not replicate that branch of `embed_prefix`; refusing beats a path no
    # bit-identity test covers.
    with pytest.raises(NotImplementedError, match="add_image_special_tokens"):
        SmolVLAKVReuseAdapter(_stub_policy(add_image_special_tokens=True))
