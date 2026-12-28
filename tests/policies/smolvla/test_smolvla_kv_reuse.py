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

"""Inter-frame KV reuse against a real SmolVLA forward pass.

The reuse layer's own bookkeeping is covered on CPU in `tests/inference/kv_reuse/`. What needs a
model is the claim the adapter makes: that its per-stage path *is* `sample_actions`, decomposed.
So the assertion that matters here is bit-identity against the unmodified policy -- not closeness,
which would hide exactly the kind of transcription error this file exists to catch.

Random weights, two VLM layers and a 128-pixel image, because the property is structural: whether
a cached prefix reproduces a freshly built one depends on the wiring, not on the weights being
trained or on there being 64 image tokens per camera rather than four. Unlike its pi0.5 sibling
this fits on a CPU runner, so it runs in every tier that has `transformers`; `tests/conftest.py`
also puts it in the `gpu` job by virtue of living under `tests/policies/`.

SmolVLA differs from pi0.5 in one way the reuse layer has to get right: the proprioceptive state
is not formatted into the prompt but projected to its own prefix token, so a state change rebuilds
the prefix KV (`L1`) while the vision tokens stay cached.
"""

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.inference.kv_reuse import KVReuseConfig, KVReusePolicy, ReuseLevel  # noqa: E402
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_IMAGES,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from lerobot.utils.random_utils import set_seed  # noqa: E402
from tests.utils import DEVICE  # noqa: E402

TOP = f"{OBS_IMAGES}.top"
WRIST = f"{OBS_IMAGES}.wrist"
EMPTY = f"{OBS_IMAGES}.empty_camera_0"  # what `empty_cameras=1` adds to the config's image features
RESOLUTION = (128, 128)  # SigLIP's patch is 16 and the connector shuffles 4x4, so 2 x 2 = 4 tokens
CHUNK_SIZE = 4
ACTION_DIM = 7
STATE_DIM = 14
PROMPT_LENGTH = 5

# 0.002 in [0, 1] input space is 0.51 uint8 levels once SmolVLA has normalised to [-1, 1], so this
# threshold admits that step and nothing larger. A real deployment calibrates it per camera.
TAU = 0.6


@pytest.fixture(scope="module", autouse=True)
def deterministic_kernels():
    """Hold each op to one kernel choice for the length of this module.

    ``exact`` reproduces the policy's *computation*, not the backend's kernel selection, and an
    accelerator left to itself may pick a different reduction order between two identical calls.
    ``warn_only`` because a backend with no deterministic kernel for some op should degrade to a
    warning here, not fail a test about reuse.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture(scope="module")
def policy():
    set_seed(42)
    config = SmolVLAConfig(
        load_vlm_weights=False,
        num_vlm_layers=2,
        chunk_size=CHUNK_SIZE,
        n_action_steps=2,
        num_steps=2,
        max_action_dim=ACTION_DIM,
        max_state_dim=STATE_DIM,
        resize_imgs_with_padding=RESOLUTION,
        tokenizer_max_length=PROMPT_LENGTH,
        empty_cameras=1,  # one declared-but-never-supplied camera, as a padded slot on every call
        input_features={
            TOP: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *RESOLUTION)),
            WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *RESOLUTION)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    )
    with torch.device(DEVICE):
        return SmolVLAPolicy(config).eval()


def _image(camera_seed: int, shift: float) -> torch.Tensor:
    """A deterministic image, so two calls can be byte-identical by construction."""
    pixels = torch.linspace(0, 1, 3 * RESOLUTION[0] * RESOLUTION[1])
    image = (pixels + 0.37 * camera_seed).remainder(1.0).reshape(1, 3, *RESOLUTION)
    return (image + shift).clamp(0.0, 1.0).to(DEVICE)


def _batch(*, top_shift=0.0, wrist_shift=0.0, state=0.0, prompt_token=11, task="lift the block"):
    return {
        TOP: _image(0, top_shift),
        WRIST: _image(1, wrist_shift),
        OBS_STATE: torch.full((1, STATE_DIM), state, device=DEVICE),
        OBS_LANGUAGE_TOKENS: torch.tensor([[2, prompt_token, 12, 13, 1]], device=DEVICE),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, PROMPT_LENGTH, dtype=torch.bool, device=DEVICE),
        "task": [task],
    }


def _noise() -> torch.Tensor:
    # Fixed, because reuse has to be compared against the reference path on the same sample --
    # otherwise the comparison measures the sampler.
    return torch.linspace(-1, 1, CHUNK_SIZE * ACTION_DIM).reshape(1, CHUNK_SIZE, ACTION_DIM).to(DEVICE)


def test_exact_reuse_is_bit_identical_to_the_unwrapped_policy(policy):
    noise = _noise()
    sequence = [
        _batch(),  # cold cache
        _batch(),  # byte-identical observation
        _batch(state=0.5),  # the robot moved: the state is its own prefix token
        _batch(state=0.5, wrist_shift=0.25),  # one camera moved
        _batch(state=0.5, wrist_shift=0.25),  # byte-identical again
        # a new task, then the same task tokenised differently
        _batch(state=0.5, wrist_shift=0.25, prompt_token=21, task="stack the cups"),
        _batch(state=0.5, wrist_shift=0.25, prompt_token=22, task="stack the cups"),
    ]
    expected = [policy.predict_action_chunk(batch, noise=noise) for batch in sequence]

    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    levels = []
    actual = []
    for batch in sequence:
        actual.append(wrapped.predict_action_chunk(batch, noise=noise))
        levels.append(wrapped.last_level)

    assert levels == [
        ReuseLevel.FULL,
        ReuseLevel.L0,  # nothing moved: replay the prefix KV, run only the action head
        ReuseLevel.L1,  # the state token moved: keep the vision features, rebuild the prefix
        ReuseLevel.FULL,  # `exact` will not re-encode a subset of the cameras
        ReuseLevel.L0,
        ReuseLevel.FULL,  # a task change is an episode-level event
        ReuseLevel.L1,  # only the prompt tokens changed
    ]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_a_camera_that_drops_out_with_identical_pixels_rebuilds_the_prefix(policy):
    # `prepare_images` reads an optional `<camera>_padding_mask`, so a camera can be marked absent
    # while its tensor is byte-identical to the last frame. The pad mask shapes the prefix attention
    # and positions, so replaying the prefix would serve the wrong actions.
    noise = _noise()
    present = _batch()
    dropped = _batch()
    dropped[f"{WRIST}_padding_mask"] = torch.tensor([False], device=DEVICE)
    expected = policy.predict_action_chunk(dropped, noise=noise)

    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    wrapped.predict_action_chunk(present, noise=noise)
    actual = wrapped.predict_action_chunk(dropped, noise=noise)

    assert wrapped.last_level is ReuseLevel.L1  # the pixels are reusable, the prefix is not
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_the_staged_path_runs_in_eval_mode_even_when_handed_a_training_mode_policy(policy):
    # `SmolVLAPolicy.predict_action_chunk` starts with `self.eval()`; the staged path has to match.
    noise = _noise()
    expected = policy.predict_action_chunk(_batch(), noise=noise)
    policy.train()
    try:
        wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
        actual = wrapped.predict_action_chunk(_batch(), noise=noise)
        assert policy.training is False
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        policy.eval()


def test_verification_confirms_exactness_against_the_policy_itself(policy):
    # The same claim, measured the way a user would measure it on their own camera.
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0, verify_every=1))
    batch = _batch()

    wrapped.predict_action_chunk(batch, noise=_noise())
    wrapped.predict_action_chunk(batch, noise=_noise())

    assert wrapped.last_level is ReuseLevel.L0
    assert wrapped.stats.rel_rms == [0.0, 0.0]
    assert wrapped.stats.max_abs == [0.0, 0.0]


def test_run_action_does_not_consume_the_prefix(policy):
    # SmolVLA's self-attention layers append the suffix K/V to the cache in place and `denoise_step`
    # crops it back after every step. `L0` replays one cached prefix on every later call, so if
    # that crop ever stopped restoring the prefix exactly, the second replay would attend over the
    # first replay's own output.
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    batch = _batch()
    noise = _noise()

    first = wrapped.predict_action_chunk(batch, noise=noise)
    second = wrapped.predict_action_chunk(batch, noise=noise)
    third = wrapped.predict_action_chunk(batch, noise=noise)

    assert wrapped.stats.levels[ReuseLevel.L0.value] == 2
    torch.testing.assert_close(second, first, rtol=0, atol=0)
    torch.testing.assert_close(third, first, rtol=0, atol=0)


def test_strict_mode_reuses_a_frame_that_moved_within_tau(policy):
    # The only mode that approximates, and the only one whose output may differ from the
    # reference. That it differs at all is the point: it is reusing features computed from a
    # slightly different image, which `verify_every` is there to quantify.
    config = KVReuseConfig(reuse_mode="strict", strict_tau_default=TAU, refresh_every=0)
    wrapped = KVReusePolicy(policy, config)
    noise = _noise()

    wrapped.predict_action_chunk(_batch(), noise=noise)
    moved = _batch(top_shift=0.002, wrist_shift=0.002)
    reused = wrapped.predict_action_chunk(moved, noise=noise)

    assert wrapped.last_level is ReuseLevel.L0
    assert max(wrapped.stats.max_patch_delta.values()) == pytest.approx(0.51, abs=0.05)
    assert not torch.equal(reused, policy.predict_action_chunk(moved, noise=noise))


def test_the_empty_camera_slot_is_padded_and_not_counted_as_a_win(policy):
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    batch = _batch()

    wrapped.predict_action_chunk(batch, noise=_noise())
    wrapped.predict_action_chunk(batch, noise=_noise())

    assert wrapped.adapter.padded_cameras == {EMPTY}
    assert wrapped.adapter.cameras() == [TOP, WRIST, EMPTY]
    # The padded slot is a constant image and matches forever, so only the real cameras count.
    assert wrapped.stats.cameras_checked == 4
    assert wrapped.stats.cameras_reused == 2


def test_a_configured_but_absent_camera_takes_the_padded_slot(policy):
    # `prepare_images` pads as many absent cameras as `empty_cameras` allows, in config order, and
    # drops the rest. With one slot, dropping the wrist camera makes *it* the padded one and the
    # declared empty camera falls off the end of the prefix.
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    batch = _batch()
    del batch[WRIST]
    expected = policy.predict_action_chunk(batch, noise=_noise())

    wrapped.predict_action_chunk(batch, noise=_noise())
    actual = wrapped.predict_action_chunk(batch, noise=_noise())

    assert wrapped.adapter.padded_cameras == {WRIST}
    assert wrapped.adapter.cameras() == [TOP, WRIST]
    assert wrapped.last_level is ReuseLevel.L0
    assert wrapped.stats.cameras_checked == 2
    assert wrapped.stats.cameras_reused == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_a_camera_order_change_mid_run_is_refused(policy):
    # Cache keys are positional against the prefix, so re-ordering the cameras would concatenate
    # cached tokens at the wrong offset. A loud failure beats silent corruption.
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    wrapped.predict_action_chunk(_batch(), noise=_noise())

    reordered = _batch()
    del reordered[TOP]  # pushes TOP behind WRIST, since absent cameras are padded in last

    with pytest.raises(ValueError, match="camera set changed mid-run"):
        wrapped.predict_action_chunk(reordered, noise=_noise())


def test_a_vision_token_count_that_contradicts_the_config_is_refused(policy):
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    wrapped.adapter._expected_tokens = 7  # noqa: SLF001

    with pytest.raises(ValueError, match="Prefix token positions would be wrong"):
        wrapped.predict_action_chunk(_batch(), noise=_noise())


def test_select_action_serves_the_chunk_the_policy_would_have_produced(policy):
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    batch = _batch()
    noise = _noise()
    expected = policy.predict_action_chunk(batch, noise=noise)

    served = torch.stack([wrapped.select_action(batch, noise=noise) for _ in range(2)], dim=1)

    assert wrapped.count_queued_actions() == 0  # n_action_steps=2, both served
    assert wrapped.stats.calls == 1
    torch.testing.assert_close(served, expected[:, :2], rtol=0, atol=0)


def test_a_fixed_prefix_length_is_padded_the_way_the_policy_pads_it(policy, monkeypatch):
    # `embed_prefix` right-pads the prefix to `prefix_length` when one is configured. The padded
    # positions are masked out, so the actions match either way; what has to match is the cache
    # geometry, since `denoise_step` crops the KV back to the prefix length after every step.
    monkeypatch.setattr(policy.model, "prefix_length", 24)
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    batch = _batch()
    noise = _noise()
    expected = policy.predict_action_chunk(batch, noise=noise)

    first = wrapped.predict_action_chunk(batch, noise=noise)
    second = wrapped.predict_action_chunk(batch, noise=noise)

    assert wrapped.cache.prefix().prefix_len == 24
    assert wrapped.cache.prefix().past_key_values.get_seq_length() == 24
    assert wrapped.last_level is ReuseLevel.L0
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
