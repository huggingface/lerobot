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

"""Inter-frame KV reuse against a real pi0.5 forward pass.

The reuse layer's own bookkeeping is covered on CPU in `tests/kv_reuse/`. What needs weights is
the claim the adapter makes: that its per-stage path *is* `sample_actions`, decomposed. So the
assertion that matters here is bit-identity against the unmodified policy -- not closeness, which
would hide exactly the kind of transcription error this file exists to catch.

Random weights and a 28-pixel image, because the property is structural: whether a cached prefix
reproduces a freshly built one depends on the wiring, not on the weights being trained or on there
being 256 image tokens per camera rather than four. The backbone itself is the shipped pair
(`gemma_2b` + `gemma_300m`) -- `gemma_300m` cannot serve as the VLM, as PaliGemma's multimodal
projector is built for a 2048-wide text stream whatever the variant says.
"""

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.inference.kv_reuse import KVReuseConfig, KVReusePolicy, ReuseLevel  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from lerobot.utils.random_utils import set_seed  # noqa: E402
from tests.utils import DEVICE  # noqa: E402

# The full gemma_2b + gemma_300m stack is 4 B float32 parameters: too much for a CPU runner, and
# the reason this file belongs to the GPU job rather than the CPU tiers. `tests/conftest.py` puts
# any test under `tests/policies/` that skips for want of an accelerator into the `gpu` mark.
pytestmark = pytest.mark.skipif(
    DEVICE == "cpu", reason="builds the full gemma_2b + gemma_300m backbone; needs an accelerator"
)

TOP = "observation.images.top"
WRIST = "observation.images.wrist"
RESOLUTION = (28, 28)  # SigLIP's patch is 14, so 2 x 2 = 4 tokens per camera
CHUNK_SIZE = 4
ACTION_DIM = 7
STATE_DIM = 14
PROMPT_LENGTH = 5

# 0.002 in [0, 1] input space is 0.51 uint8 levels once pi0.5 has normalised to [-1, 1], so this
# threshold admits that step and nothing larger. A real deployment calibrates it per camera.
TAU = 0.6


@pytest.fixture(scope="module", autouse=True)
def deterministic_kernels():
    """Hold each op to one kernel choice for the length of this module.

    ``exact`` reproduces the policy's *computation*, not the backend's kernel selection. Left to
    itself the XPU backend picks a different reduction order between two identical calls, which
    moved this model's output by ~3e-7 -- so the reference an exactness test compares against is
    not even equal to itself. ``warn_only`` because a backend with no deterministic kernel for some
    op should degrade to a warning here, not fail a test about reuse.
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
    config = PI05Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        image_resolution=RESOLUTION,
        chunk_size=CHUNK_SIZE,
        n_action_steps=2,
        num_inference_steps=2,
        max_action_dim=ACTION_DIM,
        max_state_dim=STATE_DIM,
        input_features={
            TOP: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *RESOLUTION)),
            WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *RESOLUTION)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    )
    with torch.device(DEVICE):  # initialising this many weights on the CPU takes ~30s
        return PI05Policy(config).eval()


def _image(camera_seed: int, shift: float) -> torch.Tensor:
    """A deterministic image, so two calls can be byte-identical by construction."""
    pixels = torch.linspace(0, 1, 3 * RESOLUTION[0] * RESOLUTION[1])
    image = (pixels + 0.37 * camera_seed).remainder(1.0).reshape(1, 3, *RESOLUTION)
    return (image + shift).clamp(0.0, 1.0).to(DEVICE)


def _batch(*, top_shift=0.0, wrist_shift=0.0, prompt_token=11, task="lift the block"):
    return {
        TOP: _image(0, top_shift),
        WRIST: _image(1, wrist_shift),
        OBS_STATE: torch.zeros(1, STATE_DIM, device=DEVICE),
        OBS_LANGUAGE_TOKENS: torch.tensor([[2, prompt_token, 12, 13, 1]], device=DEVICE),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, PROMPT_LENGTH, dtype=torch.bool, device=DEVICE),
        # As `Pi05PrepareStateTokenizerProcessorStep` leaves it: the state is in the prompt, so
        # the string changes on every call of a moving robot.
        "task": [f"Task: {task}, State: {prompt_token} 4 7;\nAction: "],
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
        _batch(prompt_token=21),  # the state moved, so the prompt did
        _batch(prompt_token=21, wrist_shift=0.25),  # one camera moved
        _batch(prompt_token=21, wrist_shift=0.25),  # byte-identical again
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
        ReuseLevel.L1,  # the prompt moved: keep the vision features, rebuild the prefix
        ReuseLevel.FULL,  # `exact` will not re-encode a subset of the cameras
        ReuseLevel.L0,
    ]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_a_camera_that_drops_out_with_identical_pixels_rebuilds_the_prefix(policy):
    # `_preprocess_images` pads an absent camera with the same -1 constant an all-black frame
    # normalises to, so the pixels stay byte-identical while the pad mask flips. The mask shapes the
    # prefix attention and positions, so replaying the prefix would serve the wrong actions.
    noise = _noise()
    present = _batch()
    present[WRIST] = torch.zeros_like(present[WRIST])
    dropped = _batch()
    del dropped[WRIST]  # the last camera, so the pinned order is unchanged
    expected = policy.predict_action_chunk(dropped, noise=noise)

    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    wrapped.predict_action_chunk(present, noise=noise)
    actual = wrapped.predict_action_chunk(dropped, noise=noise)

    assert wrapped.last_level is ReuseLevel.L1  # the pixels are reusable, the prefix is not
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_the_staged_path_runs_in_eval_mode_even_when_handed_a_training_mode_policy(policy):
    # `PI05Policy.predict_action_chunk` starts with `self.eval()`; the staged path has to match.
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
    # `L0` replays one cached prefix on every later call, so an action head that appended to it in
    # place would make the second replay attend over the first replay's own output.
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


def test_a_configured_but_absent_camera_is_padded_and_not_counted_as_a_win(policy):
    wrapped = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact", refresh_every=0))
    batch = _batch()
    del batch[WRIST]

    wrapped.predict_action_chunk(batch, noise=_noise())
    wrapped.predict_action_chunk(batch, noise=_noise())

    assert wrapped.adapter.padded_cameras == {WRIST}
    assert wrapped.adapter.cameras() == [TOP, WRIST]
    # The padded camera is a constant image and matches forever, so only the real one counts.
    assert wrapped.stats.cameras_checked == 2
    assert wrapped.stats.cameras_reused == 1


def test_a_camera_order_change_mid_run_is_refused(policy):
    # Cache keys are positional against the prefix, so re-ordering the cameras would concatenate
    # cached tokens at the wrong offset. A loud failure beats silent corruption. A camera dropping
    # off the *end* is not a reorder and is allowed: the policy pads the slot, so the positions
    # still line up and the padded camera reads as changed.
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
