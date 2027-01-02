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

import json

import pytest
import torch

from lerobot.inference.kv_reuse import adapter as adapter_module
from lerobot.inference.kv_reuse.configuration_kv_reuse import KVReuseConfig
from lerobot.inference.kv_reuse.modeling_kv_reuse import KVReuseStats
from lerobot.inference.kv_reuse.planner import ReuseLevel

TOP = "observation.images.top"
WRIST = "observation.images.wrist"
PATCH = 8

# A threshold that admits a 0.255-level step but not three of them, so a drifting camera is
# reused for a while and then is not. See `test_the_reference_frame_is_never_re_based`.
DRIFT_TAU = 0.6


def _levels(wrapped):
    return dict(wrapped.stats.levels)


# --- off is a true bypass -----------------------------------------------------------------------


def test_off_mode_calls_the_policy_and_touches_nothing_else(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(reuse_mode="off"))
    batch = batch_factory()

    actions = wrapped.predict_action_chunk(batch)
    wrapped.predict_action_chunk(batch)

    # The baseline every speedup is divided by: it must not carry the treatment's bookkeeping.
    assert wrapped.policy.chunk_calls == 2
    assert wrapped.adapter.embed_views_calls == 0
    assert wrapped.adapter.build_prefix_calls == 0
    assert wrapped.cache.prefix() is None
    assert _levels(wrapped) == {"FULL": 2}
    torch.testing.assert_close(actions, wrapped.policy.predict_action_chunk(batch))


# --- level selection ----------------------------------------------------------------------------


def test_a_cold_cache_recomputes_through_the_models_own_batched_path(make_wrapped, batch_factory):
    wrapped = make_wrapped()

    wrapped.predict_action_chunk(batch_factory())

    assert wrapped.last_level is ReuseLevel.FULL
    assert wrapped.adapter.embed_views_calls == 1
    assert wrapped.adapter.build_prefix_calls == 1
    assert wrapped.adapter.run_action_calls == 1


def test_an_unchanged_observation_runs_only_the_action_head(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))
    batch = batch_factory()

    wrapped.predict_action_chunk(batch)
    wrapped.predict_action_chunk(batch)

    assert wrapped.last_level is ReuseLevel.L0
    assert wrapped.adapter.embed_views_calls == 1
    assert wrapped.adapter.build_prefix_calls == 1
    assert wrapped.adapter.run_action_calls == 2


def test_the_same_prefix_can_be_replayed_more_than_once(make_wrapped, batch_factory):
    # The action head must not consume the prefix KV, or the second replay would attend over the
    # first replay's own output.
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))
    batch = batch_factory()

    first = wrapped.predict_action_chunk(batch)
    second = wrapped.predict_action_chunk(batch)
    third = wrapped.predict_action_chunk(batch)

    assert wrapped.last_level is ReuseLevel.L0
    torch.testing.assert_close(second, first, rtol=0, atol=0)
    torch.testing.assert_close(third, first, rtol=0, atol=0)


def test_a_state_change_rebuilds_the_prefix_without_re_encoding_the_cameras(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))

    wrapped.predict_action_chunk(batch_factory(state=0.0))
    wrapped.predict_action_chunk(batch_factory(state=1.0))

    assert wrapped.last_level is ReuseLevel.L1
    assert wrapped.adapter.embed_views_calls == 1  # no tower call on the second decision
    assert wrapped.adapter.build_prefix_calls == 2


@pytest.mark.parametrize("mode", ["exact", "strict"])
def test_one_moved_camera_re_encodes_every_camera(make_wrapped, batch_factory, mode):
    # Reuse is per call, not per camera: the tower runs as one batched call over all cameras, so
    # re-encoding only the camera that moved would trade one large call for several small ones.
    wrapped = make_wrapped(KVReuseConfig(reuse_mode=mode, refresh_every=0))
    first = batch_factory()
    second = dict(first)
    second[WRIST] = second[WRIST] + 1.0

    wrapped.predict_action_chunk(first)
    wrapped.predict_action_chunk(second)

    assert wrapped.last_level is ReuseLevel.FULL
    assert wrapped.adapter.embed_views_calls == 2


def test_a_task_change_recomputes_everything(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))

    wrapped.predict_action_chunk(batch_factory(task="pick up the cube"))
    wrapped.predict_action_chunk(batch_factory(task="open the drawer"))

    assert wrapped.last_level is ReuseLevel.FULL


# --- exactness ----------------------------------------------------------------------------------


def test_exact_mode_is_bit_identical_to_no_reuse(make_wrapped, batch_factory):
    # The promise `exact` makes. Not "close": identical, over a sequence mixing repeats, state
    # changes, camera motion and a task switch.
    sequence = [
        batch_factory(),
        batch_factory(),
        batch_factory(state=1.0),
        batch_factory(shift=0.5, state=1.0),
        batch_factory(shift=0.5, state=1.0),
        batch_factory(shift=0.5, state=1.0, task="open the drawer"),
    ]
    noise = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)

    baseline = make_wrapped(KVReuseConfig(reuse_mode="off"))
    reuse = make_wrapped(KVReuseConfig(reuse_mode="exact", refresh_every=0))

    for batch in sequence:
        expected = baseline.predict_action_chunk(batch, noise=noise)
        actual = reuse.predict_action_chunk(batch, noise=noise)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # And it did reuse something, or the assertion above would be vacuous.
    assert reuse.stats.levels["L0"] > 0


def test_verification_reports_zero_deviation_in_exact_mode(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(reuse_mode="exact", refresh_every=0, verify_every=1))
    batch = batch_factory()

    wrapped.predict_action_chunk(batch)
    wrapped.predict_action_chunk(batch)

    assert wrapped.adapter.full_calls == 2
    assert wrapped.stats.rel_rms == [0.0, 0.0]
    assert wrapped.stats.max_abs == [0.0, 0.0]


def test_verification_sees_the_deviation_an_approximate_hit_introduces(make_wrapped, batch_factory):
    # `strict` with a non-zero tau does approximate, and this is the knob that quantifies it
    # rather than assuming it is small.
    config = KVReuseConfig(reuse_mode="strict", refresh_every=0, verify_every=2, strict_tau_default=DRIFT_TAU)
    wrapped = make_wrapped(config)

    wrapped.predict_action_chunk(batch_factory(shift=0.0))
    wrapped.predict_action_chunk(batch_factory(shift=0.001))

    assert wrapped.last_level is ReuseLevel.L0
    assert wrapped.stats.rel_rms[0] > 0.0
    assert wrapped.stats.summary()["max_abs_max"] > 0.0


def test_verification_shares_one_noise_draw_when_the_caller_omits_it(make_wrapped, batch_factory):
    # Every normal `select_action` call passes no noise. The measured call and the reference must
    # still see one sample, or the recorded deviation measures the sampler instead of the reuse --
    # and `exact` would look inexact.
    config = KVReuseConfig(reuse_mode="exact", refresh_every=0, verify_every=1)
    wrapped = make_wrapped(config, draw_noise=True)
    batch = batch_factory()

    wrapped.predict_action_chunk(batch)
    wrapped.predict_action_chunk(batch)

    assert wrapped.stats.levels["L0"] == 1
    assert wrapped.stats.rel_rms == [0.0, 0.0]


def test_noise_is_drawn_up_front_only_on_verification_calls(make_wrapped, batch_factory):
    # Drawing through the adapter on every call would change which sample a non-verified call
    # gets, for nothing.
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0, verify_every=2), draw_noise=True)

    wrapped.predict_action_chunk(batch_factory())
    wrapped.predict_action_chunk(batch_factory())
    wrapped.predict_action_chunk(batch_factory())

    assert wrapped.adapter.sample_noise_calls == 1


def test_verification_is_off_by_default(make_wrapped, batch_factory):
    wrapped = make_wrapped()

    wrapped.predict_action_chunk(batch_factory())

    assert wrapped.adapter.full_calls == 0
    assert wrapped.stats.rel_rms == []


# --- staleness bounds ---------------------------------------------------------------------------


def test_the_reference_frame_is_never_re_based(make_wrapped, batch_factory):
    # A camera drifting by just under tau on every call must not be reusable forever. The
    # comparison is against the frame the cached tokens were computed from, so the sub-threshold
    # steps accumulate and the third one trips the gate.
    config = KVReuseConfig(reuse_mode="strict", refresh_every=0, strict_tau_default=DRIFT_TAU)
    wrapped = make_wrapped(config)

    for step in range(4):
        wrapped.predict_action_chunk(batch_factory(shift=0.001 * step))

    assert _levels(wrapped) == {"FULL": 2, "L0": 2}
    assert wrapped.stats.max_patch_delta[TOP] == pytest.approx(0.765, abs=1e-3)


def test_a_refresh_is_forced_every_nth_call(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(refresh_every=2))
    batch = batch_factory()

    for _ in range(5):
        wrapped.predict_action_chunk(batch)

    assert _levels(wrapped) == {"FULL": 3, "L0": 2}
    # The cold-cache recompute on the first call is not a forced refresh.
    assert wrapped.stats.forced_refreshes == 2


def test_a_refresh_every_of_zero_disables_the_forced_refresh(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))
    batch = batch_factory()

    for _ in range(5):
        wrapped.predict_action_chunk(batch)

    assert _levels(wrapped) == {"FULL": 1, "L0": 4}
    assert wrapped.stats.forced_refreshes == 0


def test_reset_drops_the_cache_and_every_comparison_baseline(make_wrapped, batch_factory):
    # Without this the first frame of a new episode is compared against the last frame of the
    # previous one -- a different scene, and often a visually similar one, so the hit would be
    # plausible and wrong.
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))
    batch = batch_factory()

    wrapped.predict_action_chunk(batch)
    wrapped.reset()
    wrapped.predict_action_chunk(batch)

    assert wrapped.policy.resets == 1
    assert wrapped.last_level is ReuseLevel.FULL
    assert wrapped.adapter.embed_views_calls == 2
    assert wrapped.count_queued_actions() == 0


# --- the action queue ---------------------------------------------------------------------------


def test_select_action_serves_n_action_steps_from_one_chunk(make_wrapped, batch_factory):
    # The queue has to live in the wrapper: the wrapped policy's own `select_action` would call
    # its own `predict_action_chunk` and bypass reuse entirely.
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))
    batch = batch_factory()

    served = [wrapped.select_action(batch) for _ in range(4)]

    assert all(action.shape == (1, 2) for action in served)
    assert wrapped.stats.calls == 2  # one chunk per n_action_steps=3 actions
    assert wrapped.count_queued_actions() == 2


def test_dropping_queued_actions_also_forces_a_full_recompute(make_wrapped, batch_factory):
    # The caller is signalling that the conditioning changed; anything the adapter does not
    # surface as a state or task change would otherwise be served from the cache.
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))
    batch = batch_factory()

    wrapped.select_action(batch)
    wrapped.drop_queued_actions()

    assert wrapped.count_queued_actions() == 0
    assert wrapped.policy.drops == 1

    wrapped.select_action(batch)
    assert wrapped.last_level is ReuseLevel.FULL


# --- statistics ---------------------------------------------------------------------------------


def test_a_padded_camera_is_not_counted_as_a_reuse_win(make_wrapped, batch_factory):
    # A configured-but-absent camera is a constant image, so it matches forever. Counting it
    # would inflate the vision-skip rate by one camera's worth.
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0), padded=("observation.images.empty",))

    wrapped.predict_action_chunk(batch_factory(shift=0.0))
    wrapped.predict_action_chunk(batch_factory(shift=1.0))

    assert wrapped.stats.cameras_checked == 4  # the padded camera is not among them
    assert wrapped.stats.cameras_reused == 0
    assert wrapped.stats.reuse_rate == 0.0
    assert "observation.images.empty" not in wrapped.stats.checked_per_camera


def test_reuse_is_counted_per_camera_so_a_camera_that_never_changes_is_named(make_wrapped, batch_factory):
    # A camera whose bytes never change while the others do is either a static view or a stuck
    # sensor. The totals cannot say which camera it is; the per-camera counts name it, which is
    # what a camera-health monitor downstream needs.
    wrapped = make_wrapped(KVReuseConfig(reuse_mode="exact", refresh_every=0))

    for step in range(4):
        batch = batch_factory(shift=0.0)
        batch[WRIST] = batch[WRIST] + float(step)  # the wrist camera moves; the top camera is frozen
        wrapped.predict_action_chunk(batch)

    assert wrapped.stats.checked_per_camera == {TOP: 4, WRIST: 4}
    assert wrapped.stats.reused_per_camera == {TOP: 3, WRIST: 0}
    assert wrapped.stats.cameras_checked == 8  # the totals are the sums over cameras
    assert wrapped.stats.cameras_reused == 3
    assert wrapped.stats.reuse_rate_per_camera == {TOP: 0.75, WRIST: 0.0}

    summary = wrapped.stats.summary()
    assert summary["reused_per_camera"] == {TOP: 3, WRIST: 0}
    assert summary["checked_per_camera"] == {TOP: 4, WRIST: 4}
    assert summary["reuse_rate_per_camera"] == {TOP: 0.75, WRIST: 0.0}
    json.dumps(summary)  # still flat and serialisable


def test_the_reuse_rate_is_zero_before_anything_has_been_checked():
    assert KVReuseStats().reuse_rate == 0.0
    assert KVReuseStats().summary()["rel_rms_max"] is None


def test_the_summary_is_json_serialisable(make_wrapped, batch_factory):
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0, verify_every=1))
    wrapped.predict_action_chunk(batch_factory())

    assert json.loads(json.dumps(wrapped.stats.summary()))["calls"] == 1


# --- the wrapper stands in for a policy ---------------------------------------------------------


def test_unknown_attributes_fall_through_to_the_wrapped_policy(make_wrapped):
    wrapped = make_wrapped()

    assert wrapped.greeting == "hello"
    assert next(wrapped.parameters()).shape == (1,)
    assert repr(wrapped) == "KVReusePolicy(FakePolicy, reuse_mode='exact')"

    with pytest.raises(AttributeError):
        _ = wrapped.no_such_attribute


def test_the_wrapped_policy_config_is_not_shadowed_by_the_reuse_settings(make_wrapped):
    # LeRobot's inference paths read `policy.config.use_amp`, `.n_action_steps` and friends off
    # whatever they were handed. The reuse settings live under their own name.
    wrapped = make_wrapped(KVReuseConfig(reuse_mode="strict"))

    assert wrapped.config is wrapped.policy.config
    assert wrapped.reuse_config.reuse_mode == "strict"


def test_moving_the_policy_invalidates_the_cache(make_wrapped, batch_factory):
    # Cached tokens and prefix KV stay on the old device, or in the old dtype, after a move; the
    # next call has to rebuild rather than compare against them.
    wrapped = make_wrapped(KVReuseConfig(refresh_every=0))
    batch = batch_factory()
    wrapped.predict_action_chunk(batch)
    wrapped.predict_action_chunk(batch)
    assert wrapped.last_level is ReuseLevel.L0

    wrapped.to("cpu")
    wrapped.predict_action_chunk(batch)

    assert wrapped.last_level is ReuseLevel.FULL
    assert wrapped.adapter.embed_views_calls == 2


def test_moving_the_policy_returns_the_wrapper_rather_than_the_wrapped_module(make_wrapped):
    # `policy = policy.to(device); policy.eval()` is how LeRobot's own rollout path prepares a
    # policy. Left to `__getattr__` these would return the inner module, rebinding the caller's
    # name to the unwrapped policy and turning reuse off with no error.
    wrapped = make_wrapped()

    assert wrapped.to("cpu").eval() is wrapped
    assert wrapped.policy.moved == [("cpu",)]
    assert wrapped.policy.training is False

    assert wrapped.train() is wrapped
    assert wrapped.policy.training is True


def test_the_staged_path_puts_the_policy_in_eval_mode_like_its_own_entry_point(make_wrapped, batch_factory):
    # `PI05Policy.predict_action_chunk` and `SmolVLAPolicy.predict_action_chunk` both begin with
    # `self.eval()`. The staged path bypasses them, so it has to do the same, or a policy built from
    # its config rather than `from_pretrained` runs the staged stages on the training branch.
    wrapped = make_wrapped()
    assert wrapped.policy.training is True

    wrapped.predict_action_chunk(batch_factory())

    assert wrapped.policy.training is False


# --- the adapter registry -----------------------------------------------------------------------


class _UnregisteredConfig:
    type = "no_such_policy"


class _UnregisteredPolicy:
    def __init__(self):
        self.config = _UnregisteredConfig()


def test_an_adapter_can_be_registered_for_any_policy_type(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(adapter_module, "_ADAPTERS", dict(adapter_module._ADAPTERS))
    adapter_module.register_kv_reuse_adapter("no_such_policy", lambda policy: sentinel)

    assert adapter_module.make_kv_reuse_adapter(_UnregisteredPolicy()) is sentinel


def test_an_unsupported_policy_says_what_is_supported_and_how_to_extend_it():
    with pytest.raises(NotImplementedError, match=r"\['pi05', 'smolvla'\]"):
        adapter_module.make_kv_reuse_adapter(_UnregisteredPolicy())


def test_a_policy_without_a_config_type_is_rejected():
    with pytest.raises(TypeError, match="no config.type"):
        adapter_module.make_kv_reuse_adapter(object())
