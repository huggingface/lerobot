# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from math import e

import pytest
import torch

from lerobot.policies.chunk import ExecutionMode
from lerobot.policies.motubrain2.rtc import chunk_spec, prepare_rtc
from lerobot.policies.motubrain2.sampling import sample_actions
from lerobot.policies.rtc.configuration_rtc import RTCConfig


def test_trained_rtc_capability_and_invalid_requests():
    trained = RTCConfig(mode="trained", execution_horizon=3)
    assert ExecutionMode.RTC_TRAINED in chunk_spec(8, 4, trained, training_max_delay=2).modes
    assert ExecutionMode.RTC_TRAINED not in chunk_spec(8, 4, None).modes
    with pytest.raises(ValueError, match="rtc_training_max_delay"):
        chunk_spec(8, 4, trained)
    action = torch.zeros(1, 8, 2)
    previous = torch.ones(5, 2)

    def check(prefix, delay, config):
        return prepare_rtc(
            action, prefix, inference_delay=delay, execution_horizon=None, config=config, training_max_delay=2
        )

    with pytest.raises(ValueError, match="nonzero inference_delay"):
        check(None, 1, trained)
    with pytest.raises(ValueError, match="checkpoint limit"):
        check(previous, 3, trained)
    with pytest.raises(ValueError, match="disabled"):
        check(previous, 0, RTCConfig(enabled=False))
    with pytest.raises(ValueError, match="finite"):
        check(previous * torch.nan, 0, trained)


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        ("LINEAR", [1.0, 1.0, 0.5]),
        ("ONES", [1.0, 1.0, 1.0]),
        ("ZEROS", [1.0, 0.0, 0.0]),
        ("EXP", [1.0, 1.0, 0.1887703344]),
        (None, [1.0, 1.0, 0.1887703344]),
    ],
)
def test_guided_rtc_reapplies_model_space_prefix_at_every_step(schedule, expected):
    config = (
        RTCConfig(execution_horizon=4, prefix_attention_schedule=schedule) if schedule is not None else None
    )
    previous = torch.arange(10.0, 16.0).reshape(1, 6, 1)
    calls = []

    def predict(v, a, text, vt, at, **kwargs):
        calls.append(a.clone())
        assert at.shape == (1,)
        return torch.zeros_like(v), torch.zeros_like(a)

    video = torch.zeros(1, 1, 1, 1, 1, 1)
    text = torch.ones(1, 1, 1)
    args = {"action_mask": torch.ones(1, 8, 1, dtype=torch.bool), "future_frames": 1, "steps": 2, "seed": 0}
    baseline = sample_actions(predict, video, text, **args)
    calls.clear()
    actual = sample_actions(
        predict,
        video,
        text,
        **args,
        prev_chunk_left_over=previous,
        inference_delay=1,
        rtc_config=config,
        execution_horizon=3,
    )
    reference = baseline.clone()
    weights = torch.tensor(expected)[None, :, None]
    for current in [*calls, actual]:
        reference[:, :3] = weights * previous[:, :3] + (1 - weights) * reference[:, :3]
        torch.testing.assert_close(current, reference)


def test_exponential_weights_match_the_reference_fp32_schedule():
    length = 23
    action = torch.zeros(1, 24, 55)
    prefix = action[:, :length]
    _, weights, _ = prepare_rtc(
        action, prefix, inference_delay=1, execution_horizon=None, config=None, training_max_delay=0
    )
    ramp = ((length - torch.arange(length, dtype=torch.float32)) / (length - 1)).clamp(0, 1)
    expected = ramp * (ramp.exp() - 1) / (e - 1)
    torch.testing.assert_close(weights.flatten(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("release_profile", [False, True])
def test_trained_rtc_hard_prefix_and_batched_timestep(release_profile):
    config = None if release_profile else RTCConfig(mode="trained", execution_horizon=3)
    previous = torch.randn(2, 3, 2)
    previous[:, 0, 0] = -0.0

    def predict(v, a, text, vt, at, **kwargs):
        torch.testing.assert_close(a[:, :2], previous[:, :2])
        assert at.shape == (2, 8)
        assert (at[:, :2] == 0).all() and (at[:, 2:] > 0).all()
        return torch.zeros_like(v), torch.ones_like(a)

    result = sample_actions(
        predict,
        torch.zeros(2, 1, 1, 1, 1, 1),
        torch.ones(2, 1, 1),
        action_mask=torch.ones(2, 8, 2, dtype=torch.bool),
        future_frames=1,
        sampler="cm4",
        seed=11,
        rtc_config=config,
        prev_chunk_left_over=previous,
        inference_delay=2,
        rtc_training_max_delay=0 if release_profile else 2,
        reference_rtc=release_profile,
    )
    torch.testing.assert_close(result[:, :2], previous[:, :2])
    if release_profile:
        assert result[:, 0, 0].signbit().all()


@pytest.mark.parametrize("release_profile", [False, True])
def test_controller_prefix_reanchors_and_truncates(tiny_bundle, encoders, release_profile):
    import json

    from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Config, Motubrain2Policy

    cfg = Motubrain2Config.from_pretrained(tiny_bundle)
    cfg.controller_profile = "robot.json"
    cfg.rtc_anchor_feature = "observation.rtc_anchor"
    cfg.reference_rtc = release_profile
    if not release_profile:
        cfg.rtc_config = RTCConfig(mode="trained", execution_horizon=2)
        cfg.rtc_training_max_delay = 2
    cfg.reference_inference = True
    cfg.memory_frames = 0
    directory = tiny_bundle / "assets" / "controller"
    directory.mkdir()
    (directory / cfg.controller_profile).write_text(
        json.dumps({"fields": [{"name": "joints", "kind": "relative", "width": 4, "model_offset": 0}]})
    )
    policy = Motubrain2Policy.from_pretrained(tiny_bundle, config=cfg)
    batch = {key: torch.zeros(1, 3, 4, 4) for key in cfg.camera_keys.values()}
    batch.update({"task": ["lift"], "observation.state": torch.zeros(1, 4)})
    future = torch.arange(8.0).reshape(2, 4)
    for anchor in (None, torch.ones(1, 4)):
        if anchor is not None:
            batch[cfg.rtc_anchor_feature] = anchor
        chunk = policy.predict_action_chunk(batch, prev_chunk_left_over=future, inference_delay=3)
        torch.testing.assert_close(chunk[0, :2].cpu(), future)
    with pytest.raises(ValueError, match="RTC anchor"):
        policy.predict_action_chunk(batch, prev_chunk_left_over=future[:0], inference_delay=0)


def test_full_outputs_preserve_controller_validity(tiny_bundle, encoders):
    import json

    from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Config, Motubrain2Policy

    cfg = Motubrain2Config.from_pretrained(tiny_bundle)
    cfg.controller_profile = "partial.json"
    cfg.reference_inference = True
    cfg.memory_frames = 0
    directory = tiny_bundle / "assets/controller"
    directory.mkdir()
    (directory / cfg.controller_profile).write_text(
        json.dumps(
            {
                "fields": [
                    {"name": "active", "kind": "linear", "width": 3, "model_offset": 0},
                    {"name": "held", "kind": "linear", "width": 1, "model_offset": 3, "model_used": False},
                ]
            }
        )
    )
    policy = Motubrain2Policy.from_pretrained(tiny_bundle, config=cfg)
    batch = {key: torch.zeros(1, 3, 4, 4) for key in cfg.camera_keys.values()} | {"task": ["lift"]}
    outputs = policy.predict_chunk_outputs(batch)
    assert outputs["decoded_valid"][..., :3].all()
    assert not outputs["decoded_valid"][..., 3].any()
    assert (outputs["decoded_action"][..., 3] == 0).all()
    with pytest.raises(ValueError, match="invalid waypoints"):
        policy.predict_action_chunk(batch)
