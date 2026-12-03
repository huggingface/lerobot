# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motubrain 2.0 chunk capabilities and model-space RTC continuation."""

import math

import torch
from torch import Tensor

from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.chunk import ChunkPolicySpec, ExecutionMode
from lerobot.policies.rtc.configuration_rtc import RTCConfig, validate_trained_rtc_horizon


def chunk_spec(
    chunk_size: int, n_action_steps: int, rtc_config: RTCConfig | None, training_max_delay: int = 0
) -> ChunkPolicySpec:
    modes = [ExecutionMode.CHUNK, ExecutionMode.RTC_GUIDED]
    if training_max_delay > 0:
        modes.append(ExecutionMode.RTC_TRAINED)
    if rtc_config is not None and rtc_config.enabled and rtc_config.mode == "trained":
        validate_trained_rtc_horizon(rtc_config.execution_horizon, chunk_size, training_max_delay)
    return ChunkPolicySpec(
        chunk_size, n_action_steps, modes=tuple(modes), training_max_delay=training_max_delay
    )


def prepare_rtc(
    action: Tensor,
    previous: Tensor | None,
    *,
    inference_delay: int | None,
    execution_horizon: int | None,
    config: RTCConfig | None,
    training_max_delay: int,
    reference_rtc: bool = False,
) -> tuple[Tensor | None, Tensor | None, int]:
    """Prepare a model-space prefix, its per-step blend weights and the number of clean action tokens."""
    delay = 0 if inference_delay is None else inference_delay
    if type(delay) is not int or delay < 0:
        raise ValueError("inference_delay must be a nonnegative number of control steps")
    batch, steps, dims = action.shape
    horizon = config.execution_horizon if config is not None else steps
    trained = config is not None and config.enabled and config.mode == "trained"
    if trained:
        validate_trained_rtc_horizon(horizon, steps, training_max_delay)
    if previous is None:
        if delay:
            raise ValueError("A nonzero inference_delay requires prev_chunk_left_over")
        return None, None, 0
    if config is not None and not config.enabled:
        raise ValueError("Received prev_chunk_left_over while RTC is disabled")
    if previous.ndim == 2:
        previous = previous.unsqueeze(0)
    if previous.ndim != 3 or (previous.shape[0], previous.shape[2]) != (batch, dims) or not previous.shape[1]:
        raise ValueError(f"Expected a nonempty RTC prefix of shape [{batch}, K, {dims}]")
    if not previous.is_floating_point() or not torch.isfinite(previous).all():
        raise ValueError("RTC prefix must contain finite floating-point actions")

    if execution_horizon is not None:
        horizon = min(horizon, execution_horizon)
    if horizon <= 0:
        raise ValueError("execution_horizon must be positive")
    length = min(previous.shape[1], steps, horizon)
    if reference_rtc and config is None:
        locked = min(delay, length)
        if not locked:
            return None, None, 0
        return previous[:, :locked].to(action), None, locked
    previous = previous[:, :length].to(action)
    indices = torch.arange(length, device=action.device)
    schedule = config.prefix_attention_schedule if config is not None else RTCAttentionSchedule.EXP
    if trained or schedule == RTCAttentionSchedule.ZEROS or delay >= length:
        weights = (indices < delay).to(action.dtype)
    elif schedule == RTCAttentionSchedule.ONES:
        weights = torch.ones_like(indices, dtype=action.dtype)
    else:
        weights = ((length - indices.float()) / (length - delay)).clamp(max=1)
        if schedule == RTCAttentionSchedule.EXP:
            weights = weights * (torch.exp(weights) - 1) / (math.e - 1)
        elif schedule != RTCAttentionSchedule.LINEAR:
            raise ValueError(f"Unknown RTC prefix attention schedule {schedule!r}")
    if trained and delay > min(length, training_max_delay):
        raise ValueError("Trained RTC delay exceeds available continuation or checkpoint limit")
    return previous, weights[None, :, None], delay if trained else 0


def blend_prefix(action: Tensor, previous: Tensor | None, weights: Tensor | None) -> Tensor:
    if previous is None:
        return action
    n = previous.shape[1]
    if weights is None:
        action[:, :n] = previous
    else:
        action[:, :n] = weights * previous + (1 - weights) * action[:, :n]
    return action
