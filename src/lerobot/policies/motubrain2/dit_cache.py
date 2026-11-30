"""Trajectory-local velocity caching for joint video and action denoising."""

import logging
import math
from dataclasses import dataclass, fields, replace

import torch
from torch.nn import functional


@dataclass(frozen=True)
class DiTCacheConfig:
    threshold: float | None = None
    threshold_2: float | None = None
    skip_steps: int = 4
    skip_steps_2: int = 2
    damping: float = 0.25

    def __post_init__(self):
        for value in (self.threshold, self.threshold_2):
            if value is not None and (type(value) not in (int, float) or not -1 <= value <= 1):
                raise ValueError("DiT cache cosine thresholds must be in [-1, 1]")
        if self.threshold is None and self.threshold_2 is not None:
            raise ValueError("A secondary DiT cache threshold requires a primary threshold")
        for interval in (self.skip_steps, self.skip_steps_2):
            if type(interval) is not int or interval < 1:
                raise ValueError("DiT cache skip intervals must be positive integers")
        if type(self.damping) not in (int, float) or not math.isfinite(self.damping) or self.damping < 0:
            raise ValueError("DiT cache damping must be finite and nonnegative")

    @classmethod
    def from_options(cls, options, *, default_enabled=False):
        enabled = getattr(options, "dit_cache_enabled", None)
        if enabled is not None and type(enabled) is not bool:
            raise ValueError("dit_cache_enabled must be true, false or null")
        config = cls(**{f.name: getattr(options, "dit_cache_" + f.name, f.default) for f in fields(cls)})
        if enabled is False:
            return cls()
        if config.threshold is None and (enabled is True or default_enabled):
            return replace(config, threshold=0.95, threshold_2=0.93)
        return config

    @classmethod
    def for_recipe(cls, options, recipe):
        # The released bundles identify Base and Distill by their saved sampling recipe.
        is_base = (
            recipe.get("sampler"),
            recipe.get("steps"),
            recipe.get("video_shift"),
            recipe.get("action_shift"),
        ) == ("euler", 30, 6, 1)
        return cls.from_options(options, default_enabled=is_base)


class DiTCache:
    """Keep the last two real predictions from one trajectory, after guidance."""

    def __init__(self, config):
        self.config = config
        self.history = []
        self.remaining = 0
        self.skipped = 0
        self.computed = 0

    def step(self, index, timestep, predict, *, skip_video=False):
        # Both modalities extrapolate on the global action schedule, including during RTC.
        time = timestep.to(torch.bfloat16).float()
        if self.remaining:
            self.remaining -= 1
            self.skipped += 1
            (t0, v0, a0), (t1, v1, a1) = self.history
            if self.config.damping == 0 or abs(t1 - t0) <= 1e-8:
                return v1, a1
            delta = time - t1

            def extrapolate(previous, latest):
                return latest + (latest - previous) / (t1 - t0) * delta * self.config.damping

            return extrapolate(v0, v1), extrapolate(a0, a1)

        video, action = predict()
        self.computed += 1
        if index >= 2 and self.config.threshold is not None:
            _, last_video, last_action = self.history[-1]
            previous, current = (last_action, action) if skip_video else (last_video, video)
            similarity = functional.cosine_similarity(
                current.flatten().unsqueeze(0), previous.flatten().unsqueeze(0)
            ).item()
            # The reference counts the triggering (real) step in the interval.
            if similarity > self.config.threshold:
                self.remaining = self.config.skip_steps - 1
            elif self.config.threshold_2 is not None and similarity > self.config.threshold_2:
                self.remaining = self.config.skip_steps_2 - 1
        self.history = self.history[-1:] + [(time.item(), video.detach().clone(), action.detach().clone())]
        return video, action

    def log_stats(self):
        logging.getLogger(__name__).info(
            "DiT cache: %d real forwards, %d skipped", self.computed, self.skipped
        )
