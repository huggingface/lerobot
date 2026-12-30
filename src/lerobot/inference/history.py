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

"""Execution record and history sampling shared by every chunk execution path.

The side that sees every control tick (the robot client, or the evaluation loop)
records what each tick observed and which policy action it dispatched. A chunk
request then carries the history its policy needs, laid out as a training sample:

* the declared history (:func:`policy_history`) maps each windowed input to its
  offsets before the current frame, ``observation.action`` for past commands;
* a sampled history (:meth:`ExecutionRecord.sample`) maps each of them to its past
  values, oldest first, and ``{key}_is_pad`` to their padding.

Observation offsets sample the tick captured closest to ``capture + offset x
interval``, so late or skipped ticks do not stretch the window the way counting calls
would; targets before the first recorded tick are padding, like a dataset window
crossing the episode start. A command is the one in effect at its target: the last
action dispatched at or before it. Sampling never fails on a timing gap.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FrameOffsets
from lerobot.policies import prepare_observation_for_inference
from lerobot.utils.constants import OBS_ACTION


def policy_history(
    config: PreTrainedConfig, recorded: Mapping[str, str] | None = None
) -> dict[str, tuple[int, ...]]:
    """The offsets before the current frame of every input a policy's chunk calls read.

    Windows come from the config's ``inference_frame_offsets`` (see :meth:`FrameOffsets.windows`): an
    observation window ends at the current frame, which arrives with the observation, and
    past commands (``observation.action``) lie before it. A declared window with no past
    frame keeps its key: the policy still gets the feature with a time axis.

    Args:
        config: The policy's config.
        recorded: The observation key each policy key is recorded under (:func:`recorded_names`),
            to key the history the way a recorder sees it.

    Raises:
        ValueError: If the inference frame offsets declare targets, or windows a runner cannot serve.
    """
    frame_offsets = getattr(config, "inference_frame_offsets", None) or FrameOffsets()
    if frame_offsets.action is not None or frame_offsets.reward is not None:
        raise ValueError(
            "Inference frame offsets declare inputs only: use observation ACTION for past commands."
        )
    features = getattr(config, "input_features", None) or {}
    history: dict[str, tuple[int, ...]] = {}
    for key, offsets in frame_offsets.windows(
        {key: feature.type for key, feature in features.items()}
    ).items():
        if list(offsets) != sorted(set(offsets)):
            raise ValueError(
                f"The inference window of {key} must be distinct ascending offsets, got {offsets}."
            )
        if key == OBS_ACTION and offsets[-1] >= 0:
            raise ValueError(f"Past commands must lie before the current frame, got {offsets}.")
        if key != OBS_ACTION and offsets[-1] != 0:
            raise ValueError(
                f"The inference window of {key} must end at the current frame (0), got {offsets}."
            )
        history[key] = offsets if key == OBS_ACTION else offsets[:-1]
    if recorded is None:
        return history
    if missing := sorted(set(history) - {OBS_ACTION} - set(recorded)):
        raise ValueError(f"History features have no recorded observation: {missing}.")
    return {recorded.get(key, key): offsets for key, offsets in history.items()}


def recorded_names(keys: Iterable[str], rename_maps: Iterable[Mapping[str, str]]) -> dict[str, str]:
    """Map each policy feature name to the observation key it is recorded under.

    ``rename_maps`` are the preprocessor's rename steps in order; a recorder sees keys
    before any of them applies.
    """
    names = {key: key for key in keys}
    for rename_map in rename_maps:
        names = {key: rename_map.get(name, name) for key, name in names.items()}
    return {policy_name: key for key, policy_name in names.items()}


@dataclass
class _Tick:
    time: float
    values: dict[str, Any]
    action: Any = None


def _snapshot(value: Any) -> Any:
    """Keep the captured value even when the producer reuses its buffer."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


class ExecutionRecord:
    """Per-tick observations and dispatched actions since the last reset.

    Only the features a history declares are stored, for its lookback plus two
    intervals of ticks.
    Not thread-safe: engines guard it with the lock that orders their captures.
    """

    def __init__(
        self,
        history: Mapping[str, tuple[int, ...]],
        *,
        interval: float,
        action_padding_value: Callable[[], Any] | None = None,
    ) -> None:
        """Bind a declared history to the control interval it is sampled at.

        Args:
            history: The declared history (:func:`policy_history`), keyed as recorded.
            interval: Seconds per policy action, i.e. per training frame.
            action_padding_value: Builds the value of a padded command slot.
        """
        if interval <= 0:
            raise ValueError("History interval must be positive.")
        self.history = dict(history)
        self.interval = interval
        self._features = set(history) - {OBS_ACTION}
        lookback = -min((offset for offsets in history.values() for offset in offsets), default=0)
        self._keep_seconds = (lookback + 2) * interval
        self._pad_action = action_padding_value
        self._ticks: deque[_Tick] = deque()
        self._held_command: Any = None
        self._start: float | None = None
        self._first: dict[str, Any] = {}

    @property
    def active(self) -> bool:
        """Whether this record has anything to keep."""
        return bool(self.history)

    def clear(self) -> None:
        """Start a new episode: earlier ticks become padding."""
        self._ticks.clear()
        self._held_command = None
        self._start = None
        self._first = {}

    def observe(self, time: float, values: Mapping[str, Any]) -> None:
        """Record one control tick's capture. Ticks must arrive in capture order."""
        if not self.active:
            return
        if self._ticks and time <= self._ticks[-1].time:
            if time == self._ticks[-1].time:
                return  # the same capture published again
            raise ValueError("Execution record ticks must have increasing capture times.")
        kept = {name: _snapshot(values[name]) for name in self._features if name in values}
        if missing := self._features - kept.keys():
            raise ValueError(f"Observation lacks recorded history features: {sorted(missing)}.")
        if self._start is None:
            self._start, self._first = time, kept
        self._ticks.append(_Tick(time, kept))
        while len(self._ticks) > 1 and self._ticks[1].time < self._ticks[-1].time - self._keep_seconds:
            # A command stays in force even after its observation leaves the window.
            evicted = self._ticks.popleft()
            if evicted.action is not None:
                self._held_command = evicted.action

    def dispatched(self, action: Any) -> None:
        """Attach the action the latest tick dispatched."""
        if OBS_ACTION in self.history and self._ticks and self._ticks[-1].action is None:
            self._ticks[-1].action = _snapshot(action)

    def sample(self, time: float) -> dict[str, tuple[Any, ...]]:
        """Sample the declared history for a request whose observation was captured at ``time``.

        Returns:
            The past values of every declared key, oldest first, and their ``{key}_is_pad``.

        Raises:
            ValueError: If the request's observation was not recorded.
        """
        if not self.active:
            return {}
        times = [tick.time for tick in self._ticks]
        query = bisect_right(times, time) - 1
        if query < 0 or times[query] != time:
            raise ValueError("The request's observation is not in the execution record.")
        history: dict[str, tuple[Any, ...]] = {}
        for key, offsets in self.history.items():
            values, pads = [], []
            for offset in offsets:
                target = time + offset * self.interval
                if key == OBS_ACTION:
                    # The query tick's own command is not yet part of the past.
                    tick = self._nearest(times, query - 1, target)
                    value = self._command(tick) if tick is not None else None
                else:
                    tick = self._nearest(times, query, target)
                    value = self._ticks[tick].values[key] if tick is not None else None
                pads.append(value is None)
                values.append(self._padding(key) if value is None else value)
            history[key], history[f"{key}_is_pad"] = tuple(values), tuple(pads)
        return history

    def _nearest(self, times: list[float], last: int, target: float) -> int | None:
        """The tick at or before ``last`` closest to ``target``; ``None`` before the episode."""
        assert self._start is not None
        if target < self._start - self.interval / 2 or last < 0:
            return None
        right = min(bisect_right(times, target, hi=last + 1), last)
        return min((i for i in (right - 1, right) if 0 <= i <= last), key=lambda i: abs(times[i] - target))

    def _command(self, tick: int) -> Any:
        """The command in effect at ``tick``: the last one dispatched at or before it."""
        return next(
            (self._ticks[i].action for i in range(tick, -1, -1) if self._ticks[i].action is not None),
            self._held_command,
        )

    def _padding(self, key: str) -> Any:
        """A padded slot: the episode's first value, or a padding command."""
        if key != OBS_ACTION:
            return self._first[key]
        if self._pad_action is None:
            raise ValueError("Command history padding needs an action_padding_value.")
        return self._pad_action()


def history_tensor(name: str, value: Any, device: torch.device | str) -> torch.Tensor:
    """A recorded value as a batched tensor, converted like the robot's observations.

    Tensors (recorded by the evaluation loop) are kept; commands keep their shape.
    """
    if isinstance(value, torch.Tensor):
        return value
    if name == OBS_ACTION:
        return torch.from_numpy(value).unsqueeze(0).to(device)
    return prepare_observation_for_inference({name: value.copy()}, torch.device(device))[name]


def apply_history(
    batch: dict[str, Any],
    history: Mapping[str, tuple[Any, ...]],
    to_tensor: Callable[[str, Any], torch.Tensor],
) -> dict[str, Any]:
    """Lay out sampled history the way training batches carry it.

    ``to_tensor(key, value)`` converts one stored value to a batched tensor (``[B, ...]``).
    Each key becomes ``[B, T, ...]`` with ``{key}_is_pad``; an observation window ends
    with the batch's current value.
    """
    for key, values in history.items():
        if key.endswith("_is_pad"):
            continue
        past = [to_tensor(key, value) for value in values]
        pads = list(history[f"{key}_is_pad"])
        if key == OBS_ACTION:
            window = torch.stack(past, dim=1)
        else:
            current = batch[key]
            window = torch.stack([*(v.to(current.device, current.dtype) for v in past), current], dim=1)
            pads.append(False)
        batch[key] = window
        batch[f"{key}_is_pad"] = torch.tensor(pads, device=window.device).expand(window.shape[0], -1)
    return batch
