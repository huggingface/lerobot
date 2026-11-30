"""Translate one LeRobot rollout's camera observations to native MotuBrain RGB."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from torch import Tensor

CAPTURE_KEY = "motubrain_capture"


def _video(value: Tensor | np.ndarray) -> tuple[np.ndarray, bool]:
    """Return THWC uint8 and whether the caller supplied an explicit time axis."""
    if isinstance(value, Tensor):
        if value.ndim not in (4, 5) or value.shape[0] != 1 or value.shape[-3] != 3:
            raise ValueError("Expected a single environment with RGB [1,3,H,W] or [1,T,3,H,W]")
        temporal = value.ndim == 5
        value = value.detach().reshape(-1, *value.shape[-3:]).permute(0, 2, 3, 1)
        if value.is_floating_point():
            value = value.float()
        value = value.cpu().numpy()
    else:
        value = np.asarray(value)
        if value.ndim not in (3, 4) or value.shape[-1] != 3:
            raise ValueError("Expected an RGB capture [H,W,3] or [T,H,W,3]")
        temporal = value.ndim == 4
        if not temporal:
            value = value[None]
    if not value.size:
        raise ValueError("Empty camera observation")
    if np.issubdtype(value.dtype, np.floating):
        if not (value.min() >= 0 and value.max() <= 1):
            raise ValueError("Floating point LeRobot images must be in [0,1]")
        value = np.rint(value * 255).astype(np.uint8)
    elif value.dtype != np.uint8:
        raise TypeError("RGB must be uint8 or floating point in [0,1]")
    return value, temporal


@dataclass(frozen=True)
class _Capture:
    # A snapshot owns its pixel buffers, even after the next camera tick or reset.
    frames: tuple[dict[str, np.ndarray], ...]

    def images(self) -> dict[str, np.ndarray]:
        return {name: np.stack([frame[name] for frame in self.frames]) for name in self.frames[0]}


class ObservationBuffer:
    """Keep the first visual sample and the contiguous tail required by sparse visual Memory."""

    def __init__(
        self,
        camera_keys: dict[str, str],
        *,
        num_frames: int,
        frame_stride: int,
        video_action_freq: int,
        memory_frame_stride: int | None = None,
    ):
        if not camera_keys or num_frames < 0 or frame_stride < 1 or video_action_freq < 1:
            raise ValueError("Expected cameras, nonnegative history length and positive capture strides")
        if memory_frame_stride is not None and (
            type(memory_frame_stride) is not int or memory_frame_stride < 1
        ):
            raise ValueError("memory_frame_stride must be a positive episode-frame interval")
        self.camera_keys = dict(camera_keys)
        self.enabled = num_frames > 0
        self._interval = video_action_freq
        stride = memory_frame_stride or frame_stride * video_action_freq
        self._offsets = range(-num_frames * stride, 0, stride)
        self._recent: deque[tuple[int, dict[str, np.ndarray]]] = deque(maxlen=1 - self._offsets.start)
        self.reset()

    def reset(self) -> None:
        self._recent.clear()
        self._anchor: dict[str, np.ndarray] | None = None
        self._tick = -1

    def _views(self, batch: Mapping) -> tuple[dict[str, np.ndarray], bool]:
        views = {}
        layouts = set()
        for name, key in self.camera_keys.items():
            video, temporal = _video(batch[key])
            views[name] = video
            layouts.add((len(video), temporal))
        if len(layouts) != 1:
            raise ValueError("All cameras must contain the same number of aligned capture times")
        return views, layouts.pop()[1]

    def capture(self, batch: Mapping) -> dict:
        """Capture one control tick, or a block of new frames already at the visual cadence."""
        if CAPTURE_KEY in batch or not self.enabled:
            return {CAPTURE_KEY: batch[CAPTURE_KEY]} if CAPTURE_KEY in batch else {}
        views, temporal = self._views(batch)
        if "history_cameras" in batch:
            past = batch["history_cameras"]
            if not isinstance(past, Mapping) or past.keys() != self.camera_keys.keys():
                raise ValueError("history_cameras must contain every named model camera")
            count = 1 + len(self._offsets)
            clips = {name: _video(past[name])[0] for name in views}
            for name, video in views.items():
                if len(video) != 1 or clips[name].shape != (count, *video.shape[1:]):
                    raise ValueError(
                        f"Camera {name!r} requires {count} aligned history frames and one current image"
                    )
            frames = [{name: clip[i].copy() for name, clip in clips.items()} for i in range(count)]
            frames.append({name: video[0].copy() for name, video in views.items()})
            return {CAPTURE_KEY: _Capture(tuple(frames))}
        for index in range(len(next(iter(views.values())))):
            current = {name: video[index].copy() for name, video in views.items()}
            self._tick += self._interval if temporal and self._anchor is not None else 1
            if self._anchor is None:
                self._anchor = current
            self._recent.append((self._tick, current))

        # Offsets are relative to this request, including requests between visual grid points.
        assert self._anchor is not None
        history = []
        for offset in self._offsets:
            target = self._tick + offset
            history.append(
                next((frame for tick, frame in reversed(self._recent) if tick <= target), self._anchor)
            )
        frames = (self._anchor, *history, self._recent[-1][1])
        return {CAPTURE_KEY: _Capture(frames)}

    def images(self, batch: Mapping, *, require_capture: bool = False) -> dict[str, np.ndarray]:
        """Resolve a captured snapshot, a direct visual chunk, or a plain single-frame batch."""
        if CAPTURE_KEY in batch:
            return batch[CAPTURE_KEY].images()
        if not self.enabled:
            views, temporal = self._views(batch)
            return views if temporal else {name: video[0] for name, video in views.items()}
        if require_capture and "history_cameras" not in batch:
            value = batch[next(iter(self.camera_keys.values()))]
            if value.ndim != (5 if isinstance(value, Tensor) else 4):
                raise ValueError(
                    "Chunk inference with visual Memory requires capture_observation() on each control tick "
                    "or an aligned sequence of new visual frames for every camera"
                )
        return self.capture(batch)[CAPTURE_KEY].images()
