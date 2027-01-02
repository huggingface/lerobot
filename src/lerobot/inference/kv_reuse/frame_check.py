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

"""Per-camera "did this image change?" decision, cheapest check first.

Two checks, in order:

1. **Exact match** of the image buffer, with ``torch.equal`` so the comparison stays on the
   accelerator. A match means the camera is unchanged, exactly, and its cached vision tokens are
   reusable with no approximation.
2. **Noise check** (``"strict"`` only): per ``patch`` x ``patch`` block, the mean absolute
   difference in uint8 levels. The camera counts as unchanged only if **every** block is within
   ``tau``.

All deltas are in uint8 levels, and ``level_scale`` converts the caller's image space into them:
``255`` for floats in ``[0, 1]``, ``127.5`` for floats in ``[-1, 1]``. uint8 input is already in
levels and ignores the scale. The unit matters because ``tau`` is a property of the camera, not of
the model: the same physical change has to produce the same decision whichever normalisation the
policy happens to use.
"""

from __future__ import annotations

from enum import Enum

import torch
import torch.nn.functional as F  # noqa: N812

UINT8_LEVEL_SCALE = 255.0
"""``level_scale`` for float images in ``[0, 1]``. Policies normalising to ``[-1, 1]`` use ``127.5``."""


class CameraDecision(Enum):
    """Why a camera was considered unchanged, or that it changed."""

    EXACT = "exact"
    """Byte-identical to the frame the cached features were computed from."""

    STRICT = "strict"
    """Every patch within the noise threshold, but not byte-identical."""

    CHANGED = "changed"
    """Not reusable."""


def _to_levels(img: torch.Tensor, level_scale: float) -> torch.Tensor:
    """Convert an image to float32 in uint8 levels.

    uint8 is widened *before* any subtraction, because ``|0 - 255|`` in uint8 wraps to ``1``. It
    is also already in levels, so it ignores ``level_scale``: the scale describes a float
    encoding, and a uint8 image does not have one.

    Args:
        img (`torch.Tensor`):
            Image of any shape, uint8 or float.
        level_scale (`float`):
            Multiplier taking the float encoding into uint8 levels.

    Returns:
        `torch.Tensor`: A float32 tensor of the same shape. For a ``[-1, 1]`` input this is offset (``-1``
        maps to ``-127.5``, not ``0``), which does not matter: only differences are read from it.
    """
    if img.dtype == torch.uint8:
        return img.to(torch.float32)
    return img.to(torch.float32) * level_scale


def patch_delta(
    prev: torch.Tensor,
    cur: torch.Tensor,
    patch: int,
    level_scale: float = UINT8_LEVEL_SCALE,
) -> torch.Tensor:
    """Compute the mean absolute difference per patch, in uint8 levels.

    Args:
        prev (`torch.Tensor`):
            Reference image, ``(C, H, W)``, uint8 or float scaled by ``level_scale``.
        cur (`torch.Tensor`):
            Current image, same shape and dtype as ``prev``.
        patch (`int`):
            Side of the pooling window, in pixels.
        level_scale (`float`, *optional*, defaults to 255.0):
            Multiplier taking the float encoding into uint8 levels.

    Returns:
        `torch.Tensor`: A ``(ceil(H / patch), ceil(W / patch))`` float32 tensor. ``ceil_mode=True`` keeps a
        ragged edge strip, when ``H`` or ``W`` is not a multiple of ``patch``, in its own partial patch rather
        than dropping those pixels: a change there still has to be detected.

    Note:
        The statistic is a patch *mean*, so it shrinks with patch area (as
        ``1 / sqrt(patch ** 2 * C)`` for independent noise). A threshold fitted per pixel is
        therefore far too loose for this gate; fit it on this function's output.
    """
    diff = (_to_levels(prev, level_scale) - _to_levels(cur, level_scale)).abs()
    diff = diff.mean(dim=0, keepdim=True)  # average over channels -> (1, H, W)
    pooled = F.avg_pool2d(
        diff.unsqueeze(0), kernel_size=patch, stride=patch, ceil_mode=True, count_include_pad=False
    )
    return pooled[0, 0]


def check_camera(
    prev_img: torch.Tensor | None,
    cur_img: torch.Tensor,
    mode: str,
    tau: float,
    patch: int,
    *,
    level_scale: float = UINT8_LEVEL_SCALE,
) -> tuple[CameraDecision, torch.Tensor | None]:
    """Decide whether one camera's image is reusable.

    Args:
        prev_img (`torch.Tensor | None`):
            The frame the cached vision tokens were computed from, ``(C, H, W)``, or ``None`` when nothing is
            cached for this camera.
        cur_img (`torch.Tensor`):
            This call's frame, ``(C, H, W)``.
        mode (`str`):
            A [`~lerobot.inference.kv_reuse.configuration_kv_reuse.KVReuseMode`].
        tau (`float`):
            Threshold in uint8 levels. Only read in ``"strict"`` mode.
        patch (`int`):
            Side of the pooling window, in pixels.
        level_scale (`float`, *optional*, defaults to 255.0):
            Multiplier taking ``cur_img``'s encoding into uint8 levels.

    Returns:
        `tuple[CameraDecision, torch.Tensor | None]`: ``(decision, delta_map)``, where ``delta_map`` is
        [`patch_delta`]'s output, or ``None`` when it was not computed. An exact hit therefore stays
        cheap, and a caller that wants to report how far a camera moved gets the map it already paid for.

    Note:
        A resolution or camera-set change is a change, never a shape-mismatched reuse:
        ``torch.equal`` is ``False`` for mismatched shapes, and the patch delta is only reached
        once the shapes are known equal.
    """
    if mode == "off" or prev_img is None:
        return CameraDecision.CHANGED, None

    if torch.equal(prev_img, cur_img):
        return CameraDecision.EXACT, None

    if mode == "exact":
        # Exact-match-only by definition: STRICT must never be produced here.
        return CameraDecision.CHANGED, None

    if prev_img.shape != cur_img.shape:
        return CameraDecision.CHANGED, None

    delta = patch_delta(prev_img, cur_img, patch, level_scale)
    if delta.numel() > 0 and float(delta.max()) <= tau:
        return CameraDecision.STRICT, delta
    return CameraDecision.CHANGED, delta


__all__ = ["UINT8_LEVEL_SCALE", "CameraDecision", "check_camera", "patch_delta"]
