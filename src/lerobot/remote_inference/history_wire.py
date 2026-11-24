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

"""Wire form of declared chunk history and of the history sampled for one request.

The robot client samples history from its own execution record and sends it with
each request, so a server session never reconstructs past ticks. Both travel in their
in-memory layout (see :mod:`lerobot.inference.history`). Descriptors only advertise
history for deployments that declare it, which keeps the wire schema of
current-observation deployments unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from lerobot.inference import PolicyCapabilities
from lerobot.utils.constants import OBS_ACTION

from .codec import RGBImage
from .protocol import ErrorCode, ProtocolError


def capabilities_to_wire(capabilities: dict[str, Any]) -> dict[str, Any]:
    """Drop the history of a current-observation deployment (``asdict`` input)."""
    if not capabilities["history"]:
        capabilities.pop("history")
    return capabilities


def history_from_wire(value: dict[str, Any] | None) -> dict[str, tuple[int, ...]]:
    """Rebuild a declared history from a descriptor."""
    return {key: tuple(offsets) for key, offsets in (value or {}).items()}


def encode_history(
    history: Mapping[str, tuple[Any, ...]],
    capabilities: PolicyCapabilities,
    encoding: Literal["raw", "jpeg"],
    jpeg_quality: int,
) -> dict[str, Any]:
    """Encode sampled history; RGB values use the observation image encoding."""
    rgb = {feature.name for feature in capabilities.features if feature.kind == "rgb"}
    return {
        key: [RGBImage(value, encoding, jpeg_quality) for value in values] if key in rgb else list(values)
        for key, values in history.items()
    }


def decode_history(value: Any, capabilities: PolicyCapabilities) -> dict[str, tuple[Any, ...]] | None:
    """Validate a request's history against the deployment's declaration.

    Raises:
        ProtocolError: For malformed values or a history that differs from the declaration.
    """
    declared = capabilities.history
    if value is None:
        if declared:
            raise ProtocolError(ErrorCode.INCOMPATIBLE, "This deployment requires sampled history")
        return None
    if not declared:
        raise ProtocolError(ErrorCode.INCOMPATIBLE, "This deployment does not accept history")
    if not isinstance(value, dict):
        raise ProtocolError(ErrorCode.MALFORMED, "Invalid history")
    if set(value) != {name for key in declared for name in (key, f"pad.time.{key}")}:
        raise ProtocolError(ErrorCode.INCOMPATIBLE, "History windows differ from the deployment")
    features = {feature.name: feature for feature in capabilities.features}
    features[OBS_ACTION] = capabilities.action_feature
    history: dict[str, tuple[Any, ...]] = {}
    for key, offsets in declared.items():
        feature, values, pads = features[key], value[key], value[f"pad.time.{key}"]
        if (
            not isinstance(values, list)
            or not isinstance(pads, list)
            or not len(values) == len(pads) == len(offsets)
        ):
            raise ProtocolError(ErrorCode.INCOMPATIBLE, f"History of {key} differs from the deployment")
        if any(type(pad) is not bool for pad in pads):
            raise ProtocolError(ErrorCode.MALFORMED, f"Invalid history padding for {key}")
        for item in values:
            if (
                not isinstance(item, np.ndarray)
                or item.shape != feature.shape
                or item.dtype.name != feature.dtype
            ):
                raise ProtocolError(ErrorCode.INCOMPATIBLE, f"Invalid history for {key}")
            if not np.isfinite(item).all():
                raise ProtocolError(ErrorCode.MALFORMED, f"Non-finite history for {key}")
        history[key], history[f"pad.time.{key}"] = tuple(values), tuple(pads)
    return history
