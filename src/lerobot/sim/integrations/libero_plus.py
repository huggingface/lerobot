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

"""LIBERO-plus integration: reuses the LIBERO env, observation mapping, scene and sim settings."""

from collections.abc import Callable
from typing import Any

from .libero import canonical_observation, env_fns as _env_fns, scene_meshes, scene_poses, sim_settings

__all__ = ["canonical_observation", "env_fns", "scene_meshes", "scene_poses", "sim_settings"]


def env_fns(**kwargs: Any) -> dict[str, dict[int, list[Callable[[], Any]]]]:
    """Return LIBERO-plus env factories; takes the same arguments as LIBERO's `env_fns`."""
    return _env_fns(**{**kwargs, "is_libero_plus": True})
