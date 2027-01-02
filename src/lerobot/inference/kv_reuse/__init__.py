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

"""Inter-frame KV cache reuse for vision-language-action policies.

See ``README.md`` in this directory for what is reused, what it costs, and how to pick a
threshold for a camera.
"""

from .adapter import KVReuseAdapter, Observation, register_kv_reuse_adapter
from .configuration_kv_reuse import KVReuseConfig, KVReuseMode
from .frame_check import patch_delta
from .modeling_kv_reuse import KVReusePolicy, KVReuseStats
from .planner import ReuseLevel

# Deliberately narrow: what you need to use the wrapper (`KVReusePolicy`, `KVReuseConfig`,
# `KVReuseMode`), to read what it did (`KVReuseStats`, `ReuseLevel`), to write an adapter
# (`KVReuseAdapter`, `Observation`, `register_kv_reuse_adapter`) and to calibrate a threshold
# (`patch_delta`). The cache, the planner and the frame check are implementation and stay
# importable from their own modules rather than becoming API this has to keep.
__all__ = [
    "KVReuseAdapter",
    "KVReuseConfig",
    "KVReuseMode",
    "KVReusePolicy",
    "KVReuseStats",
    "Observation",
    "ReuseLevel",
    "patch_delta",
    "register_kv_reuse_adapter",
]
