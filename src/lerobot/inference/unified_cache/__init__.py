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

"""One prefix per frame, shared by a policy's action head and its text consumers.

See ``README.md`` in this directory for the module map, and
``docs/source/unified_cache.mdx`` for what it saves and what it costs.
"""

from .adapter import (
    UnifiedCacheAdapter,
    check_adapter,
    make_unified_cache_adapter,
    register_unified_cache_adapter,
)
from .modeling_unified_cache import UnifiedCachePolicy
from .text_decode import TextRequest
from .worker import UnifiedCacheStats, UnifiedCacheWorker

# Deliberately narrow: what you need to use the wrapper (`UnifiedCachePolicy`), to hold a request
# (`TextRequest`), to read what the schedule did (`UnifiedCacheStats`), to drive it yourself
# (`UnifiedCacheWorker`) and to support another policy (`UnifiedCacheAdapter`, `check_adapter`,
# `make_unified_cache_adapter`, `register_unified_cache_adapter`). The prefix store and the decode
# step are implementation and stay importable from their own modules rather than becoming API this
# has to keep.
__all__ = [
    "TextRequest",
    "UnifiedCacheAdapter",
    "UnifiedCachePolicy",
    "UnifiedCacheStats",
    "UnifiedCacheWorker",
    "check_adapter",
    "make_unified_cache_adapter",
    "register_unified_cache_adapter",
]
