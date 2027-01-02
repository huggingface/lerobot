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

"""The rollout health logs of an inference engine."""

from lerobot.inference import InferenceEngine
from lerobot.utils.rollout_status import RolloutStatusReporter as _RolloutStatusReporter


class RolloutStatusReporter(_RolloutStatusReporter):
    """`lerobot.utils.rollout_status.RolloutStatusReporter` for the latency of an engine."""

    def __init__(self, engine: InferenceEngine, interval_s: float, device: str | None) -> None:
        super().__init__(engine.latency, interval_s, device)
