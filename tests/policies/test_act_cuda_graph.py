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

import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.utils import require_cuda


@require_cuda
def test_act_inference_can_be_captured_in_a_cuda_graph():
    """ACT inference must not copy CPU tensors to the GPU, so the forward can be captured and replayed."""
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        pretrained_backbone_weights=None,
        device="cuda",
    )
    policy = ACTPolicy(config).to("cuda").eval()
    batch = {
        OBS_STATE: torch.randn(1, 6, device="cuda"),
        "observation.images.front": torch.rand(1, 3, 96, 96, device="cuda"),
    }

    with torch.inference_mode():
        expected = policy.predict_action_chunk(batch)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            policy.predict_action_chunk(batch)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = policy.predict_action_chunk(batch)
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()

    torch.testing.assert_close(captured, expected)
