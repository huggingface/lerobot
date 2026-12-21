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

"""Translate the architecture in a Runway checkpoint into Transformers subconfigs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lerobot.utils.import_utils import _transformers_available, require_package

if TYPE_CHECKING or _transformers_available:
    import transformers


def transformers_config(config: dict) -> transformers.PraxisConfig:
    require_package("transformers", extra="praxis")
    if not hasattr(transformers, "PraxisConfig"):
        raise ImportError(
            "Praxis requires Transformers with Praxis support (huggingface/transformers#52152)."
        )
    backbone = config["backbone"]
    attention, moe = backbone["attention"], backbone["moe"]
    encoder, decoder = backbone["encoder"], backbone["decoder"]
    expert = config["action_expert"]
    video = {
        "hidden_size": backbone["dim"],
        "intermediate_size": backbone["dense_ffn_hidden"],
        "num_attention_heads": attention["num_heads"],
        "num_key_value_heads": attention["num_kv_heads"],
        "head_dim": attention["head_dim"],
        "num_registers": backbone["num_registers"],
        "timestep_embedding_size": backbone["timestep_dim"],
        "num_local_experts": moe["num_routed_experts"],
        "num_experts_per_tok": moe["top_k_routed"],
        "moe_intermediate_size": moe["expert_hidden"],
        "routed_scaling_factor": moe["routed_scaling_factor"],
        "text_hidden_size": encoder["input_projections"]["TextEncodingTensor"]["c_in"],
        "latent_channels": decoder["input_projections"]["VideoTensor"]["c_in"],
        "patch_size": decoder["unpatch_factor"][-1],
    }
    return transformers.PraxisConfig(
        latents_per_chunk=config["chunking"]["latents_per_chunk"],
        encoder_config=dict(
            **video,
            num_hidden_layers=encoder["depth"],
            first_k_dense_replace=len(encoder["dense_blocks"]),
            tap_layers=encoder["tap_blocks"],
        ),
        decoder_config=dict(
            **video,
            num_hidden_layers=decoder["depth"],
            first_k_dense_replace=len(decoder["dense_blocks"]),
            tap_layers=[],
        ),
        action_expert_config={
            "hidden_size": expert["dim"],
            "intermediate_size": 4 * expert["dim"],
            "encoder_hidden_size": expert["trunk_dim"],
            "num_hidden_layers": expert["num_layers"],
            "num_attention_heads": expert["num_heads"],
            "num_key_value_heads": expert["num_heads"],
            "head_dim": expert["head_dim"],
            "num_future_tokens": expert["num_future_per_chunk"],
            "max_chunks": expert["max_chunks"],
            "action_size": expert["action_patch_dim"],
            "proprio_size": expert["proprio_patch_dim"],
        },
    )
