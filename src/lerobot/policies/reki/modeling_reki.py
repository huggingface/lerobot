# Copyright 2026 Kyutai and The HuggingFace Inc. team. All rights reserved.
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

"""REKI policy implementation: Qwen3.5 VLM + DiT action expert with register memory."""

from __future__ import annotations

import builtins
import logging
import random
from collections import deque
from copy import copy
from pathlib import Path
from typing import Any, ClassVar, TypeVar, Unpack, cast

import torch
import torch.nn.functional as F  # noqa: N812
from safetensors.torch import load_file
from torch import Tensor, nn

from lerobot.configs import FeatureType, PreTrainedConfig
from lerobot.optim import OptimizerParams
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS, OBS_STATE
from lerobot.utils.device_utils import resolve_safetensors_device
from lerobot.utils.feature_spec import FeatureSpec
from lerobot.utils.import_utils import require_package

from ..checkpoint import SafetensorsCheckpoint
from ..chunk import ChunkPolicySpec
from ..common.flow_matching import sample_beta, sample_noise
from ..common.vla_utils import create_sinusoidal_pos_embedding
from ..pretrained import ActionSelectKwargs, PreTrainedPolicy, _missing_keys
from ..utils import log_model_loading_keys
from .configuration_reki import (
    CAMERA_ROLE_TOKEN_IDS,
    RekiConfig,
    apply_legacy_reki_inference_spec,
)
from .processor_reki import (
    REKI_FRAME_POS,
    REKI_GROUP_INDEX,
    REKI_IMAGE_GRIDS,
    REKI_IMAGES_PER_SEG,
    REKI_K_EFF,
    REKI_MM_TOKEN_TYPE_IDS,
    REKI_PIXEL_VALUES,
    REKI_SEQ_LENS,
)
from .qwen3_5_with_expert import CrossAttnCache, Qwen3_5VLMWithExpert, RegisterCache

T = TypeVar("T", bound="RekiPolicy")
logger = logging.getLogger(__name__)

ACTION_IS_PAD = "action_is_pad"
STATE_MLP_PREFIX = "model.vlm_with_expert.state_mlps."
PROPRIO_KEY_PREFIXES: tuple[str, ...] = (
    STATE_MLP_PREFIX,
    "model.state_adaln_proj.",
)
TIED_EMBED_KEY = "model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight"
TIED_LM_HEAD_KEY = "model.vlm_with_expert.vlm.lm_head.weight"
CA_SOURCE_BUCKET = 256


def _proj_fp32(module: nn.Linear, x: Tensor) -> Tensor:
    """Evaluate a flow-matching `nn.Linear` projection in `float32`."""
    bias = None if module.bias is None else module.bias.float()
    return F.linear(x.float(), module.weight.float(), bias)


def _prepend_registers(
    action_emb: Tensor,
    adarms_cond: Tensor,
    reg_bank: Tensor,
    cs_action: Tensor,
    n_draws: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Prepend `R` shared register rows per owner block `[R registers || draw_0 .. draw_{k-1}]`."""
    device = action_emb.device
    n_reg, hidden = reg_bank.shape
    act_own = cs_action.long().view(-1, n_draws).sum(dim=1)
    n_owners = act_own.shape[0]
    cs_e = act_own + n_reg
    cu_e = torch.zeros(n_owners + 1, dtype=torch.long, device=device)
    cu_e[1:] = cs_e.cumsum(0)
    n_prime = int(cu_e[-1].item())
    register_idx = cu_e[:-1].repeat_interleave(n_reg) + torch.arange(n_reg, device=device).repeat(n_owners)
    is_register = torch.zeros(n_prime, dtype=torch.bool, device=device)
    is_register[register_idx] = True
    action_row_idx = (~is_register).nonzero(as_tuple=True)[0]

    suffix = action_emb.new_zeros((n_prime, hidden))
    suffix[register_idx] = (
        reg_bank.to(suffix.dtype).unsqueeze(0).expand(n_owners, n_reg, hidden).reshape(-1, hidden)
    )
    suffix[action_row_idx] = action_emb
    adarms = adarms_cond.new_zeros((n_prime, hidden))
    adarms[action_row_idx] = adarms_cond
    return suffix, adarms, cs_e.to(cs_action.dtype), is_register, action_row_idx


def build_register_memory_indices(
    cs_expert: Tensor,
    frame_pos_own: Tensor,
    group_own: Tensor,
    n_reg: int,
    n_draws: int,
) -> tuple[Tensor, Tensor]:
    """Compute flat KV gather indices and per-block register row counts for causal memory SA."""
    device = cs_expert.device
    fp = frame_pos_own.to(device=device, dtype=torch.long)
    gi = group_own.to(device=device, dtype=torch.long)
    n_owners = fp.shape[0]
    n_blocks = cs_expert.shape[0]
    cs_long = cs_expert.long()
    cu_e = torch.zeros(n_blocks + 1, dtype=torch.long, device=device)
    cu_e[1:] = cs_long.cumsum(0)
    o_idx = torch.arange(n_owners, device=device)
    start_own = o_idx - fp
    if not bool((start_own >= 0).all()) or not bool((gi[start_own.clamp(min=0)] == gi).all()):
        raise ValueError(
            "Register memory requires consecutive, ascending-frame segments within each sample group."
        )
    counts_own = fp + 1
    counts_blk = counts_own.repeat_interleave(n_draws)
    total = int(counts_blk.sum().item())
    cu_cnt = torch.zeros(n_blocks + 1, dtype=torch.long, device=device)
    cu_cnt[1:] = counts_blk.cumsum(0)
    blk = torch.repeat_interleave(torch.arange(n_blocks, device=device), counts_blk)
    slot = torch.arange(total, device=device) - cu_cnt[blk]
    src_own = start_own[blk // n_draws] + slot
    src_blk = src_own * n_draws + (blk % n_draws)
    reg_rows = cu_e[src_blk].unsqueeze(1) + torch.arange(n_reg, device=device).unsqueeze(0)
    return reg_rows.reshape(-1), (counts_blk * n_reg).to(torch.int32)


def _decayable_param_ids(module: nn.Module) -> set[int]:
    """Return `id(p)` of linear, convolutional, and multi-head attention weight matrices."""
    decay: set[int] = set()
    for sub in module.modules():
        if isinstance(sub, (nn.Linear, nn.modules.conv._ConvNd)):
            decay.add(id(sub.weight))
        elif isinstance(sub, nn.MultiheadAttention):
            for attr in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"):
                param = getattr(sub, attr, None)
                if param is not None:
                    decay.add(id(param))
    return decay


def _discover_checkpoint_state_banks(checkpoint: SafetensorsCheckpoint) -> dict[str, int]:
    """Extract `{embodiment_name: state_dim}` from a checkpoint's safetensors shape header."""
    banks: dict[str, int] = {}
    suffix = ".0.weight"
    for key, shape in checkpoint.shapes().items():
        if key.startswith(STATE_MLP_PREFIX) and key.endswith(suffix) and len(shape) == 2:
            emb_name = key[len(STATE_MLP_PREFIX) : -len(suffix)]
            banks[emb_name] = int(shape[1])
    return banks


class RekiFlowModel(nn.Module):
    """Core REKI flow-matching model wrapping `Qwen3_5VLMWithExpert` and fp32 flow/proprio heads."""

    def __init__(self, config: RekiConfig, *, load_vlm_weights: bool = True) -> None:
        super().__init__()
        self.config = config
        self.dtype = config.dtype if config.dtype is not None else torch.bfloat16
        self.ca_source_bucket = CA_SOURCE_BUCKET

        self.vlm_with_expert = Qwen3_5VLMWithExpert.build(
            model_id=config.vlm_model_id,
            vlm_revision=config.vlm_revision,
            vlm_config_dict=config.vlm_config,
            dtype=self.dtype,
            action_expert_hidden_size=config.action_expert_hidden_size,
            action_expert_intermediate_size=config.action_expert_intermediate_size,
            action_expert_num_layers=config.action_expert_num_layers,
            action_expert_num_heads=config.action_expert_num_heads,
            train_vision_blocks=config.train_vision_blocks,
            train_expert_only=config.train_expert_only,
            adarms_cond_dim=config.action_expert_hidden_size,
            action_expert_num_registers=config.action_expert_num_registers,
            load_vlm_weights=load_vlm_weights,
        )
        self.vlm_with_expert.gradient_checkpointing = config.gradient_checkpointing

        width = config.action_expert_hidden_size
        self.action_in_proj = nn.Linear(config.max_action_dim, width)
        self.action_out_proj = nn.Linear(width, config.max_action_dim)
        self.time_mlp_in = nn.Linear(width, width)
        self.time_mlp_out = nn.Linear(width, width)

        self.state_adaln_proj: nn.Linear | None = None
        if config.state_encoding == "adaln" and config.state_mlp_embodiments:
            self.vlm_with_expert.init_state_mlps(config.state_mlp_embodiments, hidden=width)
            proj = nn.Linear(width, width)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.state_adaln_proj = proj

        if config.device is not None:
            self.to(device=config.device, dtype=self.dtype)
        else:
            self.to(dtype=self.dtype)
        self.keep_flow_heads_fp32()

    def keep_flow_heads_fp32(self) -> None:
        """Keep the flow-matching action/time/proprio linear projections in `float32`."""
        self.action_in_proj.to(dtype=torch.float32)
        self.action_out_proj.to(dtype=torch.float32)
        self.time_mlp_in.to(dtype=torch.float32)
        self.time_mlp_out.to(dtype=torch.float32)
        if self.state_adaln_proj is not None:
            self.state_adaln_proj.to(dtype=torch.float32)

    def sample_flow_noise(self, shape: tuple[int, ...] | torch.Size, device: torch.device) -> Tensor:
        """Draw standard-normal `float32` flow noise."""
        return sample_noise(shape, device, dtype=torch.float32)

    def sample_flow_time(self, bsize: int, device: torch.device) -> Tensor:
        """Draw Beta-distributed flow times `tau ~ Beta(alpha, beta) * scale + offset`."""
        raw = sample_beta(
            self.config.time_sampling_beta_alpha,
            self.config.time_sampling_beta_beta,
            bsize,
            device,
        )
        time = raw * self.config.time_sampling_scale + self.config.time_sampling_offset
        return time.to(dtype=torch.float32, device=device)

    def _time_sinusoid(self, timestep: Tensor) -> Tensor:
        """Compute sinusoidal positional embeddings for flow timesteps."""
        return create_sinusoidal_pos_embedding(
            timestep.float(),
            self.config.action_expert_hidden_size,
            min_period=self.config.time_embedding_min_period,
            max_period=self.config.time_embedding_max_period,
            device=timestep.device,
        ).float()

    def _time_mlp(self, time_emb: Tensor) -> Tensor:
        """Run the two-layer SiLU time MLP in `float32`."""
        hidden = F.silu(_proj_fp32(self.time_mlp_in, time_emb))
        return F.silu(_proj_fp32(self.time_mlp_out, hidden))

    def _state_adaln_cond(self, embodiments: list[str | None], states: list[Tensor | None]) -> Tensor:
        """Project per-segment proprioception into the `float32` AdaLN conditioning space."""
        assert self.state_adaln_proj is not None and self.vlm_with_expert.state_mlps is not None
        state_mlps = self.vlm_with_expert.state_mlps
        bank_hidden = self.state_adaln_proj.in_features
        device = self.state_adaln_proj.weight.device
        pooled: list[Tensor] = []
        for emb, st in zip(embodiments, states, strict=True):
            if emb is None or st is None:
                pooled.append(torch.zeros(bank_hidden, dtype=torch.float32, device=device))
                continue
            mlp = state_mlps[emb]
            mlp_dtype = next(mlp.parameters()).dtype
            pooled.append(mlp(st.to(device=device, dtype=mlp_dtype).reshape(-1)).float())
        stacked = torch.stack(pooled, dim=0)
        with torch.autocast(device_type=stacked.device.type, enabled=False):
            return _proj_fp32(self.state_adaln_proj, stacked)

    def embed_actions(
        self,
        noisy_actions: Tensor,
        timestep: Tensor,
        cs_per_sample: Tensor,
        state_cond: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Project noisy actions and `(tau, state)` conditioning into the expert dtype."""
        time_emb = self._time_sinusoid(timestep)
        with torch.autocast(device_type=noisy_actions.device.type, enabled=False):
            action_emb = _proj_fp32(self.action_in_proj, noisy_actions.float())
            time_emb = self._time_mlp(time_emb)
        if state_cond is not None:
            time_emb = time_emb + state_cond.to(time_emb.dtype)
        time_emb = time_emb.repeat_interleave(cs_per_sample, dim=0)
        expert_dtype = self._expert_dtype
        return action_emb.to(expert_dtype), time_emb.to(expert_dtype)

    @property
    def _expert_dtype(self) -> torch.dtype:
        """Current compute dtype of the action expert (tracks `.to(dtype)` calls dynamically)."""
        return self.vlm_with_expert.action_expert.registers.dtype

    def forward(
        self,
        prefix_embeds: Tensor,
        seq_lens: Tensor,
        *,
        actions: Tensor,
        robot_indices: Tensor,
        cs_per_sample: Tensor,
        expert_state: tuple[list[str | None], list[Tensor | None]] | None,
        group_index: Tensor,
        frame_pos: Tensor,
        action_dim_mask: Tensor,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> Tensor:
        """Compute element-wise flow-matching MSE `[N_action_rows, max_action_dim]`."""
        fwd = self.vlm_with_expert.fwd
        n_blocks = int(cs_per_sample.shape[0])

        sampled_noise = (
            noise.to(device=actions.device, dtype=torch.float32)
            if noise is not None
            else self.sample_flow_noise(actions.shape, actions.device)
        )
        sampled_noise = sampled_noise * action_dim_mask.to(sampled_noise.dtype)

        sampled_time = (
            time.to(device=actions.device, dtype=torch.float32)
            if time is not None
            else self.sample_flow_time(n_blocks, actions.device)
        )
        time_expanded = sampled_time.repeat_interleave(cs_per_sample)[:, None]
        x_t = time_expanded * sampled_noise + (1.0 - time_expanded) * actions
        u_t = sampled_noise - actions

        state_cond: Tensor | None = None
        if self.config.state_encoding == "adaln" and self.state_adaln_proj is not None:
            assert expert_state is not None
            cond_owner = self._state_adaln_cond(*expert_state)
            n_draws = n_blocks // cond_owner.shape[0]
            state_cond = cond_owner.repeat_interleave(n_draws, dim=0) if n_draws > 1 else cond_owner

        suffix_embeds, adarms_cond = self.embed_actions(x_t, sampled_time, cs_per_sample, state_cond)
        reg = self.vlm_with_expert.action_expert.registers
        n_draws_reg = cs_per_sample.shape[0] // robot_indices.shape[0]
        suffix_embeds, adarms_cond, cs_expert, expert_is_register, expert_action_row_idx = _prepend_registers(
            suffix_embeds, adarms_cond, reg, cs_per_sample, n_draws_reg
        )

        fwd.cs_per_sample = cs_expert
        fwd.expert_is_register = expert_is_register

        gi_own = group_index.to(robot_indices.device)[robot_indices]
        fp_own = frame_pos.to(robot_indices.device)[robot_indices]
        n_draws_mem = cs_expert.shape[0] // robot_indices.shape[0]
        reg_flat_idx, reg_counts = build_register_memory_indices(
            cs_expert, fp_own, gi_own, self.config.action_expert_num_registers, n_draws_mem
        )
        fwd.reg_kv_flat_idx = reg_flat_idx
        fwd.reg_kv_counts = reg_counts
        fwd.expert_frame_pos = fp_own

        (_, suffix_out), _ = self.vlm_with_expert.forward(
            inputs_embeds=(prefix_embeds, suffix_embeds),
            seq_lens=seq_lens,
            adarms_cond=adarms_cond,
            robot_indices=robot_indices,
        )
        assert suffix_out is not None
        action_out = suffix_out[expert_action_row_idx]
        with torch.autocast(device_type=action_out.device.type, enabled=False):
            v_t = _proj_fp32(self.action_out_proj, action_out)
        return F.mse_loss(u_t.float(), v_t, reduction="none")

    def _prefill_single(self, vision_inputs: list[dict[str, Any]], tokens_2d: Tensor) -> CrossAttnCache:
        """Run single-sample VLM prefill and populate `CrossAttnCache`."""
        prefix_embs = self.vlm_with_expert.embed_vlm_inputs(
            input_ids=tokens_2d, vision_inputs=vision_inputs, seq_lens=None
        )
        seq_lens_inf = torch.tensor([prefix_embs.shape[1]], device=prefix_embs.device, dtype=torch.int32)
        (vlm_out, _), cross_attn_cache = self.vlm_with_expert.forward(
            inputs_embeds=(prefix_embs, None),
            seq_lens=seq_lens_inf,
            prefill_only=True,
        )
        assert cross_attn_cache is not None and self.vlm_with_expert.fwd.position_ids is not None
        cross_attn_cache.vlm_out = vlm_out.detach()
        cross_attn_cache.vlm_position_ids = self.vlm_with_expert.fwd.position_ids[:, 0, :].detach().clone()
        return cross_attn_cache

    @staticmethod
    def _zero_pad_dims(x: Tensor, action_dim: int) -> Tensor:
        out = x.clone()
        out[..., action_dim:] = 0.0
        return out

    def _action_embs(self, x_t: Tensor) -> Tensor:
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            proj = _proj_fp32(self.action_in_proj, x_t.reshape(-1, x_t.shape[-1]).float())
        return proj.to(self._expert_dtype)

    def _velocity(self, expert_out: Tensor, batch_size: int, horizon: int) -> Tensor:
        tail = expert_out[-batch_size * horizon :]
        with torch.autocast(device_type=tail.device.type, enabled=False):
            return _proj_fp32(self.action_out_proj, tail).reshape(batch_size, horizon, -1)

    def _step_modulations(self, num_steps: int, state_cond: Tensor | None) -> tuple[Tensor, Tensor]:
        device = self.time_mlp_in.weight.device
        dt = -1.0 / num_steps
        times = 1.0 + torch.arange(num_steps, dtype=torch.float64, device=device) * dt
        with torch.autocast(device_type=device.type, enabled=False):
            cond = self._time_mlp(self._time_sinusoid(times.float()))
        if state_cond is not None:
            cond = cond + state_cond.to(cond.dtype)
        mods = self.vlm_with_expert.expert_modulations(cond.to(self._expert_dtype))
        return mods, torch.full((), dt, dtype=torch.float32, device=device)

    def _expert_first_step(
        self,
        noise_1: Tensor,
        cross_attn_cache: CrossAttnCache,
        register_cache: RegisterCache,
        mod: Tensor,
        dt: Tensor,
        action_dim: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        vwe = self.vlm_with_expert
        horizon = noise_1.shape[1]
        vwe.register_prepare(cross_attn_cache, register_cache, horizon)
        x_t = self._zero_pad_dims(noise_1.float(), action_dim)
        out, cur_k, cur_v, mem_kv = vwe.denoise_first_step_register(
            self._action_embs(x_t),
            cross_attn_cache,
            vwe.split_modulation(mod),
            register_cache.k,
            register_cache.v,
        )
        assert cross_attn_cache.register_step is not None
        cross_attn_cache.register_step["mem_kv"] = mem_kv
        return x_t + dt * self._velocity(out, 1, horizon), cur_k, cur_v

    def _expert_step(
        self,
        x_t: Tensor,
        cross_attn_cache: CrossAttnCache,
        mod: Tensor,
        dt: Tensor,
        action_dim: int,
    ) -> Tensor:
        vwe = self.vlm_with_expert
        x_t = self._zero_pad_dims(x_t, action_dim)
        out = vwe.denoise_forward_register(
            self._action_embs(x_t),
            cross_attn_cache,
            vwe.split_modulation(mod),
        )
        return x_t + dt * self._velocity(out, 1, x_t.shape[1])

    @torch.no_grad()
    def sample_actions_single(
        self,
        vision_input: dict[str, Any],
        tokens_2d: Tensor,
        action_dim: int,
        register_cache: RegisterCache,
        expert_state: tuple[list[str | None], list[Tensor | None]] | None,
        noise_1: Tensor,
    ) -> Tensor:
        """Integrate one `[1, chunk_size, max_action_dim]` action chunk and update `register_cache`."""
        num_steps = self.config.num_inference_steps
        noise_1 = self._zero_pad_dims(noise_1, action_dim)

        cross_attn_cache = self._prefill_single([vision_input], tokens_2d)
        self.vlm_with_expert.gather_cross_attn_source(cross_attn_cache, self.ca_source_bucket)

        state_cond: Tensor | None = None
        if self.config.state_encoding == "adaln" and self.state_adaln_proj is not None:
            assert expert_state is not None
            state_cond = self._state_adaln_cond(*expert_state)

        mods, dt = self._step_modulations(num_steps, state_cond)
        x_t, cur_k, cur_v = self._expert_first_step(
            noise_1, cross_attn_cache, register_cache, mods[:1], dt, action_dim
        )
        for step in range(1, num_steps):
            x_t = self._expert_step(x_t, cross_attn_cache, mods[step : step + 1], dt, action_dim)
        register_cache.append_frame(cur_k, cur_v)
        return x_t


class RekiPolicy(PreTrainedPolicy):
    """REKI Vision-Language-Action policy with Qwen3.5 VLM and register-memory DiT action expert."""

    config_class = RekiConfig
    name = "reki"

    _fsdp_wrap_modules: ClassVar[list[str] | None] = [
        "_PackedQwen3_5DecoderLayer",
        "Qwen3_5DecoderLayer",
        "Qwen3_5VisionBlock",
        "ActionExpertLayer",
    ]
    supports_gradient_checkpointing: ClassVar[bool] = True

    def __init__(self, config: RekiConfig, **kwargs: Any) -> None:
        super().__init__(config)
        require_package("transformers", extra="reki")
        load_vlm_weights = bool(kwargs.pop("_load_vlm_weights", True))
        available_banks: dict[str, int] | None = kwargs.pop("_available_state_banks", None)
        dataset_meta = kwargs.pop("dataset_meta", None) or getattr(config, "_runtime_dataset_meta", None)

        if dataset_meta is not None:
            if config.fps is None and getattr(dataset_meta, "fps", None) is not None:
                config.fps = float(dataset_meta.fps)
            if config.robot_type == "unknown" and getattr(dataset_meta, "robot_type", None):
                config.robot_type = str(dataset_meta.robot_type)

        config.validate_features()
        self.config: RekiConfig = config

        active_emb, active_banks = config.resolve_active_embodiment(available_banks)
        self._active_embodiment = active_emb
        if config.state_encoding == "adaln" and active_banks:
            config.state_mlp_embodiments = active_banks

        self.model = RekiFlowModel(config, load_vlm_weights=load_vlm_weights)
        if load_vlm_weights and config.use_camera_role_tokens:
            self._init_camera_role_embeddings()

        if self.config.vlm_config is None:
            self.config.vlm_config = self.model.vlm_with_expert.vlm.config.to_dict()

        assert self.config.n_action_steps is not None
        self._action_queue: deque[Tensor] = deque(maxlen=self.config.n_action_steps)
        self._register_caches: list[RegisterCache] = []
        self._expert_compiled = False

    def _init_camera_role_embeddings(self) -> None:
        """Seed spare camera-role token rows from `<|vision_start|>`."""
        vlm = self.model.vlm_with_expert.vlm
        embed = cast(nn.Embedding, vlm.get_input_embeddings())
        vision_start_id = getattr(vlm.config, "vision_start_token_id", None)
        if vision_start_id is None or int(vision_start_id) >= embed.weight.shape[0]:
            return
        with torch.no_grad():
            seed = embed.weight[int(vision_start_id)].clone()
            for tid in CAMERA_ROLE_TOKEN_IDS.values():
                if tid < embed.weight.shape[0]:
                    embed.weight[tid].copy_(seed)

    def _maybe_compile_expert(self) -> None:
        """Optionally compile the Euler step functions when `config.compile` is enabled on CUDA."""
        if self._expert_compiled or not self.config.compile:
            return
        if not next(self.parameters()).is_cuda:
            return
        self.model._step_modulations = torch.compile(  # type: ignore[method-assign]
            self.model._step_modulations, dynamic=True
        )
        self.model._expert_first_step = torch.compile(  # type: ignore[method-assign]
            self.model._expert_first_step, dynamic=False
        )
        self.model._expert_step = torch.compile(  # type: ignore[method-assign]
            self.model._expert_step, dynamic=False
        )
        self._expert_compiled = True

    def _save_pretrained(self, save_directory: Path) -> None:
        """Embed the VLM config dict into `config.json` before delegating to `PreTrainedPolicy`."""
        if self.config.vlm_config is None:
            self.config.vlm_config = self.model.vlm_with_expert.vlm.config.to_dict()
        super()._save_pretrained(save_directory)

    @classmethod
    def from_pretrained(
        cls: builtins.type[T],
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        trust_remote_code: bool | None = None,
        strict: bool = False,
        **kwargs: Any,
    ) -> T:
        """Load a REKI checkpoint from a local directory or Hugging Face Hub repository."""
        if config is None:
            config = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path=pretrained_name_or_path,
                force_download=force_download,
                resume_download=resume_download,
                proxies=proxies,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
                trust_remote_code=bool(trust_remote_code),
                **kwargs,
            )
        elif trust_remote_code is not None:
            config = copy(config)
            config.trust_remote_code = trust_remote_code

        if not isinstance(config, RekiConfig):
            raise TypeError(f"Expected RekiConfig, got {type(config).__name__}.")

        model_id = str(pretrained_name_or_path)
        apply_legacy_reki_inference_spec(
            config,
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            token=token,
            local_files_only=local_files_only,
        )

        weight_files = cls._resolve_weight_files(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            token=token,
            local_files_only=local_files_only,
        )
        checkpoint = SafetensorsCheckpoint(weight_files)
        ckpt_banks = _discover_checkpoint_state_banks(checkpoint)

        instance = cls(
            config,
            _load_vlm_weights=False,
            _available_state_banks=ckpt_banks or None,
            **kwargs,
        )
        if config.device is None:
            raise ValueError("RekiConfig.device must be resolved before loading weights.")

        policy = cls._load_checkpoint(instance, checkpoint, config.device, strict)
        policy.to(config.device)
        policy.model.keep_flow_heads_fp32()
        policy.eval()
        return policy

    @classmethod
    def _load_checkpoint(
        cls, model: T, checkpoint: SafetensorsCheckpoint, map_location: str, strict: bool
    ) -> T:
        """Stream safetensors shard(s) into `model`, tolerating unused embodiment state MLPs."""
        device = resolve_safetensors_device(map_location)
        expected_state = model.state_dict()
        expected_keys = set(expected_state)
        loaded_keys: set[str] = set()
        unexpected: set[str] = set()
        skipped_state_mlps: set[str] = set()

        for file_path in checkpoint.files:
            shard = load_file(str(file_path), device=device)
            filtered: dict[str, Tensor] = {}
            for key, tensor in shard.items():
                if key not in expected_keys and key.startswith(STATE_MLP_PREFIX):
                    skipped_state_mlps.add(key)
                    continue
                if (
                    key in expected_keys
                    and key.startswith(PROPRIO_KEY_PREFIXES)
                    and tuple(expected_state[key].shape) != tuple(tensor.shape)
                ):
                    raise ValueError(
                        f"Proprioceptive parameter shape mismatch for {key}: checkpoint has "
                        f"{tuple(tensor.shape)}, model expects {tuple(expected_state[key].shape)}."
                    )
                filtered[key] = tensor
            result = model.load_state_dict(filtered, strict=False)
            loaded_keys.update(filtered.keys() & expected_keys)
            unexpected.update(result.unexpected_keys)
            del shard, filtered

        model.model.vlm_with_expert.vlm.tie_weights()
        model.model.keep_flow_heads_fp32()

        missing_keys = _missing_keys(model, loaded_keys)
        if TIED_LM_HEAD_KEY in loaded_keys and TIED_EMBED_KEY in missing_keys:
            missing_keys = [k for k in missing_keys if k != TIED_EMBED_KEY]

        unexpected_keys = sorted(unexpected)
        non_proprio_missing = [k for k in missing_keys if not k.startswith(PROPRIO_KEY_PREFIXES)]

        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Strict checkpoint load failed for {type(model).__name__}: "
                f"missing={missing_keys}, unexpected={unexpected_keys}."
            )
        if non_proprio_missing or unexpected_keys:
            raise RuntimeError(
                f"Error loading {type(model).__name__} checkpoint: "
                f"missing core keys={non_proprio_missing}, unexpected keys={unexpected_keys}."
            )

        if skipped_state_mlps:
            logger.info(
                "Skipped %d unused embodiment state-MLP tensor(s) from checkpoint.",
                len(skipped_state_mlps),
            )
        log_model_loading_keys(missing_keys, unexpected_keys)
        return model

    def _get_default_peft_targets(self) -> dict[str, Any]:
        """Default LoRA target projections and trainable action/proprio heads for `--peft.*`."""
        return {
            "target_modules": r"model\.vlm_with_expert\.vlm\.model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)",
            "modules_to_save": [
                "action_expert",
                "state_mlps",
                "action_in_proj",
                "action_out_proj",
                "time_mlp_in",
                "time_mlp_out",
                "state_adaln_proj",
            ],
        }

    def get_optim_params(self) -> OptimizerParams:
        """Build REKI's differential-LR and weight-decay parameter groups.

        Group order:
        1. Base VLM + flow heads at `optimizer_lr * backbone_lr_scale` (decay / no-decay)
        2. Action expert at `optimizer_lr` (decay / no-decay)
        3. Proprioceptive state MLPs + `state_adaln_proj` at `optimizer_lr` when
           `backbone_lr_scale != 1.0` (decay / no-decay)
        """
        lr = self.config.optimizer_lr
        wd = self.config.optimizer_weight_decay
        scale = self.config.backbone_lr_scale
        vwe = self.model.vlm_with_expert

        expert_ids = {id(p) for p in vwe.action_expert.parameters() if p.requires_grad}
        proprio_mods = [vwe.state_mlps, self.model.state_adaln_proj]
        proprio_ids = (
            {id(p) for mod in proprio_mods if mod is not None for p in mod.parameters() if p.requires_grad}
            if scale != 1.0
            else set()
        )
        decay_ids = _decayable_param_ids(self)

        base_params: list[nn.Parameter] = []
        expert_params: list[nn.Parameter] = []
        proprio_params: list[nn.Parameter] = []
        for param in self.parameters():
            if not param.requires_grad:
                continue
            pid = id(param)
            if pid in expert_ids:
                expert_params.append(param)
            elif pid in proprio_ids:
                proprio_params.append(param)
            else:
                base_params.append(param)

        def _split_group(params: list[nn.Parameter], group_lr: float) -> list[dict[str, Any]]:
            decay = [p for p in params if id(p) in decay_ids]
            no_decay = [p for p in params if id(p) not in decay_ids]
            groups: list[dict[str, Any]] = []
            if decay:
                groups.append({"params": decay, "lr": group_lr, "weight_decay": wd})
            if no_decay:
                groups.append({"params": no_decay, "lr": group_lr, "weight_decay": 0.0})
            return groups

        param_groups: list[dict[str, Any]] = []
        param_groups.extend(_split_group(base_params, lr * scale))
        param_groups.extend(_split_group(expert_params, lr))
        param_groups.extend(_split_group(proprio_params, lr))
        return param_groups

    def chunk_inference_spec(self) -> ChunkPolicySpec:
        """Declare single-frame observation chunk serving with session-scoped register memory."""
        assert self.config.n_action_steps is not None
        return ChunkPolicySpec(
            prediction_steps=self.config.chunk_size,
            execution_steps=self.config.n_action_steps,
            current_observation_only=True,
            retains_session_state=self.config.history_k > 1,
        )

    def validate_chunk_input_features(self, features: tuple[FeatureSpec, ...]) -> None:
        """Validate canonical input names and state width while allowing dynamic RGB resolutions."""
        expected = self.config.input_features or {}
        supplied = {f.name: f for f in features}
        if supplied.keys() != expected.keys():
            raise ValueError("Canonical feature names must match policy `input_features`.")
        for name, policy_feature in expected.items():
            feat = supplied[name]
            if policy_feature.type == FeatureType.VISUAL:
                if feat.kind != "rgb" or len(feat.shape) != 3 or feat.shape[2] != 3:
                    raise ValueError(f"Expected 3-channel RGB visual feature for {name!r}.")
            elif feat.kind != "tensor" or feat.shape != tuple(policy_feature.shape):
                raise ValueError(f"Tensor feature shape differs from checkpoint for {name!r}.")

    def _ensure_register_caches(self, batch_size: int) -> list[RegisterCache]:
        """Lazily allocate or resize per-environment `RegisterCache` buffers for `batch_size`."""
        vwe = self.model.vlm_with_expert
        attn = vwe.expert_layer(0).self_attn
        dtype = attn.k_proj.weight.dtype
        device = attn.k_proj.weight.device
        capacity = max(0, self.config.history_k - 1)

        if (
            len(self._register_caches) == batch_size
            and batch_size > 0
            and self._register_caches[0].k.device == device
            and self._register_caches[0].k.dtype == dtype
        ):
            return self._register_caches

        with torch.inference_mode(False):
            self._register_caches = [
                RegisterCache(
                    num_layers=len(vwe.action_expert.layers),
                    n_reg=self.config.action_expert_num_registers,
                    capacity=capacity,
                    n_heads=attn.n_kv_heads,
                    head_dim=attn.head_dim,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(batch_size)
            ]
        return self._register_caches

    def reset(self) -> None:
        """Clear the action execution queue and reset per-episode register-memory caches."""
        self._action_queue.clear()
        for cache in self._register_caches:
            cache.reset()

    def drop_queued_actions(self) -> None:
        """Discard queued actions and restart register memory at depth 0 after a mid-chunk interrupt."""
        super().drop_queued_actions()
        for cache in self._register_caches:
            cache.reset()

    @staticmethod
    def _unpack_vision_inputs(batch: dict[str, Any]) -> tuple[list[dict[str, Any]], Tensor]:
        """Reconstruct per-segment `vision_inputs` dicts from flat processor tensors."""
        if "vision_inputs" in batch:
            seq_lens = batch.get(REKI_SEQ_LENS)
            if seq_lens is None:
                seq_lens = batch.get("seq_lens")
            if seq_lens is None:
                tokens = batch[OBS_LANGUAGE_TOKENS]
                length = tokens.shape[-1]
                seq_lens = torch.tensor([length], device=tokens.device, dtype=torch.int32)
            return batch["vision_inputs"], seq_lens

        seq_lens = batch[REKI_SEQ_LENS]
        lens_list = [int(x) for x in seq_lens.detach().cpu().tolist()]
        imgs_per_seg = [int(x) for x in batch[REKI_IMAGES_PER_SEG].detach().cpu().tolist()]
        mm_flat = batch[REKI_MM_TOKEN_TYPE_IDS]
        grids_all = batch[REKI_IMAGE_GRIDS]
        px_all = batch[REKI_PIXEL_VALUES]

        mm_segs = mm_flat.split(lens_list, dim=0)
        grid_segs = grids_all.split(imgs_per_seg, dim=0)
        patch_counts = [int(g.prod(dim=-1).sum().item()) if g.numel() > 0 else 0 for g in grid_segs]
        px_segs = px_all.split(patch_counts, dim=0)

        vision_inputs: list[dict[str, Any]] = []
        for px_s, grid_s, mm_s in zip(px_segs, grid_segs, mm_segs, strict=True):
            entry: dict[str, Any] = {"mm_token_type_ids": mm_s.unsqueeze(0)}
            if grid_s.numel() > 0:
                entry["pixel_values"] = px_s
                entry["image_grid_thw"] = grid_s
            vision_inputs.append(entry)
        return vision_inputs, seq_lens

    def _prepare_training_actions_and_states(
        self,
        batch: dict[str, Any],
        k_eff_list: list[int],
        device: torch.device,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        tuple[list[str | None], list[Tensor | None]] | None,
    ]:
        """Unroll `[B, K * chunk_size, A]` actions and `[B, K, S]` states into packed virtual chunks."""
        raw_actions = batch[ACTION]
        raw_pad = batch.get(ACTION_IS_PAD)
        raw_states = batch.get(OBS_STATE)
        cs = self.config.chunk_size
        target_dim = self.config.max_action_dim
        batch_size = len(k_eff_list)

        seg_chunks: list[Tensor] = []
        seg_masks: list[Tensor] = []
        seg_loss_masks: list[Tensor] = []
        owners: list[int] = []
        cs_out: list[int] = []
        seg_embodiments: list[str | None] = []
        seg_states: list[Tensor | None] = []

        seg_cursor = 0
        for b_idx in range(batch_size):
            k_eff = k_eff_list[b_idx]
            act_b = raw_actions[b_idx].to(device=device, dtype=torch.float32)
            if act_b.shape[0] % cs != 0:
                raise ValueError(
                    f"Action sequence length ({act_b.shape[0]}) must be divisible by chunk_size ({cs})."
                )
            k_total = act_b.shape[0] // cs
            act_3d = act_b.reshape(k_total, cs, act_b.shape[-1])[-k_eff:]

            pad_2d: Tensor | None = None
            if raw_pad is not None and raw_pad[b_idx] is not None:
                p_b = raw_pad[b_idx].to(device=device, dtype=torch.bool)
                pad_2d = p_b.reshape(k_total, cs)[-k_eff:]

            state_2d: Tensor | None = None
            if raw_states is not None and raw_states[b_idx] is not None:
                st_b = raw_states[b_idx].to(device=device)
                state_2d = st_b.unsqueeze(0) if st_b.ndim == 1 else st_b[-k_eff:]

            for f_idx in range(k_eff):
                seg_idx = seg_cursor
                seg_cursor += 1
                chunk = act_3d[f_idx]
                pad_k = pad_2d[f_idx] if pad_2d is not None else None
                non_contig_pad: Tensor | None = None

                all_padded = False
                if pad_k is not None:
                    if bool(pad_k.all().item()):
                        all_padded = True
                        chunk = chunk[:1] * 0.0
                    else:
                        is_contig_suffix = not bool((pad_k[1:].int() < pad_k[:-1].int()).any().item())
                        if is_contig_suffix:
                            n_valid = int((~pad_k).sum().item())
                            chunk = chunk[:n_valid]
                        else:
                            chunk = chunk.masked_fill(pad_k.unsqueeze(-1), 0.0)
                            non_contig_pad = pad_k

                if chunk.shape[0] == 0:
                    all_padded = True
                    chunk = torch.zeros((1, act_3d.shape[-1]), dtype=torch.float32, device=device)

                valid_dim = chunk.shape[-1]
                mask = torch.zeros((chunk.shape[0], target_dim), dtype=torch.bool, device=device)
                if not all_padded:
                    mask[:, :valid_dim] = True
                    if non_contig_pad is not None:
                        mask = mask & ~non_contig_pad.unsqueeze(-1)
                loss_mask = mask.clone()

                seg_chunks.append(F.pad(chunk, (0, target_dim - valid_dim)))
                seg_masks.append(mask)
                seg_loss_masks.append(loss_mask)
                owners.append(seg_idx)
                cs_out.append(int(chunk.shape[0]))

                if self.config.state_encoding == "adaln":
                    drop_state = (
                        self.training
                        and torch.is_grad_enabled()
                        and self.config.state_dropout_prob > 0.0
                        and random.random() < self.config.state_dropout_prob
                    )
                    if drop_state or state_2d is None or self._active_embodiment is None:
                        seg_embodiments.append(None)
                        seg_states.append(None)
                    else:
                        st_row = state_2d[min(f_idx, state_2d.shape[0] - 1)]
                        seg_embodiments.append(self._active_embodiment)
                        seg_states.append(st_row)

        if not seg_chunks:
            # All chunks in the batch were fully padded; build a single zero dummy row masked out of loss.
            dummy = torch.zeros((1, target_dim), dtype=torch.float32, device=device)
            empty_m = torch.zeros((1, target_dim), dtype=torch.bool, device=device)
            seg_chunks = [dummy]
            seg_masks = [empty_m]
            seg_loss_masks = [empty_m]
            owners = [0]
            cs_out = [1]
            if self.config.state_encoding == "adaln":
                seg_embodiments = [None]
                seg_states = [None]

        actions_cat = torch.cat(seg_chunks, dim=0)
        pad_mask_cat = torch.cat(seg_masks, dim=0)
        loss_mask_cat = torch.cat(seg_loss_masks, dim=0)
        robot_indices = torch.tensor(owners, dtype=torch.long, device=device)
        cs_per_sample = torch.tensor(cs_out, dtype=torch.long, device=device)
        expert_state = (seg_embodiments, seg_states) if self.config.state_encoding == "adaln" else None
        return actions_cat, pad_mask_cat, loss_mask_cat, robot_indices, cs_per_sample, expert_state

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Run a training forward pass and compute the REKI flow-matching loss.

        Args:
            batch (`dict[str, Tensor]`):
                Preprocessed training batch produced by `make_reki_pre_post_processors`.
            noise (`Tensor` or `None`, *optional*, defaults to `None`):
                Optional explicit `float32` flow noise `[N_rows, max_action_dim]` for parity tests.
            time (`Tensor` or `None`, *optional*, defaults to `None`):
                Optional explicit `float32` flow times `[N_blocks]` for parity tests.

        Returns:
            `tuple[Tensor, dict[str, Any]]`: Scalar `loss` tensor and logging dictionary.
        """
        packed_tokens = batch[OBS_LANGUAGE_TOKENS]
        device = packed_tokens.device
        vision_inputs, seq_lens = self._unpack_vision_inputs(batch)

        if REKI_K_EFF in batch:
            k_eff_list = [int(x) for x in batch[REKI_K_EFF].detach().cpu().tolist()]
        elif "k_eff" in batch:
            k_eff_list = [int(x) for x in cast(Any, batch["k_eff"])]
        else:
            k_eff_list = [1] * int(seq_lens.shape[0])

        group_index = batch.get(REKI_GROUP_INDEX)
        if group_index is None:
            group_index = cast(Tensor, batch.get("group_index"))
        frame_pos = batch.get(REKI_FRAME_POS)
        if frame_pos is None:
            frame_pos = cast(Tensor, batch.get("frame_pos"))

        actions, pad_mask, loss_mask, robot_indices, cs_per_sample, expert_state = (
            self._prepare_training_actions_and_states(batch, k_eff_list, device)
        )

        n_draws = (
            1
            if (noise is not None or time is not None or not torch.is_grad_enabled())
            else self.config.flow_draws
        )
        if n_draws > 1:
            cs_long = cs_per_sample.long()
            cu = torch.zeros(cs_long.shape[0] + 1, dtype=torch.long, device=device)
            cu[1:] = cs_long.cumsum(0)
            cs_action = cs_long.repeat_interleave(n_draws)
            cu_a = torch.zeros(cs_action.shape[0] + 1, dtype=torch.long, device=device)
            cu_a[1:] = cs_action.cumsum(0)
            n_tok = int(cs_action.sum().item())
            seg = torch.arange(cs_action.shape[0], device=device).repeat_interleave(cs_action)
            offset = torch.arange(n_tok, device=device) - cu_a[:-1].repeat_interleave(cs_action)
            om_idx = cu[seg // n_draws] + offset
            actions = actions[om_idx]
            pad_mask = pad_mask[om_idx]
            loss_mask = loss_mask[om_idx]
            cs_per_sample = cs_action

        prefix_embeds = self.model.vlm_with_expert.embed_vlm_inputs(
            input_ids=packed_tokens,
            vision_inputs=vision_inputs,
            seq_lens=seq_lens,
        )
        self.model.vlm_with_expert.fwd.flow_draws = n_draws

        raw_flow_mse = self.model.forward(
            prefix_embeds,
            seq_lens,
            actions=actions,
            robot_indices=robot_indices,
            cs_per_sample=cs_per_sample,
            expert_state=expert_state,
            group_index=group_index,
            frame_pos=frame_pos,
            action_dim_mask=pad_mask,
            noise=noise,
            time=time,
        )

        flow_losses = raw_flow_mse * loss_mask.to(raw_flow_mse.dtype)
        if self.config.flow_loss_dof_balanced:
            n_virt = cs_per_sample.shape[0]
            virt_idx = torch.arange(n_virt, device=device).repeat_interleave(cs_per_sample)
            per_sample_num = torch.zeros(n_virt, device=device, dtype=flow_losses.dtype)
            per_sample_num.scatter_add_(0, virt_idx, flow_losses.sum(dim=-1))
            per_sample_den = torch.zeros(n_virt, device=device, dtype=flow_losses.dtype)
            per_sample_den.scatter_add_(0, virt_idx, loss_mask.sum(dim=-1).to(flow_losses.dtype))
            valid_samples = per_sample_den > 0
            if bool(valid_samples.any().item()):
                flow_loss = (per_sample_num[valid_samples] / per_sample_den[valid_samples]).mean()
            else:
                flow_loss = flow_losses.sum() * 0.0
        else:
            denom = loss_mask.sum().clamp_min(1)
            flow_loss = flow_losses.sum() / denom

        # Keep proprio parameters in the autograd graph even if state_dropout dropped every row.
        total_loss = flow_loss
        if self.model.vlm_with_expert.state_mlps is not None:
            for mlp in self.model.vlm_with_expert.state_mlps.values():
                total_loss = total_loss + 0.0 * sum(p.sum() for p in mlp.parameters())
        if self.model.state_adaln_proj is not None:
            total_loss = total_loss + 0.0 * sum(p.sum() for p in self.model.state_adaln_proj.parameters())

        loss_dict = {"flow_loss": float(flow_loss.detach().item())}
        return total_loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        """Predict an action chunk `[B, chunk_size, action_dim]` while updating register memory."""
        will_compile = self._expert_compiled or (self.config.compile and next(self.parameters()).is_cuda)
        if will_compile and torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.no_grad():
                return self.predict_action_chunk(batch, **kwargs)

        was_training = self.training
        self.eval()
        try:
            self._maybe_compile_expert()

            packed_tokens = batch[OBS_LANGUAGE_TOKENS]
            device = packed_tokens.device
            vision_inputs, seq_lens = self._unpack_vision_inputs(batch)
            batch_size = len(vision_inputs)
            lens_list = [int(x) for x in seq_lens.detach().cpu().tolist()]
            token_segs = (
                [packed_tokens[i] for i in range(batch_size)]
                if packed_tokens.ndim == 2
                else list(packed_tokens.split(lens_list, dim=0))
            )

            assert self.config.action_feature is not None
            real_action_dim = int(self.config.action_feature.shape[0])
            max_dim = self.config.max_action_dim

            provided_noise = kwargs.get("noise")
            if provided_noise is None:
                noise = self.model.sample_flow_noise((batch_size, self.config.chunk_size, max_dim), device)
            else:
                noise = provided_noise.to(device=device, dtype=torch.float32)
                if noise.ndim == 2:
                    noise = noise.unsqueeze(0)
                if noise.shape[-1] < max_dim:
                    noise = F.pad(noise, (0, max_dim - noise.shape[-1]))

            caches = self._ensure_register_caches(batch_size)
            raw_states = batch.get(OBS_STATE)

            chunks: list[Tensor] = []
            for b_idx in range(batch_size):
                expert_state: tuple[list[str | None], list[Tensor | None]] | None = None
                if self.config.state_encoding == "adaln" and self.model.state_adaln_proj is not None:
                    if raw_states is None or self._active_embodiment is None:
                        raise ValueError(
                            "RekiPolicy with state_encoding='adaln' requires `observation.state` at inference."
                        )
                    st_b = raw_states[b_idx]
                    if st_b.ndim == 2:
                        st_b = st_b[-1]
                    expert_state = ([self._active_embodiment], [st_b.to(device=device)])

                tok_2d = token_segs[b_idx].unsqueeze(0)
                chunk_b = self.model.sample_actions_single(
                    vision_input=vision_inputs[b_idx],
                    tokens_2d=tok_2d,
                    action_dim=real_action_dim,
                    register_cache=caches[b_idx],
                    expert_state=expert_state,
                    noise_1=noise[b_idx : b_idx + 1],
                )
                chunks.append(chunk_b[:, :, :real_action_dim])

            return torch.cat(chunks, dim=0)
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        """Select one environment action `[B, action_dim]`, predicting a new chunk every `n_action_steps`."""
        if len(self._action_queue) == 0:
            assert self.config.n_action_steps is not None
            actions = self.predict_action_chunk(batch, **kwargs)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()
