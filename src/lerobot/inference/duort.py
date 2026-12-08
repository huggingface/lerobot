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

"""DuoRT inference engine: dual-system CUDA-Graph policy execution."""

from __future__ import annotations

import collections
import importlib
import logging
import threading
import time
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from huggingface_hub import snapshot_download

from lerobot.configs import PreTrainedConfig
from lerobot.lerobot_types import EnvTransition
from lerobot.policies.factory import has_peft_adapter_config
from lerobot.policies.groot.configuration_groot import infer_groot_n1_7_embodiment_tag
from lerobot.utils.import_utils import _duort_available

from .base import InferenceEngine

if TYPE_CHECKING:
    from .factory import DuoRTInferenceConfig

logger = logging.getLogger(__name__)


def _load_duort_runtime() -> tuple[Any, Any, Any]:
    """Import DuoRT runtime classes lazily so base installs remain independent."""
    if not _duort_available:
        raise ImportError(
            "'duort' is required for --inference.type=duort. "
            "Install it from https://github.com/duort-project/duort."
        )
    duort_mod = importlib.import_module("duort")
    duort_models_mod = importlib.import_module("duort.models")
    return duort_mod.Engine, duort_models_mod.ModelRegistry, duort_models_mod.resolve_checkpoint


def _parse_cuda_device_index(device: str | None) -> int | None:
    """Validate that `device` names a CUDA device and extract any explicit index."""
    raw = (device or "cuda").strip()
    if raw == "cuda":
        return None
    if raw.startswith("cuda:"):
        idx_text = raw.partition(":")[2]
        if idx_text.isdigit():
            return int(idx_text)
    raise ValueError(f"DuoRT inference requires a CUDA device ('cuda' or 'cuda:<index>'), got {raw!r}")


def _resolve_checkpoint_for_duort(checkpoint: str, revision: str | None) -> str:
    """Resolve non-local Hub checkpoints at an explicit revision when `pretrained_revision` is set."""
    if not revision or Path(checkpoint).expanduser().exists():
        return checkpoint
    repo_id, sep, subpath = checkpoint.partition(":")
    snapshot_root = Path(snapshot_download(repo_id=repo_id.strip(), revision=str(revision)))
    resolved = snapshot_root / subpath.strip("/") if sep and subpath.strip("/") else snapshot_root
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Checkpoint subpath {subpath!r} not found in {repo_id!r} at revision {revision!r}"
        )
    return str(resolved)


def _validate_supported_policy_config(policy_config: PreTrainedConfig, checkpoint: str) -> None:
    """Reject policy modifiers that DuoRT's native checkpoint processors do not execute."""
    if getattr(policy_config, "type", None) == "groot" and policy_config.pretrained_path is not None:
        raise ValueError(
            "DuoRT inference loads raw NVIDIA GR00T checkpoints via --policy.type=groot "
            "--policy.base_model_path=<repo_or_dir>, not LeRobot-wrapped GrootPolicy checkpoints."
        )
    unsupported_flags = [
        flag
        for flag in (
            "use_relative_actions",
            "use_visual_memory",
            "use_proprioceptive_memory",
            "adapt_to_pi_aloha",
            "use_delta_joint_actions_aloha",
        )
        if bool(getattr(policy_config, flag, False))
    ]
    if unsupported_flags:
        joined = ", ".join(unsupported_flags)
        raise ValueError(
            f"DuoRT inference does not support policy config option(s): {joined}. "
            "Use --inference.type=sync or --inference.type=rtc for this checkpoint."
        )
    if policy_config.use_peft and has_peft_adapter_config(checkpoint, policy_config.pretrained_revision):
        raise ValueError(
            "DuoRT inference requires merged checkpoint weights and does not load unmerged PEFT adapters."
        )


class DuoRTInferenceEngine(InferenceEngine):
    """Execute dual-system VLA checkpoints with DuoRT's CUDA-Graph action head.

    Separates VLM conditioning and flow-matching denoising across dedicated CUDA
    streams without double-loading PyTorch `PreTrainedPolicy` weights. Supports
    both synchronous chunk buffering (`async_slow=False`) and every-tick CUDA-Graph
    action generation with background VLM conditioning (`async_slow=True`).

    Args:
        config (`DuoRTInferenceConfig`):
            DuoRT backend configuration (horizon, precision, and scheduling settings).
        policy_config (`PreTrainedConfig`):
            Policy configuration supplying the checkpoint reference and policy bounds.
        ordered_action_keys (`list[str]`):
            Canonical action component names in robot/simulator dispatch order.
        task (`str`):
            Initial natural-language task instruction.
        fps (`float`):
            Control-loop dispatch frequency in Hz.
        device (`str | None`):
            Target CUDA device string (`"cuda"` or `"cuda:<index>"`).
        rename_map (`Mapping[str, str]`, *optional*):
            Optional mapping from robot/simulator observation keys to checkpoint keys.
        visual_observation_keys (`Collection[str]`, *optional*):
            Visual observation feature keys provided by the robot or simulator.
        use_torch_compile (`bool`, *optional*, defaults to `False`):
            Compile the flow-matching head with `torch.compile` before CUDA-Graph capture.
    """

    def __init__(
        self,
        config: DuoRTInferenceConfig,
        policy_config: PreTrainedConfig,
        ordered_action_keys: list[str],
        task: str,
        fps: float,
        device: str | None,
        rename_map: Mapping[str, str] | None = None,
        visual_observation_keys: Collection[str] | None = None,
        use_torch_compile: bool = False,
    ) -> None:
        """Load the checkpoint into `duort.Engine` and validate action geometry."""
        super().__init__(task=task)
        if not ordered_action_keys:
            raise ValueError("DuoRTInferenceEngine requires at least one ordered action component")
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")

        explicit_gpu = _parse_cuda_device_index(device)
        checkpoint_raw = policy_config.pretrained_path or getattr(policy_config, "base_model_path", None)
        if not checkpoint_raw:
            raise ValueError("DuoRT inference requires --policy.path (or --policy.base_model_path)")
        raw_checkpoint_str = str(checkpoint_raw)
        _validate_supported_policy_config(policy_config, raw_checkpoint_str)

        engine_cls, registry_cls, resolve_ckpt_fn = _load_duort_runtime()
        if not torch.cuda.is_available():
            raise RuntimeError("DuoRT inference requires CUDA, but torch.cuda.is_available() is False")

        checkpoint = _resolve_checkpoint_for_duort(
            raw_checkpoint_str,
            getattr(policy_config, "pretrained_revision", None),
        )
        gpu_index = int(torch.cuda.current_device()) if explicit_gpu is None else explicit_gpu
        precision = config.fast_precision
        if precision == "auto":
            precision = "fp8" if tuple(torch.cuda.get_device_capability(gpu_index)) >= (8, 9) else "bf16"

        policy_tag_raw = getattr(policy_config, "embodiment_tag", None)
        policy_tag = str(policy_tag_raw).strip() if policy_tag_raw else ""
        if config.embodiment_tag:
            embodiment_tag: str | None = config.embodiment_tag
        elif policy_tag and policy_tag != "new_embodiment":
            embodiment_tag = policy_tag
        else:
            embodiment_tag = None

        if embodiment_tag is None and getattr(policy_config, "type", None) == "groot":
            _, ckpt_dir = resolve_ckpt_fn(checkpoint)
            resolved_ckpt = Path(ckpt_dir)
            for candidate_dir in (resolved_ckpt, resolved_ckpt / "processor"):
                if (candidate_dir / "processor_config.json").is_file():
                    embodiment_tag = infer_groot_n1_7_embodiment_tag(candidate_dir)
                    break

        processor = registry_cls.build_processor(checkpoint, embodiment_tag=embodiment_tag)
        has_custom_slots = (
            getattr(policy_config, "state_slots", None) is not None
            or getattr(policy_config, "action_slots", None) is not None
        )
        if has_custom_slots:
            raise ValueError(
                "DuoRT inference does not apply custom LingBot state_slots/action_slots; "
                "use --inference.type=sync or --inference.type=rtc."
            )

        policy_type = getattr(policy_config, "type", None)
        proc_cls_name = type(processor).__name__
        is_smolvla = policy_type == "smolvla" or proc_cls_name == "SmolVLAProcessor"
        is_pi05 = policy_type == "pi05" or proc_cls_name == "Pi05Processor"
        smol_add_special = getattr(policy_config, "add_image_special_tokens", None)
        if is_smolvla:
            if int(getattr(policy_config, "empty_cameras", 0) or 0) > 0 and bool(smol_add_special):
                raise ValueError(
                    "DuoRT inference does not support SmolVLA checkpoints with both empty_cameras > 0 "
                    "and add_image_special_tokens=True; use --inference.type=sync or --inference.type=rtc."
                )
            attn_mode = getattr(policy_config, "attention_mode", "cross_attn")
            if attn_mode is not None and str(attn_mode) != "cross_attn":
                raise ValueError(
                    f"DuoRT inference requires SmolVLA attention_mode='cross_attn', got {attn_mode!r}."
                )
        append_newline = is_smolvla
        engine_initial_prompt = f"{task}\n" if (append_newline and not task.endswith("\n")) else task

        rename_dict = dict(rename_map) if rename_map is not None else {}
        processor_cam_keys = tuple(str(ck) for ck in getattr(processor, "camera_keys", ()))
        short_camera_keys = {ck.split(".")[-1].split("/")[-1] for ck in processor_cam_keys}
        alias_image2_to_wrist = ("wrist_image" in short_camera_keys) and ("image2" not in short_camera_keys)

        model_kwargs = dict(processor.model_init_kwargs())
        if is_smolvla and isinstance(smol_add_special, bool):
            model_kwargs.setdefault("add_image_special_tokens", smol_add_special)
        if is_pi05:
            state_feat = getattr(policy_config, "robot_state_feature", None)
            state_shape = getattr(state_feat, "shape", None) if state_feat is not None else None
            if state_shape:
                model_kwargs.setdefault("max_state_dim", int(state_shape[0]))
        allowed_visual_keys: frozenset[str] | None = None
        if visual_observation_keys is not None and processor_cam_keys:
            mapped_visuals = {rename_dict.get(str(k), str(k)) for k in visual_observation_keys}
            if (
                alias_image2_to_wrist
                and "observation.images.image2" in mapped_visuals
                and "observation.images.wrist_image" not in mapped_visuals
            ):
                mapped_visuals = (mapped_visuals - {"observation.images.image2"}) | {
                    "observation.images.wrist_image"
                }
            expected_lr_keys = [
                f"observation.images.{ck.split('.')[-1].split('/')[-1]}" for ck in processor_cam_keys
            ]
            matched_lr_keys = [k for k in expected_lr_keys if k in mapped_visuals]
            if not matched_lr_keys:
                raise ValueError(
                    f"None of the robot visual features {sorted(mapped_visuals)} match checkpoint "
                    f"cameras {expected_lr_keys}; pass --rename_map."
                )
            if len(matched_lr_keys) < len(expected_lr_keys):
                subset_capable = (policy_type == "pi05" or proc_cls_name == "Pi05Processor") or is_smolvla
                if not subset_capable:
                    raise ValueError(
                        f"Checkpoint expects {len(expected_lr_keys)} cameras {expected_lr_keys}, "
                        f"but robot provides {sorted(mapped_visuals)}."
                    )
                model_kwargs["num_cameras"] = len(matched_lr_keys)
            allowed_visual_keys = frozenset(matched_lr_keys)

        for step_attr in ("num_inference_timesteps", "num_inference_steps", "num_steps"):
            raw_steps = getattr(policy_config, step_attr, None)
            if isinstance(raw_steps, int) and not isinstance(raw_steps, bool) and raw_steps >= 1:
                model_kwargs.setdefault("num_inference_steps", raw_steps)
                break

        try:
            prompt_cap = int(processor.prompt_capacity_for(engine_initial_prompt))
        except NotImplementedError:
            prompt_cap = 0
        discrete_state = bool(getattr(processor, "discrete_state_input", False))
        base_plen = int(getattr(processor, "base_prompt_len", 0) or 0)
        min_prompt_len = max(256 if discrete_state else 128, base_plen)
        prompt_cap = max(prompt_cap, min_prompt_len)
        tok_max_len = getattr(policy_config, "tokenizer_max_length", None)
        if isinstance(tok_max_len, int) and not isinstance(tok_max_len, bool) and tok_max_len > 0:
            aligned_max_len = ((tok_max_len + 7) // 8) * 8
            prompt_cap = max(prompt_cap, aligned_max_len)
        model_kwargs.setdefault("prompt_len", prompt_cap)

        slice_ms = (
            config.max_slice_ms if config.max_slice_ms is not None else (4.0 if config.async_slow else 50.0)
        )
        step_dt_ms = 1000.0 / float(fps)

        engine = engine_cls(
            checkpoint,
            num_streams=1,
            slow_devices=gpu_index,
            fast_devices=gpu_index,
            slow_rate_hz=config.slow_rate_hz,
            fast_rate_hz=float(fps),
            step_dt_ms=step_dt_ms,
            max_slice_ms=slice_ms,
            fast_precision=precision,
            prompt=engine_initial_prompt,
            compile_fast=bool(config.compile_fast or use_torch_compile),
            model_kwargs=model_kwargs if model_kwargs else None,
            rtc_inpaint=False,
            interpolate_actions=False,
        )
        try:
            deployment = engine.deployment
            self._fast_obs_is_noise = bool(deployment.fast_obs_is_noise)
            self._accepts_slow_state = bool(
                processor.slow_state_input or deployment.slow_replicas[0][0].accepts_slow_state
            )

            raw_proc_emb = getattr(processor, "embodiment_tag", "") or embodiment_tag or ""
            proc_embodiment = str(raw_proc_emb).strip().lower()

            max_horizon = int(engine.horizon_steps)
            if processor.max_action_horizon is not None:
                max_horizon = min(max_horizon, int(processor.max_action_horizon))

            policy_chunk_size = getattr(policy_config, "chunk_size", None)
            if config.action_horizon is not None:
                if config.action_horizon > max_horizon:
                    raise ValueError(
                        f"inference.action_horizon={config.action_horizon} exceeds model maximum {max_horizon}"
                    )
                chunk_horizon = config.action_horizon
            else:
                horizon_bounds = [max_horizon]
                if processor.default_action_horizon is not None:
                    horizon_bounds.append(int(processor.default_action_horizon))
                if (
                    isinstance(policy_chunk_size, int)
                    and not isinstance(policy_chunk_size, bool)
                    and policy_chunk_size >= 1
                ):
                    horizon_bounds.append(policy_chunk_size)
                chunk_horizon = max(1, min(horizon_bounds))

            policy_n_steps = getattr(policy_config, "n_action_steps", None)
            if config.replan_steps is not None:
                if config.replan_steps > chunk_horizon:
                    raise ValueError(
                        f"inference.replan_steps={config.replan_steps} exceeds action_horizon={chunk_horizon}"
                    )
                replan_steps = config.replan_steps
            elif config.async_slow:
                replan_steps = 1
            else:
                replan_bounds = [chunk_horizon]
                if (
                    isinstance(policy_n_steps, int)
                    and not isinstance(policy_n_steps, bool)
                    and policy_n_steps >= 1
                ):
                    replan_bounds.append(policy_n_steps)
                if policy_type == "groot" and proc_embodiment == "libero_sim":
                    replan_bounds.append(8)
                replan_steps = max(1, min(replan_bounds))

            action_dim = len(ordered_action_keys)
            max_dim = (
                int(processor.out_action_dim)
                if processor.out_action_dim is not None
                else int(engine.action_dim)
            )
            if action_dim > max_dim:
                raise ValueError(
                    f"Robot expects {action_dim} action components, exceeding checkpoint output dimension {max_dim}"
                )
        except BaseException:
            engine.stop()
            raise

        self._config = config
        self._engine: Any = engine
        self._processor: Any = processor
        self._append_newline = append_newline
        self._alias_image2_to_wrist = alias_image2_to_wrist
        self._allowed_visual_keys = allowed_visual_keys
        gripper_range = tuple(getattr(processor, "action_gripper_range", ()) or ())
        decode_transform = getattr(policy_config, "action_decode_transform", "auto")
        explicitly_disabled_libero = policy_tag == "libero_sim" and decode_transform is None
        self._binarize_libero_gripper = gripper_range == (0.0, 1.0) and (
            decode_transform == "libero"
            or (proc_embodiment == "libero_sim" and not explicitly_disabled_libero)
        )
        self._rename_map = rename_dict
        self._chunk_horizon = chunk_horizon
        self._replan_steps = replan_steps
        self._action_dim = action_dim
        self._state_lock = threading.Lock()
        self._pause_epoch = 0
        self._action_queue: collections.deque[torch.Tensor] = collections.deque()
        self._needs_slow_sync = True
        self._last_task = task
        self._stopped = False
        logger.info(
            "DuoRTInferenceEngine initialized (gpu=%d, async_slow=%s, horizon=%d, replan_steps=%d, action_dim=%d)",
            gpu_index,
            config.async_slow,
            chunk_horizon,
            replan_steps,
            action_dim,
        )

    def _format_engine_prompt(self, prompt: str) -> str:
        """Format prompt text for DuoRT VLM conditioning."""
        if self._append_newline and not prompt.endswith("\n"):
            return f"{prompt}\n"
        return prompt

    def start(self) -> None:
        """Confirm engine readiness at control-loop startup."""
        with self._state_lock:
            if self._stopped:
                raise RuntimeError("DuoRTInferenceEngine cannot be restarted after stop()")
        logger.info("DuoRTInferenceEngine started")

    def stop(self) -> None:
        """Stop the underlying DuoRT engine and release CUDA-Graph resources."""
        with self._state_lock:
            self._pause_epoch += 1
            self._action_queue.clear()
            self._needs_slow_sync = True
            if self._stopped or self._engine is None:
                self._stopped = True
                return
            self._stopped = True
            engine = self._engine
            self._engine = None
            self._processor = None
        self.drop_pending_query()
        engine.stop()
        logger.info("DuoRTInferenceEngine stopped")

    def pause(self) -> None:
        """Clear queued chunk actions and cancel pending queries so resume refreshes conditioning."""
        with self._state_lock:
            self._pause_epoch += 1
            self._action_queue.clear()
            self._needs_slow_sync = True
        self.drop_pending_query()

    def reset(self) -> None:
        """Clear queued actions and force a synchronous VLM conditioning refresh on the next tick."""
        with self._state_lock:
            self._pause_epoch += 1
            self._action_queue.clear()
            self._needs_slow_sync = True
        self._discard_task_change()
        self.drop_pending_query()

    def _prepare_observation(
        self, obs_frame: Mapping[str, Any], prompt: str, *, include_images: bool
    ) -> dict[str, Any]:
        """Apply `rename_map` and attach state and prompt keys expected by DuoRT processors."""
        prepared: dict[str, Any] = {}
        for raw_key, value in obs_frame.items():
            if value is None:
                continue
            key = self._rename_map.get(raw_key, raw_key)
            if not include_images and (
                key in {"images", "image", "video", "slow_obs"}
                or key.startswith(("observation.images.", "observation/image", "observation/wrist", "video."))
            ):
                continue
            prepared[key] = value
        if (
            include_images
            and self._alias_image2_to_wrist
            and "observation.images.image2" in prepared
            and "observation.images.wrist_image" not in prepared
        ):
            prepared["observation.images.wrist_image"] = prepared.pop("observation.images.image2")
        if include_images and self._allowed_visual_keys is not None:
            for vis_key in [
                k
                for k in prepared
                if k.startswith("observation.images.") and k not in self._allowed_visual_keys
            ]:
                del prepared[vis_key]
        if "observation.state" in prepared and "state" not in prepared:
            prepared["state"] = prepared["observation.state"]
        prepared["prompt"] = prompt
        return prepared

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | EnvTransition | None:
        """Return one 1-D CPU action tensor in canonical action component order.

        Args:
            obs_frame (`dict | None`):
                Latest robot or simulator observation frame, or `None` when no frame is ready.

        Returns:
            `torch.Tensor | EnvTransition | None`: 1-D CPU float32 action tensor, or `None` when empty.
        """
        if obs_frame is None:
            return None

        with self._state_lock:
            if self._stopped or self._engine is None or self._processor is None:
                raise RuntimeError("DuoRTInferenceEngine is stopped")
            task, task_changed = self._take_task()
            prompt_changed = task_changed or (task != self._last_task)
            if prompt_changed:
                self._action_queue.clear()
            if self._action_queue:
                queued_action = self._action_queue.popleft()
                self._set_dispatched_task(task)
                return queued_action
            epoch_before = self._pause_epoch
            needs_slow_sync = self._needs_slow_sync
            engine = self._engine
            processor = self._processor

        measure = self.latency.interval_s > 0
        started = time.monotonic() if measure else 0.0

        wait_slow = (not self._config.async_slow) or needs_slow_sync or prompt_changed
        will_push_slow = wait_slow or bool(engine.should_refresh_slow(0))

        engine_prompt = self._format_engine_prompt(task)
        prepared = self._prepare_observation(obs_frame, engine_prompt, include_images=will_push_slow)
        processed = processor.preprocess_observation(
            prepared,
            slow_obs_shape=tuple(engine.slow_obs_shape) if will_push_slow else (),
            fast_obs_shape=tuple(engine.fast_obs_shape),
            fast_obs_is_noise=self._fast_obs_is_noise,
        )
        if will_push_slow and processed.slow_obs is None:
            raise ValueError("DuoRT preprocessing found no camera image in observation frame")
        if not self._fast_obs_is_noise and processed.fast_obs is None:
            raise ValueError("DuoRT preprocessing found no proprioceptive state in observation frame")
        if will_push_slow and self._accepts_slow_state and processed.norm_state is None:
            raise ValueError("DuoRT preprocessing found no proprioceptive state in observation frame")

        eff_prompt = self._format_engine_prompt(
            str(processed.prompt) if processed.prompt is not None else engine_prompt
        )
        if will_push_slow and self._accepts_slow_state:
            engine.set_prompt(eff_prompt, state=processed.norm_state, stream_id=0)
        elif prompt_changed or needs_slow_sync:
            engine.set_prompt(eff_prompt, stream_id=0)

        chunk = engine.infer_chunk(
            processed.slow_obs if will_push_slow else None,
            processed.fast_obs,
            stream_id=0,
            wait_slow=wait_slow,
            cpu=True,
        )

        decoded = processor.postprocess_actions(
            chunk,
            horizon=self._chunk_horizon,
            context=processed.context,
        )
        sliced = (
            decoded[: self._replan_steps, : self._action_dim].detach().to(device="cpu", dtype=torch.float32)
        )
        if sliced.ndim != 2 or sliced.shape[0] < 1 or sliced.shape[1] != self._action_dim:
            raise RuntimeError(
                f"DuoRT produced action chunk shape {tuple(sliced.shape)}, "
                f"expected (1..{self._replan_steps}, {self._action_dim})"
            )
        if self._binarize_libero_gripper and sliced.shape[1] == 7:
            sliced = sliced.clone()
            sliced[:, 6] = -torch.sign(2.0 * sliced[:, 6] - 1.0)

        with self._state_lock:
            if self._stopped:
                raise RuntimeError("DuoRTInferenceEngine is stopped")
            if self._pause_epoch != epoch_before:
                return None
            self._needs_slow_sync = False
            self._last_task = task
            first_action = sliced[0].clone()
            for step_idx in range(1, sliced.shape[0]):
                self._action_queue.append(sliced[step_idx].clone())

        if measure:
            completed = time.monotonic()
            self.latency.record(completed - started, completed)

        self._set_dispatched_task(task)
        return first_action

    def dispatch_allowed(self) -> bool:
        """Permit dispatch unless an external planner has not yet issued its first instruction."""
        return not self.hold_for_planner()

    @property
    def control_thread_owns_policy(self) -> bool:
        """Report inline control-thread action pulls so episode saves do not force async holds."""
        return True
