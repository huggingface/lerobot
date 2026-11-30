from collections import deque
from collections.abc import Iterator
from copy import copy
from pathlib import Path
from typing import Any, Self

import torch
from einops import rearrange
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional as F  # noqa: N812
from torch.nn.utils.rnn import pad_sequence

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION

from .actions import ActionLayout, load_controller_profile
from .checkpoint import save_policy_bundle
from .configuration_motubrain2 import Motubrain2Config
from .convert_checkpoint import checkpoint_key_map
from .dit_cache import DiTCacheConfig
from .encoders import Motubrain2Encoders, resize_camera
from .mxfp8 import BUNDLE_FILES, load_mxfp8
from .observation import ObservationBuffer
from .perceptual import VideoPerceptualLoss
from .rtc import chunk_spec
from .training import flow_loss, sample_actions
from .transformer import Motubrain2Transformer


class Motubrain2Policy(PreTrainedPolicy):
    """Joint video/action flow policy with frozen encoders and episode-local visual memory."""

    name = "motubrain2"
    config_class = Motubrain2Config
    config: Motubrain2Config
    requires_serial_rollouts = True
    _fsdp_wrap_modules = ["_Block"]
    _mxfp8 = False

    def __init__(
        self, config: Motubrain2Config, *, bundle: Path | None = None, dataset_stats=None, dataset_meta=None
    ):
        super().__init__(config)
        self._mxfp8 = config.mxfp8
        if self._mxfp8 and config.dtype not in (None, torch.bfloat16):
            raise ValueError("MXFP8 inference requires BF16 for unquantized weights")
        if self._mxfp8 and bundle is None and (not config.native_bundle or config.pretrained_path):
            raise ValueError("Load MXFP8 with Motubrain2Policy.from_pretrained or policy.native_bundle")
        source = bundle or config.pretrained_path or config.native_bundle
        self._bundle = Path(source) if source is not None else None
        if not config.architecture and self._bundle is not None:
            from .export import import_libero_config

            import_libero_config(config, self._bundle)
        if not config.architecture:
            raise ValueError("Declare policy.architecture or use an exported Motubrain 2.0 model")
        config.validate_features()
        self._sampling_recipe = config.checkpoint_sampling_recipe(self._bundle)
        self._camera_keys = config.camera_keys or {
            key.rsplit(".", 1)[-1]: key for key in config.image_features
        }
        config.camera_keys = self._camera_keys
        self._layout = None if config.controller_profile else ActionLayout(config)
        self._asset_dir = self._bundle / "assets" if self._bundle is not None else None
        config._asset_dir = self._asset_dir
        self._controller = None
        if config.controller_profile:
            if self._asset_dir is None:
                raise ValueError("Controller inference requires a policy package with assets/controller")
            self._controller = load_controller_profile(config, self._asset_dir)
        self._encoders: Motubrain2Encoders | None = None
        self._encoder_device: torch.device | None = None
        self._reference_precision = False
        self._encoder_offload = False
        self._generator: torch.Generator | None = None
        self._completed_inferences = 0
        if bundle is None and config.pretrained_path is None and config.native_bundle is not None:
            with torch.device("meta"):
                self.dit = Motubrain2Transformer(
                    config.architecture,
                    reference_inference=config.reference_inference or bool(config.inference_camera_areas),
                )
            self._load_weights(Path(config.native_bundle))
        else:
            self.dit = Motubrain2Transformer(
                config.architecture,
                reference_inference=config.reference_inference or bool(config.inference_camera_areas),
            )
        if config.dtype is not None and not self._mxfp8:
            self.dit.to(dtype=config.dtype)
        self._observations = self.make_observation_buffer()
        self._action_queue: deque[Tensor] = deque()
        self.init_rtc_processor()

    def _load_weights(self, bundle: Path) -> None:
        if self._mxfp8:
            load_mxfp8(self.dit, bundle / "mxfp8", device=self.config.device, recipe=self._sampling_recipe)
            self.eval()
            return
        state = load_file(bundle / "model.safetensors")
        names = checkpoint_key_map(state)
        self.dit.load_state_dict({name: state[key] for key, name in names.items()}, strict=True, assign=True)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config=None,
        revision=None,
        cache_dir=None,
        force_download=False,
        resume_download=None,
        proxies=None,
        local_files_only=False,
        token=None,
        device=None,
        strict=True,
        trust_remote_code: bool | None = None,
        mxfp8: bool | None = None,
        encoder_offload: bool | None = None,
        **kwargs,
    ) -> Self:
        if proxies:
            raise ValueError("Configure your Hugging Face Hub proxy in the environment")
        if config is not None and not isinstance(config, Motubrain2Config):
            raise ValueError("Expected a Motubrain 2.0 config")
        use_mxfp8 = mxfp8 if mxfp8 is not None else (config is not None and config.mxfp8)
        bundle = Path(pretrained_name_or_path)
        if not bundle.is_dir():
            if bundle.is_absolute():
                raise FileNotFoundError(bundle)
            bundle = Path(
                snapshot_download(
                    str(pretrained_name_or_path),
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                    token=token,
                    allow_patterns=[
                        "config.json",
                        *([f"mxfp8/{name}" for name in BUNDLE_FILES] if use_mxfp8 else ["model.safetensors"]),
                        "assets/**",
                        "config.yaml",
                        "libero_sampler.json",
                    ],
                )
            )
        if config is None:
            config = Motubrain2Config.from_pretrained(bundle, trust_remote_code=bool(trust_remote_code))
        elif trust_remote_code is not None:
            config = copy(config)
            config.trust_remote_code = trust_remote_code
        config.mxfp8 = use_mxfp8
        if encoder_offload is not None:
            config.encoder_offload = encoder_offload
        if device is not None:
            config.device = str(torch.device(device))
        # The released trunk is large. Allocate its storage only once, from safetensors.
        with torch.device("meta"):
            policy = cls(config, bundle=bundle, **kwargs)
        policy._load_weights(bundle)
        if use_mxfp8:
            return policy  # The MXFP8 loader already placed the inference weights on the requested device.
        return policy.to(device=config.device, dtype=config.dtype).eval()

    def _apply(self, fn, recurse=True):
        if not self._mxfp8:
            return super()._apply(fn, recurse)
        # Module.to(dtype=...) would otherwise silently cast FP8 weights and packed E8M0 scales.
        probe = self.dit.video_input[0].weight.new_empty(0, dtype=torch.bfloat16)
        if fn(probe).dtype != torch.bfloat16:
            raise ValueError("MXFP8 inference requires BF16 for unquantized weights")

        def preserve_quantized(tensor):
            if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                return fn(tensor.view(torch.uint8)).view(tensor.dtype)
            return fn(tensor)

        return super()._apply(preserve_quantized, recurse)

    def _save_pretrained(self, save_directory: Path) -> None:
        if self._mxfp8:
            raise ValueError("Package offline MXFP8 weights with lerobot-export-motubrain2 --mxfp8")
        save_policy_bundle(self, save_directory)

    def make_observation_buffer(self) -> ObservationBuffer:
        cfg = self.config
        return ObservationBuffer(
            self._camera_keys,
            num_frames=cfg.memory_frames,
            frame_stride=cfg.memory_stride,
            video_action_freq=cfg.video_action_freq,
            memory_frame_stride=cfg.memory_frame_stride,
        )

    def capture_observation(self, batch: dict[str, Any]) -> dict:
        return self._observations.capture(batch)

    def supports_rtc(self) -> bool:
        return True

    def chunk_inference_spec(self):
        cfg = self.config
        return chunk_spec(
            cfg.chunk_size, cfg.n_action_steps or cfg.chunk_size, cfg.rtc_config, cfg.rtc_training_max_delay
        )

    def init_rtc_processor(self) -> None:
        self.chunk_inference_spec()

    def reset(self) -> None:
        self._generator = None
        self._completed_inferences = 0
        self._action_queue.clear()
        self._observations.reset()

    @torch.no_grad()
    def _encode(
        self,
        views: dict[str, Tensor],
        tasks: list[str],
        *,
        per_camera: bool = False,
        encoder_offload: bool = False,
    ):
        cfg = self.config
        weight = next(self.dit.parameters())
        device = weight.device
        if (
            self._encoders is None
            or self._encoder_device != device
            or self._reference_precision != per_camera
            or self._encoder_offload != encoder_offload
        ):
            if self._asset_dir is None:
                raise ValueError("The model package must include its frozen encoder assets")
            if (self._asset_dir / "wan2.2/Wan2.2_VAE.pth").is_file() and not (
                self._asset_dir / "wan2.2/vae"
            ).is_dir():
                raise ValueError(
                    "Re-export the legacy Wan VAE using lerobot-export-motubrain2 on a compute node"
                )
            self._encoders = None  # Release frozen weights before switching device or precision.
            self._encoders = Motubrain2Encoders.from_assets(
                self._asset_dir,
                reference_precision=per_camera,
                encoder_offload=encoder_offload,
                geometry_layers=tuple(sorted(set(cfg.geometry_layer_map.values()))),
                geometry_image_size=cfg.geometry_image_size,
                text_max_length=cfg.architecture.get("caption_length", 4096),
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                device=device,
            )
            self._encoder_device = device
            self._reference_precision = per_camera
            self._encoder_offload = encoder_offload
        encoder = self._encoders
        history = cfg.memory_frames + int(bool(cfg.memory_frames))
        patch = cfg.architecture.get("patch_size", 1)
        videos, current = [], []
        for name in self._camera_keys:
            rgb = views[name]
            if rgb.ndim != 5 or rgb.shape[0] != len(tasks) or rgb.shape[2] != 3 or rgb.shape[1] <= history:
                raise ValueError(f"Expected aligned RGB [B,T,3,H,W] with a current frame for {name!r}")
            x = rgb.float()
            if rgb.is_floating_point():
                x = (255 * x).round()
            elif rgb.dtype != torch.uint8:
                raise ValueError("Camera inputs must contain uint8 or floating point RGB in [0,1]")
            if per_camera:
                if cfg.inference_camera_areas:
                    pixels = resize_camera(x, cfg.inference_camera_areas[name], 16 * patch)
                elif x.shape[-2:] != cfg.image_size:
                    pixels = (
                        F.interpolate(x.flatten(0, 1), cfg.image_size, mode="bicubic", align_corners=False)
                        .round()
                        .clamp(0, 255)
                        .unflatten(0, x.shape[:2])
                    )
                else:
                    pixels = x
                x = pixels.to(device) / 255 * 2 - 1
                current.append(x[:, history])
                levels = (torch.arange(256, dtype=torch.float64) / 255).float().mul_(2).sub_(1).to(device)
                x = levels[pixels.to(device=device, dtype=torch.long)]
            else:
                x = x.to(device)
                if x.shape[-2:] != cfg.image_size:
                    x = (
                        F.interpolate(
                            x.flatten(0, 1),
                            size=cfg.image_size,
                            mode=cfg.image_interpolation,
                            align_corners=False,
                        )
                        .unflatten(0, x.shape[:2])
                        .round()
                        .clamp(0, 255)
                    )
                x = x / 127.5 - 1
                current.append(x[:, history])
            x = x.transpose(1, 2)
            clip = encoder.encode_video(x[:, :, history:].contiguous())
            if history:
                clip = torch.cat([encoder.encode_video(x[:, :, :history].contiguous()), clip], dim=2)
            videos.append(rearrange(clip, "b c t (h p) (w q) -> b t h w (p q c)", p=patch, q=patch))

        conditions = None
        if cfg.geometry_layer_map:
            features = encoder.encode_geometry(current)
            conditions = {"geometry": {dst: features[src] for dst, src in cfg.geometry_layer_map.items()}}
        tokens = encoder.encode_text(tasks)
        lengths = [len(seq) for seq in tokens]
        text = pad_sequence(tokens, batch_first=True)
        mask = None
        if len(set(lengths)) > 1:
            mask = torch.arange(text.shape[1], device=device) < torch.tensor(lengths, device=device)[:, None]
        names = cfg.architecture.get("view_embed_names", [])
        view_ids = None
        if names and cfg.architecture.get("view_embed_mode", "additive") != "none":
            view_ids = torch.tensor([names.index(cam) for cam in self._camera_keys], device=device)
        return (
            videos if per_camera else torch.stack(videos, dim=1),
            text,
            {
                "text_mask": mask,
                "view_ids": view_ids,
                "action_conditions": conditions,
                "action_mask_concat": cfg.architecture.get("action_mask_concat", False),
            },
        )

    def _action_mask(self, batch: dict[str, Any], like: Tensor) -> Tensor:
        assert self._layout is not None
        key = self.config.action_mask_feature
        mask = (
            torch.ones_like(like, dtype=torch.bool)
            if key is None
            else batch[key].to(device=like.device, dtype=torch.bool)
        )
        if mask.ndim == 2:
            mask = mask[:, None, :].expand_as(like)
        if mask.shape != like.shape:
            raise ValueError("Expected action validity with shape [B,D] or [B,H,D]")
        if "action_is_pad" in batch:
            mask = mask & ~batch["action_is_pad"].to(device=like.device, dtype=torch.bool).unsqueeze(-1)
        return self._layout.mask(mask)

    @staticmethod
    def _tasks(batch, size):
        tasks = batch.get("task")
        tasks = [tasks] if isinstance(tasks, str) else tasks
        if (
            not isinstance(tasks, (list, tuple))
            or len(tasks) != size
            or not all(isinstance(task, str) and task.strip() for task in tasks)
        ):
            raise ValueError("Pass one task instruction per observation")
        return list(tasks)

    def _controller_inputs(
        self, batch: dict[str, Any], previous: Tensor | None, inference_delay: int | None, reference_rtc: bool
    ) -> tuple[Tensor, Tensor | None, int | None, dict[str, Tensor]]:
        assert self._controller is not None
        cfg = self.config
        use_anchor = (
            previous is not None and cfg.rtc_anchor_feature is not None and cfg.rtc_anchor_feature in batch
        )
        key = cfg.rtc_anchor_feature if use_anchor else "observation.state"
        pose = {}
        for name, feature, rank in (("state", key, 1), ("camera_extrinsic", cfg.extrinsic_feature, 2)):
            if feature is not None and feature in batch:
                value = torch.as_tensor(batch[feature]).detach().cpu()
                pose[name] = value.squeeze(0) if value.ndim == rank + 1 else value
        valid = self._controller.valid_mask(cfg.chunk_size)
        if previous is None:
            return valid, None, inference_delay, pose
        if previous.ndim == 3 and previous.shape[0] == 1:
            previous = previous[0]
        if (
            previous.ndim != 2
            or previous.shape[1] != self._controller.wire_dim
            or not previous.isfinite().all()
        ):
            raise ValueError("Expected a finite controller action prefix [K,D] or [1,K,D]")
        if use_anchor and (
            not len(previous)
            or pose["state"].shape != (self._controller.wire_dim,)
            or not pose["state"].isfinite().all()
        ):
            raise ValueError("RTC anchor must be a finite controller pose with future actions")
        if reference_rtc or (cfg.rtc_config and cfg.rtc_config.enabled and cfg.rtc_config.mode == "trained"):
            delay = 0 if inference_delay is None else inference_delay
            if type(delay) is not int or delay < 0:
                raise ValueError("inference_delay must be a nonnegative integer")
            inference_delay = min(delay, len(previous), cfg.chunk_size)
            previous = previous[:inference_delay]
            if not inference_delay:
                return valid, None, inference_delay, pose
        encoded, _ = self._controller.encode_constraint(previous.detach().cpu(), **pose)
        return valid, encoded.unsqueeze(0), inference_delay, pose

    def predict_action_chunk(
        self,
        batch: dict[str, Any],
        *,
        noise: Tensor | None = None,
        inference_delay: int | None = None,
        prev_chunk_left_over: Tensor | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
    ) -> Tensor:
        """Predict a chunk, optionally starting from model action noise of shape [B, action_dim, horizon]."""
        return self._predict_chunk(
            batch,
            noise=noise,
            inference_delay=inference_delay,
            prev_chunk_left_over=prev_chunk_left_over,
            seed=seed,
            num_inference_steps=num_inference_steps,
            return_outputs=False,
        )["decoded_action"]

    def predict_chunk_outputs(self, batch: dict[str, Any], **kwargs) -> dict[str, Tensor]:
        """Return batched video tokens, model actions, controller actions and their validity mask.

        Accepts the same noise, seed, step and RTC options as predict_action_chunk.
        """
        return self._predict_chunk(batch, return_outputs=True, **kwargs)

    @torch.no_grad()
    def _predict_chunk(
        self,
        batch: dict[str, Any],
        *,
        return_outputs: bool,
        noise: Tensor | None = None,
        inference_delay: int | None = None,
        prev_chunk_left_over: Tensor | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        cache_config = DiTCacheConfig.for_recipe(cfg, self._sampling_recipe)
        steps = cfg.inference_steps if num_inference_steps is None else num_inference_steps
        if type(steps) is not int or steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        if seed is None and cfg.increment_seed:
            seed = (cfg.seed or 0) + self._completed_inferences
        frames = self._observations.images(batch, require_capture=True)
        views = {}
        for name, images in frames.items():
            x = torch.from_numpy(images).reshape(-1, *images.shape[-3:])
            # Without Memory the current frame is the last delivered capture.
            if not cfg.memory_frames:
                x = x[-1:]
            views[name] = x.permute(0, 3, 1, 2).unsqueeze(0)
        per_camera = cfg.reference_inference or bool(cfg.inference_camera_areas)
        video, text, kwargs = self._encode(
            views, self._tasks(batch, 1), per_camera=per_camera, encoder_offload=cfg.encoder_offload
        )
        device = text.device
        if per_camera and seed is None and (self._generator is None or self._generator.device != device):
            self._generator = torch.Generator(device=device).manual_seed(
                cfg.seed if cfg.seed is not None else 0
            )
        previous = prev_chunk_left_over
        reference_rtc = cfg.reference_rtc and cfg.rtc_config is None
        if self._layout is not None:
            controller = text.new_empty(1, cfg.chunk_size, len(self._layout.indices))
            mask = self._action_mask(batch, controller)
            if previous is not None:
                previous = self._layout.encode(previous.to(device).float())
        else:
            valid, previous, inference_delay, pose = self._controller_inputs(
                batch, previous, inference_delay, reference_rtc
            )
            mask = valid.unsqueeze(0).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            sampled = sample_actions(
                self.dit,
                video,
                text,
                action_mask=mask,
                action_noise=noise,
                future_frames=cfg.chunk_size // (4 * cfg.video_action_freq),
                sampler=cfg.sampler,
                steps=steps,
                video_shift=cfg.video_shift,
                action_shift=cfg.action_shift,
                cfg_scale=cfg.cfg_scale,
                dit_cache=cache_config,
                video_steps=cfg.video_steps,
                patch_size=cfg.architecture.get("patch_size", 1),
                seed=seed if per_camera or seed is not None else cfg.seed,
                generator=self._generator if per_camera and seed is None else None,
                prev_chunk_left_over=previous,
                inference_delay=inference_delay,
                rtc_config=cfg.rtc_config,
                rtc_training_max_delay=cfg.rtc_training_max_delay,
                reference_rtc=reference_rtc,
                return_video=return_outputs,
                **kwargs,
            )
        outputs = {}
        if isinstance(sampled, tuple):
            actions, outputs["video"] = sampled
            outputs["action"] = actions
        else:
            actions = sampled
        if self._controller is not None:
            values, valid_wire = self._controller.decode(actions[0].float().cpu(), valid, **pose)
            if return_outputs:
                outputs["decoded_valid"] = valid_wire.unsqueeze(0).to(device)
            elif not valid_wire.all():
                raise ValueError("Controller output contains invalid waypoints")
            actions = values.float().unsqueeze(0).to(device)
        else:
            assert self._layout is not None
            actions = self._layout.decode(actions.float())
            if return_outputs:
                outputs["decoded_valid"] = mask[..., self._layout.indices]
                actions = actions.masked_fill(~outputs["decoded_valid"], 0)
        if not torch.isfinite(actions).all():
            raise ValueError("Motubrain 2.0 predicted a non-finite controller action")
        if cfg.increment_seed:
            self._completed_inferences += 1
        outputs["decoded_action"] = actions
        return outputs

    @torch.no_grad()
    def select_action(
        self, batch: dict[str, Any], *, noise: Tensor | None = None, seed: int | None = None
    ) -> Tensor:
        captured = self.capture_observation(batch)
        if not self._action_queue:
            actions = self.predict_action_chunk({**batch, **captured}, noise=noise, seed=seed)
            self._action_queue.extend(actions[:, : self.config.n_action_steps].unbind(1))
        return self._action_queue.popleft()

    def forward(self, batch: dict[str, Any], reduction: str = "mean"):
        cfg = self.config
        if self._layout is None:
            raise ValueError("Controller profiles are for inference; train with model-space actions")
        controller = batch[ACTION].float()
        if controller.ndim != 3 or controller.shape[1] != cfg.chunk_size:
            raise ValueError("Expected a full action chunk [B,chunk_size,D]")
        views = {name: batch[key] for name, key in self._camera_keys.items()}
        history = cfg.memory_frames + int(bool(cfg.memory_frames))
        if any(
            rgb.shape[1] != history + 1 + cfg.chunk_size // cfg.video_action_freq for rgb in views.values()
        ):
            raise ValueError(
                "Camera windows must include the configured Memory, current frame and future clip"
            )
        video, text, kwargs = self._encode(views, self._tasks(batch, len(controller)))
        if weights := cfg.perceptual_weights:
            encoders = self._encoders
            if encoders is None:
                raise RuntimeError("Perceptual training requires the frozen Wan VAE")
            if encoders.perceptual is None:
                encoders.perceptual = VideoPerceptualLoss.from_assets(
                    encoders.vae,
                    patch_size=cfg.architecture.get("patch_size", 1),
                    stats_dtype=encoders.dtype,
                    weights=weights,
                    vggt_weights=cfg.vggt_weights,
                    frame_ratio=cfg.perceptual_frame_ratio,
                )
            kwargs["perceptual_loss"] = encoders.perceptual
        prefix = 1 + (1 + cfg.memory_frames // 4 if history else 0)
        valid = []
        for key in self._camera_keys.values():
            pad = batch.get(key + "_is_pad")
            future = torch.ones(
                (len(controller), video.shape[2] - prefix), device=video.device, dtype=torch.bool
            )
            if pad is not None:
                future = ~pad[:, history + 1 :].to(device=video.device, dtype=torch.bool).reshape(
                    *future.shape, 4
                ).any(-1)
            valid.append(F.pad(future, (prefix, 0), value=True))
        with torch.autocast(video.device.type, dtype=torch.bfloat16, enabled=video.is_cuda):
            return flow_loss(
                self.dit,
                video,
                self._layout.encode(controller),
                text,
                action_mask=self._action_mask(batch, controller),
                prefix_frames=prefix,
                video_valid=torch.stack(valid, dim=1),
                reduction=reduction,
                rf_mu=cfg.rf_mu,
                rf_sigma=cfg.rf_sigma,
                action_rf_mu=cfg.action_rf_mu,
                action_weight=cfg.action_loss_weight,
                video_weight=cfg.video_loss_weight,
                cond_noise_prob=cfg.cond_noise_prob,
                cond_noise_range=cfg.cond_noise_range,
                rtc_training_max_delay=cfg.rtc_training_max_delay,
                **kwargs,
            )

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[tuple[str, torch.nn.Parameter]]:
        named = super().named_parameters(prefix, recurse, remove_duplicate)
        if not recurse or not remove_duplicate or not isinstance(self.dit, Motubrain2Transformer):
            yield from named
            return
        # Optimizer checkpoints index parameters by position. Keep that order for both
        # the policy preset and an explicitly configured optimizer.
        by_parameter = {parameter: name for name, parameter in named}
        for parameter in self.dit.optim_parameters():
            if parameter in by_parameter:
                yield by_parameter.pop(parameter), parameter
        for parameter, name in by_parameter.items():
            yield name, parameter

    def get_optim_params(self):
        return self.dit.optim_parameters()
