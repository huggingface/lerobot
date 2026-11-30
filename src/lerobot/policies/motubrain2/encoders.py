"""Frozen, local-only encoders used for both Motubrain 2.0 training and inference."""

import math
from collections.abc import Sequence
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.utils.import_utils import require_package

from .geometry import DA3Backbone

if TYPE_CHECKING:
    from .perceptual import VideoPerceptualLoss


_text_precision_lock = RLock()


def resize_camera(clip: Tensor, area: int, multiple: int) -> Tensor:
    """Preserve aspect ratio near the pixel budget, then bottom-align a whole-patch crop."""
    h, w = clip.shape[-2:]
    scale = math.sqrt(area / (h * w))
    candidates = []
    for axis, length in enumerate((w, h)):
        ideal = length * scale / multiple
        for count in {max(1, math.floor(ideal)), max(1, math.ceil(ideal))}:
            fixed = multiple * count
            other = math.floor(fixed * (h if axis == 0 else w) / length + 0.5)
            rh, rw = (other, fixed) if axis == 0 else (fixed, other)
            ch, cw = rh - rh % multiple, rw - rw % multiple
            if min(ch, cw):
                pixels = rh * rw
                crop = ch * cw
                candidates.append(
                    ((abs(pixels - area), pixels - crop, abs(crop - area), pixels), rh, rw, ch, cw)
                )
    if not candidates:
        raise ValueError("Camera aspect ratio is incompatible with its area and patch size")
    _, rh, rw, ch, cw = min(candidates, key=lambda candidate: candidate[0])
    if (rh, rw) != (h, w):
        clip = (
            F.interpolate(clip.flatten(0, 1).float(), (rh, rw), mode="bicubic", align_corners=False)
            .round()
            .clamp(0, 255)
            .unflatten(0, clip.shape[:2])
        )
    left = (rw - cw) // 2
    return clip[..., rh - ch :, left : left + cw].contiguous()


class _WanChannelNorm(nn.Module):
    """Preserve Wan training's channel normalization under autocast, including the scale multiply."""

    def __init__(self, norm):
        super().__init__()
        self.dim = 1 if norm.channel_first else -1
        self.scale = norm.scale
        self.gamma = norm.gamma
        self.bias = norm.bias

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=self.dim) * self.scale * self.gamma + self.bias


def _load_wan_vae(directory: Path, *, reference_precision: bool = False):
    require_package("diffusers", extra="motubrain2")
    from diffusers import AutoencoderKLWan
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    vae, info = AutoencoderKLWan.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete Wan2.2 weights: {info}")
    if (
        vae.config.z_dim != 48
        or vae.config.scale_factor_spatial != 16
        or vae.config.scale_factor_temporal != 4
    ):
        raise ValueError("Motubrain 2.0 requires the 48-channel, 4x16x16 Wan2.2 VAE")

    vae.enable_slicing()  # The reference VAE encodes one video at a time.

    # Diffusers 0.39 casts the normalized activation back to BF16 before multiplying by scale.
    if reference_precision:
        return vae
    for name, module in vae.encoder.named_modules():
        if isinstance(module, WanRMS_norm):
            vae.encoder.set_submodule(name, _WanChannelNorm(module))
    return vae


class Motubrain2Encoders:
    """Bundle-owned assets. Only the policy's DiT belongs in its optimizer and state dictionary."""

    def __init__(
        self,
        vae,
        tokenizer,
        text,
        geometry,
        geometry_image_size,
        text_max_length,
        device,
        dtype,
        *,
        reference_precision=False,
        encoder_offload=False,
    ):
        self.vae = vae.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.text = text.eval().requires_grad_(False)
        self.geometry = geometry.eval().requires_grad_(False) if geometry is not None else None
        self.geometry_image_size = tuple(geometry_image_size)
        self.text_max_length = text_max_length
        self.dtype = dtype
        self.reference_precision = reference_precision
        self.perceptual: VideoPerceptualLoss | None = None
        self.encoder_offload = encoder_offload
        self.to(device)
        if encoder_offload:
            self._enable_offload()

    @classmethod
    def from_assets(
        cls,
        assets: Path,
        *,
        geometry_layers: tuple[int, ...] = (),
        reference_precision: bool = False,
        encoder_offload: bool = False,
        geometry_image_size: tuple[int, int] = (392, 392),
        text_max_length: int = 4096,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ):
        if encoder_offload and torch.device(device).type != "cuda":
            raise ValueError("encoder_offload requires a CUDA policy device")
        require_package("transformers", extra="motubrain2")
        from transformers import AutoTokenizer, T5GemmaConfig, T5GemmaEncoderModel

        assets = Path(assets)
        vae = _load_wan_vae(assets / "wan2.2" / "vae", reference_precision=reference_precision)

        text_dir = assets / "t5_gemma_model_9b"
        tokenizer = AutoTokenizer.from_pretrained(text_dir, local_files_only=True)
        config = T5GemmaConfig.from_pretrained(text_dir, local_files_only=True)
        config.is_encoder_decoder = False
        text, info = T5GemmaEncoderModel.from_pretrained(
            text_dir,
            config=config,
            dtype=dtype,
            attn_implementation="eager",
            use_safetensors=True,
            local_files_only=True,
            output_loading_info=True,
        )
        # The released T5Gemma checkpoint also contains a decoder and language-model head.
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete T5Gemma encoder weights: {info}")
        geometry = (
            DA3Backbone.from_assets(assets / "da3", tuple(geometry_layers)) if geometry_layers else None
        )
        return cls(
            vae,
            tokenizer,
            text,
            geometry,
            geometry_image_size,
            text_max_length,
            device,
            dtype,
            reference_precision=reference_precision,
            encoder_offload=encoder_offload,
        )

    def _enable_offload(self) -> None:
        from .offload import with_cpu_weights

        def device():
            return self.device

        self.encode_video = with_cpu_weights(self.encode_video, device, self.vae.encoder, self.vae.quant_conv)
        if self.geometry is not None:
            self.encode_geometry = with_cpu_weights(self.encode_geometry, device, self.geometry)
        encoder = self.text.encoder
        for block in (encoder.embed_tokens, encoder.rotary_emb, *encoder.layers, encoder.norm):
            block.forward = with_cpu_weights(block.forward, device, block)

    def to(self, device: str | torch.device):
        device = torch.device(device)
        if self.encoder_offload and device.type != "cuda":
            raise ValueError("encoder_offload requires a CUDA policy device")
        self.device = device
        storage = "cpu" if self.encoder_offload else device
        self.vae.to(storage)  # Keep FP32 parameter storage with mixed-precision VAE convolutions.
        self.text.to(storage)  # Transformers keeps rotary frequencies in FP32.
        if self.geometry is not None:
            self.geometry.to(storage, dtype=self.dtype)
        if self.perceptual is not None:
            self.perceptual.to(self.device)
        return self

    @torch.no_grad()
    def encode_video(self, video: Tensor) -> Tensor:
        """Encode [-1, 1] RGB [B,3,1+4k,H,W] to FP32 [B,48,1+k,H/16,W/16]."""
        if (
            video.ndim != 5
            or video.shape[1] != 3
            or video.shape[2] % 4 != 1
            or any(v % 16 for v in video.shape[-2:])
        ):
            raise ValueError("Wan2.2 requires [B,3,1+4k,H,W] with H and W divisible by 16")
        video = video.to(self.device, dtype=self.dtype)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            latents = self.vae.encode(video).latent_dist.mode()
            mean = torch.as_tensor(self.vae.config.latents_mean, dtype=self.dtype, device=self.device)
            std = torch.as_tensor(self.vae.config.latents_std, dtype=self.dtype, device=self.device)
            inv_std = std.float().reciprocal() if self.reference_precision else 1.0 / std
            return ((latents - mean.view(1, -1, 1, 1, 1)) * inv_std.view(1, -1, 1, 1, 1)).float()

    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> list[Tensor]:
        """Return [tokens,hidden_size] per task, using the tokenizer's native special tokens and no padding."""
        if isinstance(prompts, str):
            raise TypeError("Pass one task string per sample")
        embeddings = []
        with _text_precision_lock:
            previous_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                # RawPolicy runs T5Gemma matmuls in FP32 with BF16 weights on CUDA.
                with torch.autocast(
                    self.device.type,
                    dtype=torch.float32,
                    enabled=self.reference_precision and self.device.type == "cuda",
                ):
                    for prompt in prompts:
                        tokens = self.tokenizer(
                            prompt, truncation=True, max_length=self.text_max_length, return_tensors="pt"
                        )
                        embeddings.append(
                            self.text(
                                input_ids=tokens.input_ids.to(self.device),
                                attention_mask=tokens.attention_mask.to(self.device),
                            ).last_hidden_state[0]
                        )
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        return embeddings

    @torch.no_grad()
    def encode_geometry(self, frames: Sequence[Tensor]) -> dict[int, Tensor]:
        """Encode ordered [-1, 1] cameras [B,3,H,W] to {source_layer: [B,views*patches,1024]}."""
        if self.geometry is None:
            return {}
        if not frames or any(frame.ndim != 4 or frame.shape[1] != 3 for frame in frames):
            raise ValueError("DA3 requires a sequence of [B,3,H,W] camera tensors")
        with torch.autocast(self.device.type, enabled=False):
            images = torch.stack(
                [
                    F.interpolate(
                        frame.to(self.device, dtype=torch.float32),
                        self.geometry_image_size,
                        mode="bilinear",
                        align_corners=False,
                    )
                    for frame in frames
                ],
                dim=1,
            )
            rgb = (images + 1) * 0.5
            mean = rgb.new_tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1)
            std = rgb.new_tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1)
            return self.geometry(((rgb - mean) / std).to(self.dtype))
