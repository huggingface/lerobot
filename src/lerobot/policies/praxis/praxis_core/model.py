# Vendored from runwayml/praxis-1-oss at commit 8dad1a4, original path praxis/model.py, plus the canvas
# rule of the released DROID checkpoint, a8eb983 (the unguided pass skips the action expert without action
# guidance; no host synchronize) and the skip_last_video option of the sampler from bd0b693.
# Import paths are rewritten to the LeRobot package; the class PraxisPolicy of praxis.model
# is renamed PraxisModel here. Keep this file in sync with the upstream file.
"""The praxis policy: video backbone, action expert, autoencoder, text encoder.

One policy call denoises one chunk of the future: 6 video latents and 6 action
tokens (24 action rows at 15 Hz). The inputs are the task text, the window
anchor latent, up to three clean chunk latents of the executed past, and the
current arm pose. The backbone denoises the video. Each backbone step also
gives the hidden states ("taps") that the action expert reads to denoise the
actions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, cast

import torch
from torch import Tensor, nn

from .action_expert import ActionExpert, run_expert_on_taps_k
from .backbone import VideoBackbone, build_backbone
from .checkpoint import load_checkpoint, load_config, model_variant
from .layers import to_device_async
from .sampler import (
    ACTION_SALT,
    VIDEO_SALT,
    check_guidance,
    guidance_combine,
    seeded_normal,
    window_time_grid,
)

LAYOUTS = ("window_joint",)

TraceFn = Callable[[str, Tensor], None]
"""Optional probe ``(name, tensor)`` of the window joint sampler."""


class ChunkCausalTaps(Protocol):
    """The encoder features of one chunk-causal backbone call.

    ``global_spans`` maps ``register``, ``anchor`` and ``text`` to their
    ``(start, length)`` token range. ``noised_span`` and ``clean_span`` are
    the ranges of the noised window and of the clean copies (None for a
    window of one chunk). ``rope_ids`` are the ``(1, S)`` rotary positions of
    the encoder sequence.
    """

    taps: list[Tensor]
    embeddings: Tensor
    rope_ids: Tensor
    global_spans: Mapping[str, tuple[int, int]]
    noised_span: tuple[int, int]
    clean_span: tuple[int, int] | None
    frames_per_chunk: int
    tokens_per_frame: int


class ChunkCausalOutput(Protocol):
    velocity: Tensor | None
    taps: ChunkCausalTaps


class ChunkCausalBackbone(Protocol):
    """A backbone with the chunk-causal sequence of the checkpoint."""

    def forward_chunk_causal(
        self,
        text: Tensor,
        anchor: Tensor,
        clean: Tensor | None,
        noised: Tensor,
        timesteps: Tensor,
        decode: bool = True,
    ) -> ChunkCausalOutput: ...


@dataclass
class SamplerSettings:
    """Sampler settings of one policy call.

    The defaults are the recommended settings of the checkpoint.

    ``layout`` is ``window_joint``, the sampler of the checkpoint
    (chunk-causal backbone). The window holds the ``d + 1`` chunks up to the
    served one, all noised at the same time and integrated jointly, video and
    actions. It needs the ``euler`` solver and no expert-only sub-steps. See
    :meth:`PraxisModel.sample_window_joint`.

    ``cfg_scale`` and ``cfg_video_scale`` are the text guidance scales of the
    action velocity and of the video velocity. 1.0 turns guidance off. The
    guided and the unguided pass run one after the other, and the unguided
    pass uses the encoded blank caption of the checkpoint config with the
    same video and proprio inputs. ``cfg_batched`` has no effect.
    """

    num_steps: int = 2
    t_shift: float = 12.5
    solver: str = "euler"
    action_steps: int | None = None
    layout: str = "window_joint"
    cfg_scale: float = 1.0
    cfg_video_scale: float = 4.0
    cfg_batched: bool = False

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {self.layout!r}")
        check_guidance(self.cfg_scale, self.cfg_video_scale)
        if self.solver != "euler":
            raise ValueError("layout='window_joint' needs solver='euler'")
        if self.action_steps not in (None, self.num_steps):
            raise ValueError("layout='window_joint' has no expert-only sub-steps")

    @property
    def guided(self) -> bool:
        """True if text guidance is on (a scale is not 1.0)."""
        return check_guidance(self.cfg_scale, self.cfg_video_scale)


@dataclass(frozen=True)
class TrunkPlan:
    """Encoder taps and video produced before the current proprioception arrives."""

    taps: list[tuple[ChunkCausalTaps, ChunkCausalTaps | None]]
    video: Tensor | None  # None: planned with skip_last_video
    n_chunks: int
    seed: int
    settings: SamplerSettings


class PraxisModel(nn.Module):
    """Video backbone plus action expert, loaded from a praxis checkpoint."""

    def __init__(self, backbone: VideoBackbone, expert: ActionExpert, config: dict) -> None:
        super().__init__()
        self.backbone = backbone
        self.action_expert = expert
        self.config = config
        # True: the last Euler step of sample_window_joint moves only the actions
        # (no video decoder on that step); the sampler then returns no video.
        self.skip_last_video = False

    @classmethod
    def from_config(cls, config: dict) -> PraxisModel:
        """Build the model from a checkpoint config, with uninitialized weights.

        The modules go to the current default device. Use
        ``with torch.device("meta")`` to build the model without memory.
        """
        ex = cast(dict, config["action_expert"])
        backbone = build_backbone(cast(dict, config["backbone"]))
        # The variant fields of the trunk-rope expert (rope, global order,
        # attention, head_plus_zero, ...).
        variant_kwargs = model_variant(config).expert_kwargs()
        expert = ActionExpert(
            action_patch_dim=ex["action_patch_dim"],
            proprio_patch_dim=ex["proprio_patch_dim"],
            trunk_dim=ex["trunk_dim"],
            dim=ex["dim"],
            num_layers=ex["num_layers"],
            num_heads=ex["num_heads"],
            head_dim=ex["head_dim"],
            num_future_per_chunk=ex["num_future_per_chunk"],
            max_chunks=ex["max_chunks"],
            max_action_tokens=ex["max_action_tokens"],
            tap_norm=ex["tap_norm"],
            clean_only_conditioning=ex["clean_only_conditioning"],
            **variant_kwargs,
        )
        return cls(backbone, expert, config)

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | torch.device = "cuda") -> PraxisModel:
        """Build the model from ``config.json`` and load the weights strictly."""
        with torch.device("meta"):
            model = cls.from_config(load_config(path))
        load_checkpoint(model, path, device=str(device), assign=True)
        return model.eval().requires_grad_(False)

    @property
    def dtype(self) -> torch.dtype:
        return self.backbone.encoder.registers.dtype

    @property
    def device(self) -> torch.device:
        return self.backbone.encoder.registers.device

    @torch.no_grad()
    def sample_window_joint(
        self,
        text: Tensor,
        text_uncond: Tensor | None,
        anchor: Tensor,
        cleans: list[Tensor],
        proprio_all: Tensor,
        seed: int,
        settings: SamplerSettings,
        trace: TraceFn | None = None,
        skip_last_video: bool | None = None,
    ) -> tuple[Tensor | None, Tensor]:
        """Denoise the window of the chunk at depth ``d = len(cleans)`` jointly.

        The sampler of the checkpoint (layout ``window_joint``). The
        window holds ``K' = d + 1`` chunks: the clean copies of the ``d``
        context chunks and ``K'`` noised chunks, all at the same time ``t``.
        Each step makes one backbone call on the whole window and one expert
        call on its taps, and moves the video and the actions of every chunk
        with one Euler step. Only the last chunk is returned. The noised
        history chunks start from their own noise and are dropped.

        * ``text`` is ``(1, S, 2048)``. ``text_uncond`` is the encoded blank
          caption of the unguided pass. Guidance needs it. The unguided pass
          keeps every other input.
        * ``anchor`` is ``(1, 192, 1, h, w)``, each clean chunk
          ``(1, 192, 6, h, w)``. ``proprio_all`` holds the normalized boundary
          pose of each chunk ``(1, K', P)`` float32, current pose last.
        * The noise is float32 from :func:`praxis.sampler.seeded_normal` on the
          CPU: the video ``(1, 192, 6 K', h, w)`` with :data:`VIDEO_SALT` and
          the actions ``(6 K', A)`` with :data:`ACTION_SALT`.
        * The grid is :func:`praxis.sampler.window_time_grid` (float64). The
          states stay float32 and enter the models in the model dtype. The
          step is ``x + (t_next - t_cur) * v`` with a Python float step.
        * ``trace`` receives the intermediate tensors by name.
        * ``skip_last_video`` (default None: ``self.skip_last_video``, which
          is False unless set): the last step moves only the actions. Its
          guided pass runs without the video decoder, and its unguided pass
          runs only for action guidance, also without the decoder. The action
          expert reads only the encoder taps, and the guidance combine at
          scale 1.0 is the identity, so the actions keep their bits. The video
          comes back as None. A ``trace`` call runs all passes.

        Returns the video latent of the last chunk ``(1, 192, 6, h, w)`` (None
        with ``skip_last_video``) and its normalized action tokens
        ``(1, 6, A)``, float32.
        """
        if settings.layout != "window_joint":
            raise ValueError(f"layout {settings.layout!r} is not 'window_joint'")
        guided = settings.guided
        if guided and text_uncond is None:
            raise ValueError("text guidance needs the encoded blank caption")
        dev, md = self.device, self.dtype
        lat = int(self.config["chunking"]["latents_per_chunk"])
        max_chunks = int(self.config["chunking"]["n_chunks"])
        d = len(cleans)
        kk = d + 1
        if kk > max_chunks:
            raise ValueError(f"depth {d} is out of range for {max_chunks} chunks")
        pro = proprio_all if proprio_all.ndim == 3 else proprio_all[None]
        if pro.shape[:2] != (1, kk):
            raise ValueError(f"proprio_all {tuple(pro.shape)} for {kk} chunks")
        a_dim = int(self.config["action_expert"]["action_patch_dim"])
        c, h, w = anchor.shape[1], anchor.shape[3], anchor.shape[4]

        def probe(name: str, t: Tensor) -> None:
            if trace is not None:
                trace(name, t)

        noise_v = seeded_normal((1, c, kk * lat, h, w), seed, VIDEO_SALT)
        probe("noise.salt0", noise_v)
        noise_a = seeded_normal((kk * lat, a_dim), seed, ACTION_SALT)
        probe("noise.salt1", noise_a)
        ts = window_time_grid(settings.num_steps, settings.t_shift)
        probe("sampler.time_grid", torch.tensor(ts, dtype=torch.float64))
        xv = to_device_async(noise_v, dev)
        xa = to_device_async(noise_a, dev)
        anchor_m = anchor.to(dev, md)
        clean = torch.cat([z.to(dev, md) for z in cleans], dim=2) if d else None
        pro = pro.to(dev, torch.float32)
        text_c = text.to(dev, md)
        text_u = None if text_uncond is None else text_uncond.to(dev, md)
        backbone = cast(ChunkCausalBackbone, self.backbone)

        def velocity(
            text_in: Tensor,
            x_v: Tensor,
            x_a: Tensor,
            t_cur: float,
            decode: bool,
            act: bool = True,
        ) -> tuple[Tensor | None, Tensor | None]:
            probe("velocity.in.xt_v", x_v)
            probe("velocity.in.xt_a", x_a)
            probe("velocity.in.t_cur", torch.tensor(t_cur, dtype=torch.float64))
            t_trunk = torch.full((1, kk), t_cur, dtype=md, device=dev)
            out = backbone.forward_chunk_causal(text_in, anchor_m, clean, x_v.to(md), t_trunk, decode=decode)
            v = None if out.velocity is None else out.velocity.float()
            if v is not None:
                probe("velocity.out.video", v)
            if not act:
                return v, None
            a = self._action_velocity(out.taps, x_a, pro, t_cur, kk)
            probe("velocity.out.action", a)
            return v, a

        # The unguided pass computes only what a guidance scale reads: its
        # video with cfg_video_scale != 1, its actions with cfg_scale != 1.
        # guidance_combine returns the guided velocity at scale 1.0, so a
        # skipped part changes no bit. A trace keeps both parts.
        decode_uncond = trace is not None or float(settings.cfg_video_scale) != 1.0
        act_uncond = trace is not None or float(settings.cfg_scale) != 1.0
        skip = self.skip_last_video if skip_last_video is None else skip_last_video
        # The skip serves callers that read no video: a trace keeps the decoder.
        skip_video = trace is None and bool(skip)
        for step in range(settings.num_steps):
            t_cur, t_next = ts[step], ts[step + 1]
            # the last step's video moves only the returned latent: skip its decoder
            video = not (skip_video and step == settings.num_steps - 1)
            probe("pass.marker", torch.tensor([step, 0]))
            v, a = velocity(text_c, xv, xa, t_cur, video)
            if a is None or (video and v is None):
                raise RuntimeError(
                    f"the trunk pass of step {step} returned no {'actions' if a is None else 'video velocity'}"
                )
            # The unguided pass runs only for a part that a guidance scale reads.
            if guided and (video or act_uncond):
                if text_u is None:
                    raise RuntimeError("guided sampling needs text_uncond")
                probe("pass.marker", torch.tensor([step, 1]))
                v_u, a_u = velocity(text_u, xv, xa, t_cur, video and decode_uncond, act=act_uncond)
                for kind, cond, unc, scale in (
                    ("video", v, v_u, settings.cfg_video_scale),
                    ("action", a, a_u, settings.cfg_scale),
                ):
                    if unc is None or cond is None:  # a part not needed
                        continue
                    out = guidance_combine(cond, unc, scale)
                    probe(f"cfg_combine.{kind}.cond", cond)
                    probe(f"cfg_combine.{kind}.uncond", unc)
                    probe(f"cfg_combine.{kind}.out", out)
                    if kind == "video":
                        v = out
                    else:
                        a = out
            dt = t_next - t_cur
            if video and v is not None:
                xv = xv + dt * v
            xa = xa + dt * a
        probe("out.video", xv)
        probe("out.action", xa)
        video_last = None if skip_video else xv[:, :, d * lat :].contiguous()
        actions = xa[d * lat :].contiguous()
        if video_last is not None:
            probe("out.video_last", video_last)
        probe("out.action_last", actions)
        return video_last, actions[None]

    def _action_velocity(
        self,
        taps: ChunkCausalTaps,
        actions: Tensor,
        proprio: Tensor,
        time: float,
        n_chunks: int,
    ) -> Tensor:
        return run_expert_on_taps_k(
            self.action_expert,
            taps.taps,
            taps.embeddings,
            taps.rope_ids,
            global_spans=taps.global_spans,
            noised_span=taps.noised_span,
            clean_span=taps.clean_span,
            n_chunks=n_chunks,
            frames_per_chunk=taps.frames_per_chunk,
            tokens_per_frame=taps.tokens_per_frame,
            noised_actions=actions[None],
            action_t_per_chunk=torch.full((1, n_chunks), time, device=self.device),
            proprio_per_chunk=proprio,
        ).float()[0]

    @torch.no_grad()
    def plan_window_joint(
        self,
        text: Tensor,
        text_uncond: Tensor | None,
        anchor: Tensor,
        cleans: list[Tensor],
        seed: int,
        settings: SamplerSettings,
        skip_last_video: bool | None = None,
    ) -> TrunkPlan:
        """Run the video Euler steps that depend only on the completed camera window.

        Adapted from the precompute in runwayml/praxis-1-oss at bd0b693. The
        action expert evaluates the saved taps with current proprioception
        in :meth:`finish_window_joint`.

        The passes are those of :meth:`sample_window_joint` without a trace.
        ``skip_last_video`` (default None: ``self.skip_last_video``) has the
        meaning it has there: the last step runs without the video decoder,
        and its unguided pass runs only for action guidance. The actions keep
        their bits, and the plan has no video (None).
        """
        n_chunks = len(cleans) + 1
        chunking = self.config["chunking"]
        if n_chunks > int(chunking["n_chunks"]):
            raise ValueError(f"Invalid window depth {n_chunks - 1}")
        guided = settings.guided
        if guided and text_uncond is None:
            raise ValueError("Text guidance needs the encoded blank caption")
        latents = int(chunking["latents_per_chunk"])
        device, dtype = self.device, self.dtype
        channels, height, width = anchor.shape[1], anchor.shape[3], anchor.shape[4]
        video = seeded_normal((1, channels, n_chunks * latents, height, width), seed, VIDEO_SALT).to(
            device, non_blocking=True
        )
        anchor = anchor.to(device, dtype)
        clean = torch.cat([z.to(device, dtype) for z in cleans], dim=2) if cleans else None
        text = text.to(device, dtype)
        uncond = text_uncond.to(device, dtype) if guided and text_uncond is not None else None
        backbone = cast(ChunkCausalBackbone, self.backbone)
        steps = window_time_grid(settings.num_steps, settings.t_shift)
        skip = bool(self.skip_last_video if skip_last_video is None else skip_last_video)
        # The unguided pass computes only what a guidance scale reads, as in sample_window_joint.
        decode_uncond = float(settings.cfg_video_scale) != 1.0
        act_uncond = float(settings.cfg_scale) != 1.0
        taps = []
        for step, (t_cur, t_next) in enumerate(zip(steps[:-1], steps[1:], strict=True)):
            # the last step's video moves only the returned latent: skip its decoder
            decode = not (skip and step == settings.num_steps - 1)
            timestep = torch.full((1, n_chunks), t_cur, dtype=dtype, device=device)
            noised = video.to(dtype)
            cond = backbone.forward_chunk_causal(text, anchor, clean, noised, timestep, decode=decode)
            if decode and cond.velocity is None:
                raise RuntimeError("The conditional backbone pass did not return a video velocity")
            velocity = None if cond.velocity is None else cond.velocity.float()
            uncond_taps = None
            if uncond is not None and (decode or act_uncond):
                other = backbone.forward_chunk_causal(
                    uncond, anchor, clean, noised, timestep, decode=decode and decode_uncond
                )
                if velocity is not None and other.velocity is not None:
                    velocity = guidance_combine(velocity, other.velocity.float(), settings.cfg_video_scale)
                if act_uncond:
                    uncond_taps = other.taps
            taps.append((cond.taps, uncond_taps))
            if velocity is not None:
                video = video + (t_next - t_cur) * velocity
        video_last = None if skip else video[:, :, -latents:].contiguous()
        return TrunkPlan(taps, video_last, n_chunks, seed, replace(settings))

    @torch.no_grad()
    def finish_window_joint(self, plan: TrunkPlan, proprio_all: Tensor) -> tuple[Tensor | None, Tensor]:
        """Denoise the actions using the planned video passes and current proprioception.

        The video is None if the plan skipped the last video step.
        """
        n_chunks = plan.n_chunks
        proprio = proprio_all if proprio_all.ndim == 3 else proprio_all[None]
        if proprio.shape[:2] != (1, n_chunks):
            raise ValueError(f"proprio_all {tuple(proprio.shape)} for {n_chunks} chunks")
        proprio = proprio.to(self.device, torch.float32)
        latents = int(self.config["chunking"]["latents_per_chunk"])
        action_dim = int(self.config["action_expert"]["action_patch_dim"])
        actions = seeded_normal((n_chunks * latents, action_dim), plan.seed, ACTION_SALT).to(
            self.device, non_blocking=True
        )
        settings = plan.settings
        steps = window_time_grid(settings.num_steps, settings.t_shift)
        for (cond, uncond), t_cur, t_next in zip(plan.taps, steps[:-1], steps[1:], strict=True):
            velocity = self._action_velocity(cond, actions, proprio, t_cur, n_chunks)
            if uncond is not None:
                unguided = self._action_velocity(uncond, actions, proprio, t_cur, n_chunks)
                velocity = guidance_combine(velocity, unguided, settings.cfg_scale)
            actions = actions + (t_next - t_cur) * velocity
        return plan.video, actions[-latents:].contiguous()[None]
