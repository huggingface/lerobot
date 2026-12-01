# Vendored from runwayml/praxis-1-oss at commit 8dad1a4 plus the canvas rule of the released DROID checkpoint,
# original path praxis/model.py.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import torch
from torch import Tensor, nn

from lerobot.policies.praxis.praxis_core import layers as _layers, nvtx as NV  # noqa: N812
from lerobot.policies.praxis.praxis_core.action_expert import ActionExpert, run_expert_on_taps_k
from lerobot.policies.praxis.praxis_core.backbone import VideoBackbone, build_backbone
from lerobot.policies.praxis.praxis_core.checkpoint import load_checkpoint, load_config, model_variant
from lerobot.policies.praxis.praxis_core.layers import to_device_async
from lerobot.policies.praxis.praxis_core.sampler import (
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
        ctx: dict | None = None,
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


class PraxisModel(nn.Module):
    """Video backbone plus action expert, loaded from a praxis checkpoint."""

    def __init__(self, backbone: VideoBackbone, expert: ActionExpert, config: dict) -> None:
        super().__init__()
        self.backbone = backbone
        self.action_expert = expert
        self.config = config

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

    @property
    def supports_context_cache(self) -> bool:
        """NVFP4 expert scales couple context rows to the current query rows."""
        return getattr(self, "routed_quantization", {}).get("format") != "nvfp4"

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
        oracle_video: Tensor | None = None,
        return_window: bool = False,
        skip_last_video: bool = False,
        ctx_cache: bool = True,
        overlap_expert: bool = True,
        pair_cfg: bool = False,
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
        * ``oracle_video`` (offline evaluation, ``praxis.eval``) holds the
          clean latents of all ``K'`` window chunks ``(1, 192, 6 K', h, w)``.
          Before each step the video state is set to
          ``(1 - t) * oracle_video + t * noise`` in float32 on the CPU, with
          the video noise of the call. Only the actions integrate: the
          actions read the true future video. The returned video is then
          ``oracle_video``.
        * ``return_window`` returns all ``K'`` chunks instead of the last,
          the video included: it turns ``skip_last_video`` off.
        * ``skip_last_video`` (default None: ``self.skip_last_video``, which
          is False unless set): the last step moves only
          the actions. Its guided pass runs without the video decoder, and its
          unguided pass runs only for action guidance, also without the
          decoder. The action expert reads only the encoder taps, and the
          guidance combine at scale 1.0 is the identity, so the actions keep
          their bits. The video comes back as None. A ``trace`` call and a
          ``return_window`` call run all passes.
        * ``ctx_cache=True``: the encoder computes the context tokens
          (registers, anchor, text, clean) once per guidance branch and later
          steps run only the query blocks of the noised tokens against the
          cached keys and values. The outputs keep their exact bits. Ignored
          when ``trace`` is set or routed experts use NVFP4. NVFP4 activation
          scales depend on all routed rows, including the noised tokens.
        * ``overlap_expert=True`` (guided): each step that runs both guidance
          branches runs both encoder passes first, then queues the decoder on
          the current stream and the two action-expert passes on a side CUDA
          stream beside it. Same kernels on the same inputs, so the same bits.
          Ignored when ``trace`` is set.
        * ``pair_cfg=True`` (with ``overlap_expert``): the two
          encoder passes run block by block in lockstep, and each
          mixture-of-experts layer reads its routed weights once for both
          (``EncoderTower.forward_chunk_causal_pair``). Same bits.

        Returns the video latent of the last chunk ``(1, 192, 6, h, w)`` (None
        with ``skip_last_video``) and its normalized action tokens
        ``(1, 6, A)``, float32. With ``return_window`` the shapes are
        ``(1, 192, 6 K', h, w)`` and ``(1, 6 K', A)``.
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

        if oracle_video is not None and oracle_video.shape != (1, c, kk * lat, h, w):
            raise ValueError(f"oracle video shape {tuple(oracle_video.shape)} does not match the window")
        x0_v = None if oracle_video is None else oracle_video.float().cpu()

        def probe(name: str, t: Tensor) -> None:
            if trace is not None:
                trace(name, t)

        noise_v = seeded_normal((1, c, kk * lat, h, w), seed, VIDEO_SALT)
        probe("noise.salt0", noise_v)
        noise_a = seeded_normal((kk * lat, a_dim), seed, ACTION_SALT)
        probe("noise.salt1", noise_a)
        ts = window_time_grid(settings.num_steps, settings.t_shift)
        probe("sampler.time_grid", torch.tensor(ts, dtype=torch.float64))
        with NV.op("sampler", "setup", mod="flow", block=None, pas="p"):
            xv = to_device_async(noise_v, dev)
            xa = to_device_async(noise_a, dev)
            anchor_m = anchor.to(dev, md)
            clean = torch.cat([z.to(dev, md) for z in cleans], dim=2) if d else None
            pro = pro.to(dev, torch.float32)
            text_c = text.to(dev, md)
            text_u = None if text_uncond is None else text_uncond.to(dev, md)
        backbone = cast(ChunkCausalBackbone, self.backbone)

        ctxs: dict[str, dict] | None = (
            {"cond": {}, "uncond": {}}
            if ctx_cache and self.supports_context_cache and trace is None
            else None
        )

        def expert(taps: ChunkCausalTaps, x_a: Tensor, t_cur: float, pas: str = "g") -> Tensor:
            with NV.op("sampler", "action_glue", mod="flow", block=None, pas=pas):
                a_t = torch.full((1, kk), t_cur, device=dev)
            with NV.ctx(mod="ae", **{"pass": pas, "block": "pre"}):
                y = run_expert_on_taps_k(
                    self.action_expert,
                    taps.taps,
                    taps.embeddings,
                    taps.rope_ids,
                    global_spans=taps.global_spans,
                    noised_span=taps.noised_span,
                    clean_span=taps.clean_span,
                    n_chunks=kk,
                    frames_per_chunk=taps.frames_per_chunk,
                    tokens_per_frame=taps.tokens_per_frame,
                    noised_actions=x_a[None],
                    action_t_per_chunk=a_t,
                    proprio_per_chunk=pro,
                )
            with NV.op("sampler", "action_glue", mod="flow", block=None, pas=pas):
                return y.float()[0]

        overlap = (
            overlap_expert
            and guided
            and trace is None
            and dev.type == "cuda"
            and hasattr(backbone, "encoder")
            and hasattr(backbone, "decoder")
        )
        side = torch.cuda.Stream(device=dev) if overlap else None

        def velocities_overlapped(
            x_v: Tensor, x_a: Tensor, t_cur: float, decode: bool, decode_u: bool
        ) -> tuple[Tensor | None, Tensor, Tensor | None, Tensor | None]:
            """Both guidance branches: encoders, then experts on ``side``
            beside the decoders on the current stream."""
            assert side is not None and text_u is not None
            enc, dec = backbone.encoder, backbone.decoder  # type: ignore[attr-defined]
            main = torch.cuda.current_stream(dev)
            with NV.op("sampler", "timestep_prep", mod="flow", block=None, pas="p"):
                t_trunk = torch.full((1, kk), t_cur, dtype=md, device=dev)
                noised = x_v.to(md)
            if pair_cfg:
                (cond_c, taps_c), (cond_u, taps_u) = enc.forward_chunk_causal_pair(
                    [
                        {
                            "text": text_in,
                            "anchor": anchor_m,
                            "clean": clean,
                            "noised": noised,
                            "timesteps": t_trunk,
                            "ctx": None if ctxs is None else ctxs[branch],
                        }
                        for text_in, branch in ((text_c, "cond"), (text_u, "uncond"))
                    ]
                )
            else:
                with NV.ctx(mod="enc", **{"pass": "g", "block": "pre"}):
                    cond_c, taps_c = enc.forward_chunk_causal(
                        text_c,
                        anchor_m,
                        clean,
                        noised,
                        t_trunk,
                        ctx=None if ctxs is None else ctxs["cond"],
                    )
                with NV.ctx(mod="enc", **{"pass": "u", "block": "pre"}):
                    cond_u, taps_u = enc.forward_chunk_causal(
                        text_u,
                        anchor_m,
                        clean,
                        noised,
                        t_trunk,
                        ctx=None if ctxs is None else ctxs["uncond"],
                    )
            side.wait_stream(main)
            # The decoder is queued first: the expert passes are launch-bound
            # (many small kernels, blocking host copies), so the host feeds
            # them while the decoder's long kernels run.
            if pair_cfg and _layers.PAIR_DEC and decode and decode_u:
                # Both decoder passes in lockstep, routed experts paired.
                v_c, v_u = dec.forward_chunk_causal_pair(
                    [{"noised": noised, "cond": cond, "timesteps": t_trunk} for cond in (cond_c, cond_u)]
                )
            else:
                with NV.ctx(mod="dec", **{"pass": "g", "block": "pre"}):
                    v_c = dec.forward_chunk_causal(noised, cond_c, t_trunk) if decode else None
                with NV.ctx(mod="dec", **{"pass": "u", "block": "pre"}):
                    v_u = dec.forward_chunk_causal(noised, cond_u, t_trunk) if decode_u else None
            with torch.cuda.stream(side):
                a_c = expert(taps_c, x_a, t_cur, "g")
                a_u = expert(taps_u, x_a, t_cur, "u") if act_uncond else None
            main.wait_stream(side)
            # Tensors made on one stream and used on the other.
            for t in (
                *taps_c.taps,
                taps_c.embeddings,
                *taps_u.taps,
                taps_u.embeddings,
                x_a,
                pro,
            ):
                t.record_stream(side)
            for t in (a_c, a_u):
                if t is not None:
                    t.record_stream(main)
            with NV.op("sampler", "velocity_cast", mod="flow", block=None, pas="p"):
                return (
                    None if v_c is None else v_c.float(),
                    a_c,
                    None if v_u is None else v_u.float(),
                    a_u,
                )

        def velocity(
            text_in: Tensor,
            x_v: Tensor,
            x_a: Tensor,
            t_cur: float,
            decode: bool,
            branch: str = "cond",
            act: bool = True,
        ) -> tuple[Tensor | None, Tensor | None]:
            probe("velocity.in.xt_v", x_v)
            probe("velocity.in.xt_a", x_a)
            probe("velocity.in.t_cur", torch.tensor(t_cur, dtype=torch.float64))
            t_trunk = torch.full((1, kk), t_cur, dtype=md, device=dev)
            out = backbone.forward_chunk_causal(
                text_in,
                anchor_m,
                clean,
                x_v.to(md),
                t_trunk,
                decode=decode,
                **({"ctx": ctxs[branch]} if ctxs is not None else {}),
            )
            v = None if out.velocity is None else out.velocity.float()
            if v is not None:
                probe("velocity.out.video", v)
            if not act:
                return v, None
            a = expert(out.taps, x_a, t_cur)
            probe("velocity.out.action", a)
            return v, a

        decode_uncond = trace is not None or float(settings.cfg_video_scale) != 1.0
        act_uncond = trace is not None or float(settings.cfg_scale) != 1.0
        skip_video = trace is None and not return_window and skip_last_video
        for step in range(settings.num_steps):
            t_cur, t_next = ts[step], ts[step + 1]
            NV.begin_euler(step)
            # the last step's video moves only the returned latent: skip its decoder
            video = not (skip_video and step == settings.num_steps - 1)
            if x0_v is not None:
                xv = ((1 - t_cur) * x0_v + t_cur * noise_v).to(dev)
            # The unguided pass runs only for a part that a guidance scale reads.
            uncond = guided and (video or act_uncond)
            if overlap and uncond:
                v, a, v_u, a_u = velocities_overlapped(xv, xa, t_cur, video, video and decode_uncond)
            else:
                probe("pass.marker", torch.tensor([step, 0]))
                v, a = velocity(text_c, xv, xa, t_cur, video)
                if uncond:
                    probe("pass.marker", torch.tensor([step, 1]))
                    v_u, a_u = velocity(
                        text_u,
                        xv,
                        xa,
                        t_cur,
                        video and decode_uncond,
                        "uncond",
                        act=act_uncond,
                    )
            if a is None or (video and v is None):
                raise RuntimeError(
                    f"the trunk pass of step {step} returned no "
                    f"{'actions' if a is None else 'video velocity'}"
                )
            if uncond:
                for kind, cond, unc, scale in (
                    ("video", v, v_u, settings.cfg_video_scale),
                    ("action", a, a_u, settings.cfg_scale),
                ):
                    if unc is None:  # the unguided video is not needed
                        continue
                    with NV.op("sampler", "cfg_combine", mod="flow", block=None, pas="p"):
                        out = guidance_combine(cond, unc, scale)
                    probe(f"cfg_combine.{kind}.cond", cond)
                    probe(f"cfg_combine.{kind}.uncond", unc)
                    probe(f"cfg_combine.{kind}.out", out)
                    if kind == "video":
                        v = out
                    else:
                        a = out
            dt = t_next - t_cur
            with NV.op("sampler", "euler_update", mod="flow", block=None, pas="p"):
                if video and v is not None:
                    xv = xv + dt * v
                xa = xa + dt * a
            NV.end_euler()
        if x0_v is not None:
            xv = x0_v.to(dev)
        probe("out.video", xv)
        probe("out.action", xa)
        if return_window:
            return xv, xa[None]
        with NV.op("sampler", "output", mod="flow", block=None, pas="p"):
            video_last = None if skip_video else xv[:, :, d * lat :].contiguous()
            actions = xa[d * lat :].contiguous()
        if video_last is not None:
            probe("out.video_last", video_last)
        probe("out.action_last", actions)
        return video_last, actions[None]
