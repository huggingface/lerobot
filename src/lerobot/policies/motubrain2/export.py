"""Package a Motubrain 2.0 checkpoint and its frozen encoders for standalone LeRobot use."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import draccus
import torch
import yaml
from safetensors import safe_open

from lerobot.configs.types import FeatureType, PolicyFeature

from .actions import ActionLayout, load_controller_profile
from .configuration_motubrain2 import Motubrain2Config, architecture_type
from .convert_checkpoint import checkpoint_key_map, convert_checkpoint
from .mxfp8 import BUNDLE_FILES
from .processor_motubrain2 import make_motubrain2_pre_post_processors
from .reference.actions import RobotActionProfile
from .transformer import Motubrain2Transformer


class _TrainingSnapshot(yaml.SafeLoader):
    """Legacy training snapshots contain tagged objects unrelated to the DiT."""


_TrainingSnapshot.add_constructor("tag:yaml.org,2002:python/tuple", yaml.SafeLoader.construct_sequence)
_TrainingSnapshot.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


def _read_architecture(cfg: Motubrain2Config, path: Path) -> None:
    # The SafeLoader subclass above accepts legacy tuple tags and discards other Python tags.
    snapshot = yaml.load(path.read_text(), Loader=_TrainingSnapshot)  # nosec B506
    model = dict(snapshot["model"])
    if architecture_type(model.pop("type", "motubrain2")) != "motubrain2":
        raise ValueError("Expected a motubrain2 training snapshot")
    if not model.get("action_dim"):
        raise ValueError("Training YAML is missing model.action_dim")
    model.pop("action_loss_weight", None)
    model.pop("p_uncond", None)
    for key in ("action_component_weights", "action_norm_path", "action_norm_dims", "action_component_sizes"):
        if model.pop(key, None):
            raise ValueError(
                f"Convert {key} explicitly to the portable action layout and supply --policy-config"
            )
    model.pop("action_norm_eps", None)
    model.pop("a_in_channels", None)
    cfg.architecture = model
    noise = snapshot.get("noise_scheduler", {})
    cfg.video_shift = noise.get("timeshift", cfg.video_shift)
    for step in snapshot.get("data", {}).get("batch_preprocessors", []):
        if not isinstance(step, dict):
            continue
        if "layer_map" in step:
            cfg.geometry_layer_map = dict(step["layer_map"])
            cfg.geometry_image_size = tuple(step["image_size"])


def import_libero_config(cfg: Motubrain2Config, bundle: Path) -> None:
    preset = bundle / "libero_sampler.json"
    if not preset.is_file():
        raise ValueError(
            "This package needs a declarative Motubrain 2.0 architecture. Re-export with --policy-config."
        )
    _read_architecture(cfg, bundle / "config.yaml")
    _set_sampler(cfg, json.loads(preset.read_text()))


def _set_sampler(cfg, sampler):
    if sampler not in ("euler", "cm4"):
        raise ValueError("LIBERO sampler must be euler or cm4")
    cfg.sampler, cfg.inference_steps = sampler, 4 if sampler == "cm4" else 30


def _benchmark_config(name: str) -> Motubrain2Config:
    """Inference contracts for the published EBench EMA and LIBERO-Plus student."""
    if name not in {"ebench", "libero-plus"}:
        raise ValueError(f"Unknown Motubrain 2.0 benchmark {name!r}")
    libero = name == "libero-plus"
    cameras = (
        ("cam_high", "cam_right_wrist")
        if libero
        else ("cam_left_wrist", "cam_high", "cam_right_wrist", "cam_high_original")
    )
    sources = cameras if libero else ("cam_left_wrist", "cam_overlook", "cam_right_wrist", "cam_high")
    keys = {name: f"observation.images.{src}" for name, src in zip(cameras, sources, strict=True)}
    size = (512, 512) if libero else (480, 640)
    return Motubrain2Config(
        dtype=torch.bfloat16,
        reference_inference=True,
        camera_keys=keys,
        input_features={
            **{key: PolicyFeature(FeatureType.VISUAL, (3, *size)) for key in keys.values()},
            **({} if libero else {"observation.state": PolicyFeature(FeatureType.STATE, (19,))}),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7 if libero else 19,))},
        controller_profile=None if libero else "profile.json",
        n_action_steps=12 if libero else None,
        inference_camera_areas={}
        if libero
        else {cam: 30000 if "wrist" in cam else 120000 for cam in cameras},
        image_size=size,
        chunk_size=24 if libero else 36,
        video_action_freq=2 if libero else 3,
        memory_frames=4,
        memory_frame_stride=3,
        sampler="cm4" if libero else "euler",
        inference_steps=4 if libero else 30,
    )


def _read_benchmark_architecture(cfg: Motubrain2Config, path: Path) -> None:
    """Read ModelConfig from the released benchmark snapshot next to its weights."""
    model = json.loads(path.read_text())
    names = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    if "cam_high_original" in cfg.camera_keys:
        names.append("cam_high_original")
    if (model["time_dim"], model["video_rope"], model["action_rope"], model["rope_base"]) != (
        256,
        [32, 48, 48],
        32,
        256,
    ) or model["view_count"] != len(names):
        raise ValueError("The checkpoint rotary, time or camera layout differs from the benchmark preset")
    layers = [i + 1 for i in model["feature_layers"]]
    cfg.geometry_image_size = (336, 448) if len(names) == 4 else (392, 392)
    cfg.geometry_layer_map = {i: i for i in layers}
    cfg.architecture = {
        "patch_size": 1,
        "hidden_size": model["width"],
        "hidden_size_per_attention_head": model["width"] // model["heads"],
        "ffn_hidden_size": model["ffn_dim"],
        "num_attention_heads": model["heads"],
        "num_layers": model["depth"],
        "caption_length": model["null_text_length"],
        "text_dim": model["text_dim"],
        "v_in_channels": model["video_dim"],
        "action_dim": model["action_dim"],
        "action_mask_concat": model["mask_embedding"],
        "ffn_activation": model.get("ffn_activation", "swiglu"),
        "zero_condition_time": model.get("zero_condition_time", False),
        "bridge_layer_range": [model["bridge_start"], model["bridge_end"]],
        "v2a": model["directional"],
        "view_embed_names": names,
        "multiview_rope_mode": "per_view",
        "rope_interpolate_factor": 1 / model["action_frequency_scale"],
        "action_conditions": {"geometry": {"layers": layers, "feature_dim": model["feature_dim"]}},
    }


def _export_assets(source: Path, destination: Path, geometry: bool):
    from .convert_vae import convert_wan_vae

    vae = Path("wan2.2/vae")
    if (source / vae).is_dir():
        shutil.copytree(source / vae, destination / vae)
    else:
        convert_wan_vae(source / "wan2.2/Wan2.2_VAE.pth", destination / vae)
    text = Path("t5_gemma_model_9b")
    shutil.copytree(source / text, destination / text)
    if geometry:
        (destination / "da3").mkdir()
        for name in ("da3_large_config.json", "da3_large.safetensors"):
            shutil.copy2(source / "da3" / name, destination / "da3" / name)


def astribot_config(model: Path, profile: dict) -> Motubrain2Config:
    """Build the original Astribot configuration from an in-memory profile."""
    return _three_camera_config(model, profile, 25, "astribot.json")


def released_robot_config(
    model: Path, profile: dict, profile_path: Path
) -> tuple[Motubrain2Config, RobotActionProfile]:
    """Resolve the controller layout and its normalization relative to the released profile."""
    model_dim = json.loads((model / "config.json").read_text())["action_dim"]
    codec = RobotActionProfile(profile["action"], model_dim, base_dir=profile_path.parent)
    return _three_camera_config(model, profile, codec.wire_dim, profile_path.name), codec


def _three_camera_config(
    model: Path, profile: dict, wire_dim: int, controller_profile: str
) -> Motubrain2Config:
    views = profile["views"]
    names = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    if (
        [(v["name"], v["view_id"]) for v in views] != list(zip(names, range(3), strict=True))
        or (profile["latent_frames"], profile["observed_frames"], profile["action_steps"]) != (4, 1, 24)
        or any(
            set(v) - {"name", "source", "view_id", "area", "multiple"} or v.get("multiple", 16) != 16
            for v in views
        )
        or profile.get("rope_mode", "per_view") != "per_view"
        or profile.get("patch_size", 1) != 1
        or profile.get("sparse_history") is not None
    ):
        raise ValueError("Expected the released three-camera robot profile")
    keys = {v["name"]: "observation.images." + v.get("source", v["name"]) for v in views}
    sampling = json.loads((model / "sampling.json").read_text())
    cfg = Motubrain2Config(
        dtype=torch.bfloat16,
        reference_inference=True,
        reference_rtc=True,
        camera_keys=keys,
        input_features={
            **{
                key: PolicyFeature(
                    FeatureType.VISUAL, (3, 720, 1280) if name == "cam_high" else (3, 360, 640)
                )
                for name, key in keys.items()
            },
            "observation.state": PolicyFeature(FeatureType.STATE, (wire_dim,)),
            "observation.camera_extrinsic": PolicyFeature(FeatureType.ENV, (4, 4)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (wire_dim,))},
        inference_camera_areas={v["name"]: v["area"] for v in views},
        controller_profile=controller_profile,
        extrinsic_feature="observation.camera_extrinsic",
        rtc_anchor_feature="observation.rtc_anchor",
        memory_frames=0,
        chunk_size=24,
        video_action_freq=2,
        sampler={"cm": "cm4", "euler": "euler"}[sampling["solver"]],
        inference_steps=sampling["steps"],
        video_shift=sampling["video_shift"],
        action_shift=sampling["action_shift"],
    )
    _read_benchmark_architecture(cfg, model / "config.json")
    cfg.geometry_image_size = tuple(profile["geometry_size"])
    cfg.geometry_layer_map = dict(zip(cfg.geometry_layer_map, profile["geometry_layers"], strict=True))
    return cfg


def _validate_bf16_checkpoint(cfg: Motubrain2Config, checkpoint: Path) -> None:
    with torch.device("meta"):
        spec = Motubrain2Transformer(cfg.architecture).state_dict()
    with safe_open(checkpoint, framework="pt") as weights:
        names = checkpoint_key_map(weights.keys())
        available = set(names.values())
        if available != spec.keys():
            missing = spec.keys() - available
            extra = available - spec.keys()
            raise ValueError(
                f"Incompatible checkpoint (missing={sorted(missing)}, unexpected={sorted(extra)})"
            )
        for key, name in names.items():
            if weights.get_slice(key).get_shape() != list(spec[name].shape):
                raise ValueError(f"Incorrect checkpoint shape for {key}: expected {list(spec[name].shape)}")


def export_bundle(
    output: Path,
    *,
    checkpoint: Path,
    assets: Path,
    training_config: Path | None = None,
    policy_config: Path | None = None,
    libero_sampler: str | None = None,
    benchmark: str | None = None,
    astribot_profile: Path | None = None,
    mxfp8: bool = False,
    encoder_offload: bool = False,
) -> None:
    """Create a relocatable LeRobot package with Motubrain 2.0 DiT weights."""
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(assets.resolve()):
        raise ValueError("Place the export outside the source assets directory")
    if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
        raise ValueError("Supply an existing flat DiT .safetensors checkpoint")
    quantized_only = checkpoint.name == BUNDLE_FILES[0]
    if quantized_only and not mxfp8:
        raise ValueError("Pass --mxfp8 to export an offline MXFP8 checkpoint")
    if mxfp8:
        for name in BUNDLE_FILES:
            if not checkpoint.with_name(name).is_file():
                raise FileNotFoundError(checkpoint.with_name(name))
        if not quantized_only:
            manifest = json.loads(checkpoint.with_name("manifest.json").read_text())
            with checkpoint.open("rb") as checkpoint_file:
                if hashlib.file_digest(checkpoint_file, "sha256").hexdigest() != manifest.get(
                    "source_model_sha256"
                ):
                    raise ValueError("MXFP8 manifest does not match the selected source checkpoint")
    if astribot_profile and (policy_config or libero_sampler or benchmark or training_config):
        raise ValueError("Use --astribot-profile with a released model directory and no other preset")
    if benchmark and (policy_config or libero_sampler):
        raise ValueError("Use --benchmark alone or supply a custom --policy-config")
    profile_path = checkpoint.with_name("profile.json") if benchmark == "ebench" else astribot_profile
    if profile_path is not None:
        profile = json.loads(profile_path.read_text())
    if astribot_profile:
        cfg, codec = released_robot_config(checkpoint.parent, profile, astribot_profile)
    elif benchmark:
        cfg = _benchmark_config(benchmark)
    elif policy_config is not None:
        saved = json.loads(policy_config.read_text())
        if saved.pop("type", None) != "motubrain2":
            raise ValueError("The policy configuration must declare type motubrain2")
        cfg = draccus.decode(Motubrain2Config, saved)
    elif libero_sampler:
        cameras = ("cam_high", "cam_right_wrist")
        cfg = Motubrain2Config(
            dtype=torch.bfloat16,
            input_features={
                f"observation.images.{cam}": PolicyFeature(FeatureType.VISUAL, (3, 400, 400))
                for cam in cameras
            },
            camera_keys={cam: f"observation.images.{cam}" for cam in cameras},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        )
    else:
        raise ValueError("Supply --policy-config, or use --libero-sampler for the two-camera OSC profile")
    if not cfg.architecture:
        if training_config is not None:
            _read_architecture(cfg, training_config)
        elif benchmark:
            _read_benchmark_architecture(cfg, checkpoint.with_name("config.json"))
        else:
            raise ValueError("Supply --training-config or declare architecture in --policy-config")
    if benchmark and cfg.architecture.get("action_dim") != (7 if benchmark == "libero-plus" else 55):
        raise ValueError("Benchmark preset and checkpoint action width disagree")
    if libero_sampler:
        _set_sampler(cfg, libero_sampler)
    cfg.validate_features()
    # Verify every DiT key and shape without allocating its weights or running inference.
    if cfg.controller_profile:
        if profile_path is None:
            codec = load_controller_profile(cfg, assets)
        elif benchmark == "ebench":
            codec = RobotActionProfile(
                profile["action"], cfg.architecture["action_dim"], base_dir=profile_path.parent
            )
            if cfg.action_feature is None or cfg.action_feature.shape != (codec.wire_dim,):
                raise ValueError("Output action width must match the EBench controller profile")
    else:
        ActionLayout(cfg)
    if not quantized_only:
        _validate_bf16_checkpoint(cfg, checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        _export_assets(assets, bundle / "assets", bool(cfg.geometry_layer_map))
        if cfg.controller_profile:
            target = bundle / "assets" / "controller"
            target.mkdir()
            source = assets / "controller"
            if profile_path is not None:
                source = profile_path.parent
                (target / cfg.controller_profile).write_text(json.dumps(profile["action"], indent=2) + "\n")
            else:
                shutil.copy2(source / cfg.controller_profile, target / cfg.controller_profile)
            for name in set(codec.stats_files):
                if name == cfg.controller_profile:
                    raise ValueError("The controller statistics and profile require distinct names")
                shutil.copy2(source / name, target / name)
        if not quantized_only:
            convert_checkpoint(checkpoint, bundle / "model.safetensors")
        if mxfp8:
            (bundle / "mxfp8").mkdir()
            for name in BUNDLE_FILES:
                shutil.copy2(checkpoint.with_name(name), bundle / "mxfp8" / name)
        if encoder_offload:
            cfg.encoder_offload = True
        cfg.save_pretrained(bundle)
        for processor in make_motubrain2_pre_post_processors(cfg):
            processor.save_pretrained(bundle)
        bundle.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--mxfp8", action="store_true", help="Include the standalone native MXFP8 checkpoint and its manifest"
    )
    parser.add_argument(
        "--encoder-offload",
        action="store_true",
        help="Enable on-demand GPU transfer of frozen encoders in the exported policy",
    )
    parser.add_argument("--training-config", type=Path)
    parser.add_argument(
        "--astribot-profile",
        "--robot-profile",
        type=Path,
        help="Released three-camera robot profile, with its adjacent normalization statistics",
    )
    parser.add_argument("--policy-config", type=Path, help="Declarative LeRobot Motubrain 2.0 configuration")
    parser.add_argument(
        "--benchmark", choices=("ebench", "libero-plus"), help="Published Memory inference profile"
    )
    parser.add_argument("--libero-sampler", choices=("euler", "cm4"))
    export_bundle(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
