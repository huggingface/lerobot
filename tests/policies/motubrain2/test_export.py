import json

import pytest
import yaml
from safetensors.torch import save_file

from lerobot.policies.motubrain2.configuration_motubrain2 import Motubrain2Config
from lerobot.policies.motubrain2.export import (
    _benchmark_config,
    _read_architecture,
    _read_benchmark_architecture,
    astribot_config,
    export_bundle,
)
from lerobot.policies.motubrain2.transformer import Motubrain2Transformer


@pytest.mark.parametrize("model_type", ["motubrain2", "native.MotubrainModel"])
def test_training_snapshot_reads_native_architecture(tmp_path, model_type):
    snapshot = tmp_path / "config.yaml"
    snapshot.write_text(yaml.safe_dump({"model": {"type": model_type, "action_dim": 7, "p_uncond": 0.1}}))
    config = Motubrain2Config(device="cpu")
    _read_architecture(config, snapshot)
    assert config.type == "motubrain2"
    assert config.architecture == {"action_dim": 7}


@pytest.mark.parametrize(("sampler", "encoder_offload"), [("euler", False), ("cm4", True)])
def test_export_preserves_weights_and_local_processor_contract(
    tmp_path, tiny_bundle, sampler, encoder_offload
):
    source = tmp_path / "assets"
    for name in (
        "da3/da3_large_config.json",
        "da3/da3_large.safetensors",
        "wan2.2/vae/config.json",
        "t5_gemma_model_9b/config.json",
    ):
        file = source / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("resource fixture")
    (source / "unrelated").touch()
    architecture = Motubrain2Config.from_pretrained(tiny_bundle).architecture
    architecture.update(
        action_dim=7,
        view_embed_names=["cam_high", "cam_right_wrist"],
        action_conditions={"geometry": {"layers": [2], "feature_dim": 8}},
    )
    checkpoint = tmp_path / "model.safetensors"
    save_file(Motubrain2Transformer(architecture).state_dict(), checkpoint)
    training = tmp_path / "training.yaml"
    training.write_text(
        yaml.safe_dump(
            {
                "model": architecture,
                "data": {"batch_preprocessors": [{"layer_map": {2: 2}, "image_size": [392, 392]}]},
            }
        )
    )
    bundle = tmp_path / "export"
    export_bundle(
        bundle,
        checkpoint=checkpoint,
        training_config=training,
        libero_sampler=sampler,
        assets=source,
        encoder_offload=encoder_offload,
    )
    cfg = Motubrain2Config.from_pretrained(bundle)
    assert cfg.encoder_offload is encoder_offload
    assert cfg.sampler == sampler
    assert cfg.inference_steps == (4 if sampler == "cm4" else 30)
    assert cfg.chunk_size == 24 and cfg.action_feature.shape == (7,)
    assert cfg.geometry_layer_map == {2: 2}
    assert json.loads((bundle / "config.json").read_text())["device"] is None
    assert (bundle / "policy_preprocessor.json").is_file() and (
        bundle / "policy_postprocessor.json"
    ).is_file()
    assert not (bundle / "assets" / "unrelated").exists() and not (bundle / "inference.py").exists()
    assert (bundle / "assets/t5_gemma_model_9b/config.json").is_file()
    assert (bundle / "model.safetensors").read_bytes() == checkpoint.read_bytes()


@pytest.mark.parametrize(("name", "horizon", "dim"), [("ebench", 36, 19), ("libero-plus", 24, 7)])
def test_published_benchmark_memory_profile(name, horizon, dim):
    cfg = _benchmark_config(name)
    assert cfg.chunk_size == horizon and cfg.action_feature.shape == (dim,)
    assert (cfg.memory_frames, cfg.memory_frame_stride) == (4, 3)
    assert cfg.reference_inference and cfg.rtc_config is None and not cfg.reference_rtc
    if name == "ebench":
        assert cfg.camera_keys["cam_high"] == "observation.images.cam_overlook"
        assert cfg.camera_keys["cam_high_original"] == "observation.images.cam_high"
        assert cfg.controller_profile == "profile.json"
        assert cfg.input_features["observation.state"].shape == (19,)
    else:
        assert cfg.image_size == (512, 512) and cfg.inference_steps == 4 and cfg.n_action_steps == 12


@pytest.mark.parametrize(
    ("wire_dim", "conditioning"),
    [(25, {}), (16, {}), (25, {"ffn_activation": "reglu", "zero_condition_time": True}), (19, {})],
    ids=["astribot", "piper", "nano-astribot", "ebench"],
)
def test_export_robot_from_release(tmp_path, wire_dim, conditioning):
    ebench = wire_dim == 19
    names = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    if ebench:
        names.append("cam_high_original")
    views = [
        {"name": name, "view_id": index, "source": f"camera{index}", "area": 120000 if index == 0 else 30000}
        for index, name in enumerate(names)
    ]
    stats = {"center": [0.0] * 55, "scale": [1.0] * 55}
    action = {
        "fields": [{"name": "pose", "kind": "linear", "width": wire_dim, "model_offset": 0}],
        "normalization": "norm.json",
    }
    profile = {
        "views": views,
        "latent_frames": 4,
        "observed_frames": 1,
        "action_steps": 24,
        "geometry_size": [280, 504],
        "geometry_layers": [10],
        "action": action,
    }
    metadata = {
        "time_dim": 256,
        "video_rope": [32, 48, 48],
        "action_rope": 32,
        "rope_base": 256,
        "width": 128,
        "heads": 1,
        "depth": 1,
        "ffn_dim": 128,
        "video_dim": 48,
        "text_dim": 8,
        "action_dim": 55,
        "view_count": len(names),
        "feature_layers": [0],
        "feature_dim": 8,
        "null_text_length": 8,
        "mask_embedding": True,
        "directional": True,
        "bridge_start": 0,
        "bridge_end": 1,
        "action_frequency_scale": 0.125,
        **conditioning,
    }
    recipe = {"solver": "cm", "steps": 4, "video_shift": 6.0, "action_shift": 1.0}
    for name, contents in (("config", metadata), ("sampling", recipe), ("profile", profile), ("norm", stats)):
        (tmp_path / f"{name}.json").write_text(json.dumps(contents))
    for asset in (
        "wan2.2/vae/config.json",
        "t5_gemma_model_9b/config.json",
        "da3/da3_large_config.json",
        "da3/da3_large.safetensors",
    ):
        path = tmp_path / "encoders" / asset
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    if ebench:
        config = _benchmark_config("ebench")
        _read_benchmark_architecture(config, tmp_path / "config.json")
    else:
        config = astribot_config(tmp_path, profile)
    checkpoint = tmp_path / "model.safetensors"
    save_file(Motubrain2Transformer(config.architecture).state_dict(), checkpoint)
    destination = tmp_path / "lerobot"
    export_bundle(
        destination,
        checkpoint=checkpoint,
        assets=tmp_path / "encoders",
        **({"benchmark": "ebench"} if ebench else {"astribot_profile": tmp_path / "profile.json"}),
    )
    restored = Motubrain2Config.from_pretrained(destination)
    if not ebench:
        assert restored.camera_keys == dict(
            zip(names, [f"observation.images.camera{i}" for i in range(3)], strict=True)
        )
        assert restored.geometry_layer_map == {1: 10} and restored.inference_steps == 4
        assert restored.reference_rtc and restored.rtc_config is None
    assert restored.input_features["observation.state"].shape == restored.action_feature.shape == (wire_dim,)
    assert "p_uncond" not in restored.architecture
    assert restored.architecture["ffn_activation"] == conditioning.get("ffn_activation", "swiglu")
    assert restored.architecture["zero_condition_time"] == conditioning.get("zero_condition_time", False)
    assert restored.architecture["action_dim"] == 55
    controller = destination / "assets/controller"
    assert json.loads((controller / restored.controller_profile).read_text()) == action
    assert json.loads((controller / "norm.json").read_text()) == stats
