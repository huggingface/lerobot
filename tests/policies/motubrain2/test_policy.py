# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import builtins
import json
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.policies.motubrain2 import modeling_motubrain2


def test_cold_load_without_mxfp8_runtime(tiny_bundle):
    script = dedent("""
        import sys

        class BlockMXFP8Runtime:
            attempts = []

            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] == "motubrain2":
                    self.attempts.append(fullname)
                    raise AssertionError(f"Unexpected MXFP8 runtime import: {fullname}")

        assert "motubrain2" not in sys.modules
        guard = BlockMXFP8Runtime()
        sys.meta_path.insert(0, guard)

        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        policy = get_policy_class("motubrain2").from_pretrained(sys.argv[1], device="cpu")
        make_pre_post_processors(policy.config, pretrained_path=sys.argv[1])
        assert not guard.attempts, guard.attempts
    """)
    subprocess.run([sys.executable, "-c", script, str(tiny_bundle)], check=True)


def test_loads_legacy_policy_bundle_and_saves_versioned_types(tiny_bundle, tmp_path):
    import draccus

    from lerobot.configs.policies import PreTrainedConfig

    metadata = tiny_bundle / "config.json"
    saved = json.loads(metadata.read_text())
    saved["type"] = "motubrain"
    saved["architecture"]["type"] = "legacy.MotuBrainTransformer"
    metadata.write_text(json.dumps(saved))
    config = draccus.decode(PreTrainedConfig, saved)
    assert config.type == "motubrain2"
    assert "motubrain" not in PreTrainedConfig.get_known_choices()
    policy = get_policy_class("motubrain2").from_pretrained(tiny_bundle, device="cpu")
    make_pre_post_processors(policy.config, pretrained_path=tiny_bundle)
    policy.config.inference_steps += 1
    assert policy.config.checkpoint_sampling_recipe(tiny_bundle)["steps"] == saved["inference_steps"]
    policy.config.save_pretrained(tmp_path)
    exported = json.loads((tmp_path / "config.json").read_text())
    assert exported["type"] == exported["architecture"]["type"] == "motubrain2"


def test_encoder_offload_config_and_runtime_override(tiny_bundle, tmp_path):
    config = modeling_motubrain2.Motubrain2Config.from_pretrained(
        tiny_bundle, cli_overrides=["--encoder_offload=true"]
    )
    assert config.encoder_offload is True
    model = modeling_motubrain2.Motubrain2Policy.from_pretrained(
        tiny_bundle, device="cpu", encoder_offload=True
    )
    assert model.config.encoder_offload is True
    model.config.save_pretrained(tmp_path)
    assert modeling_motubrain2.Motubrain2Config.from_pretrained(tmp_path).encoder_offload is True
    restored = modeling_motubrain2.Motubrain2Policy.from_pretrained(
        tiny_bundle, config=model.config, encoder_offload=False
    )
    assert restored.config.encoder_offload is False


def test_discovery_and_processor_factory():
    assert get_policy_class("motubrain2") is modeling_motubrain2.Motubrain2Policy
    cfg = make_policy_config("motubrain2", device="cpu")
    pre, post = make_pre_post_processors(cfg)
    batch = pre({"task": "pick", "observation.images.cam": torch.zeros(3, 2, 2)})
    assert batch["task"] == ["pick"]
    assert batch["observation.images.cam"].shape == (1, 3, 2, 2)
    torch.testing.assert_close(post(torch.tensor([[2.0]])), torch.tensor([[2.0]]))


def test_perceptual_assets_load_only_for_training_and_stay_outside_policy(tiny_bundle, encoders, monkeypatch):
    class Metric(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("calibration", torch.tensor(2.0))

        def forward(self, prediction, target, mask):
            err = (prediction - target).square().flatten(3).mean(-1)
            return {"lpips": self.calibration * err.masked_fill(~mask, 0).flatten(1).mean(1)}

    build = Mock(return_value=Metric())
    monkeypatch.setattr(modeling_motubrain2.VideoPerceptualLoss, "from_assets", build)
    encoders.vae, encoders.dtype, encoders.perceptual = torch.nn.Identity(), torch.float32, None
    policy = get_policy_class("motubrain2").from_pretrained(tiny_bundle, device="cpu")
    policy.config.lpips_weight = 2.0
    cameras = policy.config.camera_keys.values()
    single = {key: torch.zeros(1, 3, 4, 4) for key in cameras}
    policy.select_action({**single, "task": ["lift"]})
    build.assert_not_called()
    before = set(policy.state_dict())
    batch = {key: image.unsqueeze(1).expand(-1, 10, -1, -1, -1) for key, image in single.items()}
    batch.update(task=["lift"], action=torch.zeros(1, 4, 4))
    policy.train()
    for _ in range(2):
        _, logs = policy(batch)
        assert "loss_lpips" in logs
    build.assert_called_once_with(
        encoders.vae,
        patch_size=1,
        stats_dtype=torch.float32,
        weights={"lpips": 2.0},
        vggt_weights=None,
        frame_ratio=0.25,
    )
    assert set(policy.state_dict()) == before


def test_sync_queue_rtc_reset_and_roundtrip(tiny_bundle, encoders, tmp_path, monkeypatch):
    original_import = builtins.__import__

    def import_without_mxfp8(name, *args, **kwargs):
        if name.partition(".")[0] == "motubrain2":
            pytest.fail(f"Unexpected MXFP8 runtime import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_mxfp8)
    policy = get_policy_class("motubrain2").from_pretrained(tiny_bundle, device="cpu")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=tiny_bundle)

    def batch(tick):
        image = torch.full((3, 4, 4), tick, dtype=torch.uint8)
        return pre(
            {"task": "pick", "observation.images.front": image, "observation.images.wrist": image + 10}
        )

    observations = [batch(tick) for tick in (1, 2, 3)]
    first = policy.select_action(observations[0])
    assert first.shape == (1, 4)
    assert policy.count_queued_actions() == 1
    second = policy.select_action(observations[1])
    assert policy.count_queued_actions() == 0 and encoders.tasks == ["pick"]
    torch.testing.assert_close(policy.select_action(observations[2]), first)
    assert policy.count_queued_actions() == 1 and encoders.tasks == ["pick", "pick"]
    # Each camera encodes the current clip and the sparse anchor/history clip separately.
    history = encoders.videos[5]
    torch.testing.assert_close(
        ((history[0, 0, :, 0, 0] + 1) * 127.5).round(), torch.tensor([1, 1, 1, 1, 2.0])
    )
    policy.reset()
    assert policy.count_queued_actions() == 0
    with pytest.raises(ValueError, match="capture_observation"):
        policy.predict_action_chunk(batch(5))
    current = batch(5)
    current.update(policy.capture_observation(current))
    chunk = policy.predict_action_chunk(current)
    assert chunk.shape == (1, 4, 4)
    torch.testing.assert_close(post(chunk[:, 1]), second)
    noise = torch.zeros(1, policy.config.architecture["action_dim"], policy.config.chunk_size)
    with pytest.raises(ValueError, match="model action noise with shape"):
        policy.predict_action_chunk(current, noise=noise[0])
    supplied = policy.predict_action_chunk(current, noise=noise)
    assert not torch.equal(chunk, supplied)
    policy.reset()
    torch.testing.assert_close(policy.select_action(batch(5), noise=noise), supplied[:, 0])
    with pytest.raises(ValueError, match="prev_chunk_left_over"):
        policy.predict_action_chunk(current, inference_delay=1)
    remaining = chunk[0, 1:] + 2
    next_chunk = policy.predict_action_chunk(
        current, inference_delay=1, prev_chunk_left_over=remaining, seed=17
    )
    torch.testing.assert_close(next_chunk[0, 0], remaining[0])

    output = tmp_path / "roundtrip"
    policy.save_pretrained(output)
    restored = get_policy_class("motubrain2").from_pretrained(output, device="cpu")
    assert restored.config.chunk_size == 4
    torch.testing.assert_close(restored.predict_action_chunk(current), chunk)
    make_pre_post_processors(restored.config, pretrained_path=output)


def test_weights_load_strictly_and_hub_does_not_execute_python(tiny_bundle, monkeypatch):
    downloaded = {}

    def download(repo_id, **kwargs):
        downloaded.update(kwargs)
        return str(tiny_bundle)

    monkeypatch.setattr(modeling_motubrain2, "snapshot_download", download)
    (tiny_bundle / "inference.py").write_text("raise RuntimeError('Python recipe was executed')")
    cls = get_policy_class("motubrain2")
    policy = cls.from_pretrained("example/model", device="cpu", trust_remote_code=True)
    assert policy.config.trust_remote_code
    override = cls.from_pretrained(tiny_bundle, config=policy.config, trust_remote_code=False)
    assert not override.config.trust_remote_code
    assert policy.config.trust_remote_code
    assert all(not pattern.endswith(".py") for pattern in downloaded["allow_patterns"])
    weights = load_file(tiny_bundle / "model.safetensors")
    del weights["action_output.output.weight"]
    save_file(weights, tiny_bundle / "model.safetensors")
    with pytest.raises(RuntimeError, match=r"action_output\.output\.weight"):
        cls.from_pretrained(tiny_bundle, device="cpu")


@pytest.mark.dataset
@pytest.mark.parametrize(("batch_size", "parallel_tasks"), [(2, 1), (1, 2)])
def test_evaluator_protects_episode_history(batch_size, parallel_tasks):
    pytest.importorskip("datasets")
    from lerobot.scripts.lerobot_eval import eval_policy_all

    policy = get_policy_class("motubrain2")
    env = SimpleNamespace(num_envs=batch_size)
    with pytest.raises(ValueError, match="max_parallel_tasks=1"):
        eval_policy_all(
            {"suite": {0: env, 1: env}}, policy, None, None, None, None, 1, max_parallel_tasks=parallel_tasks
        )


@pytest.mark.parametrize("memory_frames", [0, 4, 8])
def test_per_camera_chunk_advances_rng_and_reset_replays(tiny_bundle, encoders, monkeypatch, memory_frames):
    policy = get_policy_class("motubrain2").from_pretrained(tiny_bundle, device="cpu")
    cfg = policy.config
    cfg.inference_camera_areas = {"front": 1024, "wrist": 256}
    cfg.memory_frames = memory_frames
    policy._observations = policy.make_observation_buffer()

    # Preserve each camera's spatial grid while compressing time like the Wan VAE.
    def encode(video):
        return torch.nn.functional.avg_pool3d(video[:, :, ::4], (1, 16, 16))

    monkeypatch.setattr(encoders, "encode_video", encode)
    frame = {key: torch.ones(1, 3, 36, 36) for key in cfg.camera_keys.values()}
    frame["task"] = ["lift"]
    seen = []

    def capture(module, args, kwargs):
        if not seen:
            seen.append((kwargs["video_positions"], kwargs["view_ids"]))

    hook = policy.dit.register_forward_pre_hook(capture, with_kwargs=True)

    def chunk():
        return policy.predict_action_chunk(frame | policy.capture_observation(frame))

    first = chunk()
    positions, ids = seen[0]
    prefix = 1 if not memory_frames else 2 + memory_frames // 4
    assert ids.bincount().tolist() == [4 * (prefix + 1), prefix + 1]
    assert positions[ids == 0, 1:].max().item() == 1
    assert positions[ids == 1, 1:].max().item() == 0
    assert not torch.equal(first, chunk())
    policy.reset()
    torch.testing.assert_close(first, chunk(), rtol=0, atol=0)
    hook.remove()

    cfg.increment_seed = True
    policy.reset()
    request = frame | policy.capture_observation(frame)
    outputs = policy.predict_chunk_outputs(request)
    assert set(outputs) == {"video", "action", "decoded_action", "decoded_valid"}
    assert outputs["video"].shape == (1, 10, 3)  # Current + future tokens only, including both views.
    assert outputs["video"].dtype == outputs["action"].dtype == torch.float32
    assert outputs["decoded_valid"].dtype == torch.bool and outputs["decoded_valid"].all()
    torch.testing.assert_close(outputs["decoded_action"], first, rtol=0, atol=0)
    with pytest.raises(ValueError, match="positive integer"):
        policy.predict_chunk_outputs(request, num_inference_steps=0)
    continued = policy.predict_chunk_outputs(request, num_inference_steps=1)
    replay = policy.predict_chunk_outputs(request, seed=cfg.seed + 1, num_inference_steps=1)
    for name in outputs:
        torch.testing.assert_close(continued[name], replay[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("sampler", "steps", "video_shift", "auto_thresholds"),
    [
        ("euler", 30, 6, (0.95, 0.93)),
        ("cm4", 4, 6, (None, None)),
        ("euler", 4, 6, (None, None)),
        ("euler", 30, 1, (None, None)),
    ],
)
def test_legacy_bundle_velocity_cache_defaults(
    tiny_bundle, encoders, monkeypatch, sampler, steps, video_shift, auto_thresholds
):
    path = tiny_bundle / "config.json"
    recipe = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("dit_cache_")}
    recipe.update(sampler=sampler, inference_steps=steps, video_shift=video_shift, memory_frames=0)
    path.write_text(json.dumps(recipe))
    # lerobot-eval applies CLI overrides to the serialized config before passing it to from_pretrained.
    overrides = ["--sampler=euler", "--inference_steps=3", "--video_shift=2"]
    cfg = modeling_motubrain2.Motubrain2Config.from_pretrained(tiny_bundle, cli_overrides=overrides)
    policy = get_policy_class("motubrain2").from_pretrained(tiny_bundle, config=cfg, device="cpu")
    assert (policy.config.sampler, policy.config.inference_steps, policy.config.video_shift) == (
        "euler",
        3,
        2,
    )
    batch = {key: torch.zeros(1, 3, 4, 4) for key in policy.config.camera_keys.values()}
    batch["task"] = ["pick"]
    solve = Mock(wraps=modeling_motubrain2.sample_actions)
    monkeypatch.setattr(modeling_motubrain2, "sample_actions", solve)

    def resolved_thresholds():
        policy.predict_action_chunk(batch, num_inference_steps=2)
        assert solve.call_args.kwargs["steps"] == 2
        cache = solve.call_args.kwargs["dit_cache"]
        return cache.threshold, cache.threshold_2

    assert resolved_thresholds() == auto_thresholds
    policy.config.dit_cache_enabled = True
    assert resolved_thresholds() == (0.95, 0.93)
    policy.config.dit_cache_enabled = None
    policy.config.dit_cache_threshold = 0.7
    assert resolved_thresholds() == (0.7, None)
    policy.config.dit_cache_enabled = False
    assert resolved_thresholds() == (None, None)
    policy.config.dit_cache_enabled = None
    policy.config.dit_cache_threshold, policy.config.dit_cache_threshold_2 = None, 0.5
    with pytest.raises(ValueError, match="primary"):
        resolved_thresholds()


def test_velocity_cache_recipe_from_legacy_libero_metadata(tmp_path):
    (tmp_path / "libero_sampler.json").write_text('"euler"')
    (tmp_path / "config.yaml").write_text("model: {action_dim: 7}\nnoise_scheduler: {timeshift: 6}")
    cfg = modeling_motubrain2.Motubrain2Config(device="cpu", inference_steps=3, video_shift=2)
    assert cfg.checkpoint_sampling_recipe(tmp_path) == {
        "sampler": "euler",
        "steps": 30,
        "video_shift": 6,
        "action_shift": 1,
    }
    assert (cfg.inference_steps, cfg.video_shift) == (3, 2)
