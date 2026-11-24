# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline end-to-end checks with real, reduced Wan/VAE/UMT5 backbones."""

import json

import pytest
import torch
from PIL import Image

pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
from transformers import PreTrainedTokenizerFast

from lerobot.configs import FeatureType
from lerobot.inference import SyncInferenceEngine
from lerobot.policies import make_pre_post_processors
from lerobot.policies.longwam.configuration_longwam import LongWAMConfig
from lerobot.policies.longwam.modeling_longwam import LongWAMPolicy
from lerobot.policies.longwam.processor_longwam import LongWAMObservations
from lerobot.processor import NormalizerProcessorStep, TokenizerProcessorStep
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    tokenizer = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "pick": 2, "place": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]").save_pretrained(
        tmp_path / "tokenizer"
    )
    return LongWAMConfig(
        device="cpu",
        dtype=torch.float32,
        push_to_hub=False,
        camera_keys=("observation.images.front", "observation.images.wrist"),
        camera_size=(16, 16),
        past_obs_steps=16,
        future_video_steps=16,
        action_horizon=4,
        inference_action_horizon=6,
        n_action_steps=2,
        action_dim=3,
        proprio_dim=2,
        num_inference_steps=2,
        imagine_steps=1,
        action_hidden_dim=8,
        action_ffn_dim=32,
        tokenizer_name=str(tmp_path / "tokenizer"),
        tokenizer_max_length=8,
        prompt_template="{task}",
        video_config={
            "in_channels": 4,
            "out_channels": 4,
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "text_dim": 16,
            "freq_dim": 16,
            "ffn_dim": 32,
            "num_layers": 1,
            "patch_size": [1, 2, 2],
            "rope_max_seq_len": 32,
        },
        vae_config={
            "base_dim": 4,
            "z_dim": 4,
            "dim_mult": [1, 2, 2],
            "num_res_blocks": 1,
            "temperal_downsample": [True, True],
            "scale_factor_temporal": 4,
            "scale_factor_spatial": 4,
            "latents_mean": [0.0] * 4,
            "latents_std": [1.0] * 4,
        },
        text_encoder_config={
            "vocab_size": 4,
            "d_model": 16,
            "d_kv": 8,
            "d_ff": 32,
            "num_layers": 1,
            "num_heads": 2,
            "dropout_rate": 0,
            "feed_forward_proj": "gated-gelu",
        },
    )


def stats(cfg):
    return {
        "observation.state": {
            "min": torch.full((cfg.proprio_dim,), -2.0),
            "max": torch.full((cfg.proprio_dim,), 2.0),
        },
        "action": {"min": torch.full((cfg.action_dim,), -2.0), "max": torch.full((cfg.action_dim,), 2.0)},
    }


def batch(cfg, temporal=False, value=0.25, task="pick"):
    shape = (1, len(cfg.training_sampler.offsets.observation[FeatureType.VISUAL])) if temporal else (1,)
    result = {
        **{key: torch.full((*shape, 3, 16, 16), value) for key in cfg.camera_keys},
        "observation.state": torch.full((*shape, cfg.proprio_dim), value),
        "task": [task],
    }
    if temporal:
        result["action"] = torch.randn(1, cfg.action_horizon, cfg.action_dim)
        result["pad.time.action"] = torch.tensor([[False, False, True, True]])
        for key in cfg.camera_keys:
            result[f"pad.time.{key}"] = torch.zeros(shape, dtype=torch.bool)
            result[f"pad.time.{key}"][:, -2:] = True
    return result


def window(cfg, value=0.25, task="pick"):
    """An inference batch: the strided past window of every camera, current frame last, and the current state."""
    steps = len(cfg.inference_frame_offsets.observation[FeatureType.VISUAL])
    result = {
        **{key: torch.full((1, steps, 3, 16, 16), value) for key in cfg.camera_keys},
        "observation.state": torch.full((1, cfg.proprio_dim), value),
        "task": [task],
    }
    for key in cfg.camera_keys:
        result[f"pad.time.{key}"] = torch.zeros(1, steps, dtype=torch.bool)
    return result


@pytest.mark.parametrize(
    "saved_dimensions,active_dimensions", [([-1], []), ([-1], [0]), ([], [-1]), ([-1], [-1]), ([], [])]
)
def test_pretrained_postprocessor_honors_active_toggle(config, tmp_path, saved_dimensions, active_dimensions):
    config.toggle_action_dimensions = saved_dimensions
    pre, post = make_pre_post_processors(config, dataset_stats=stats(config))
    saved = tmp_path / "processors"
    pre.save_pretrained(saved)
    post.save_pretrained(saved)
    config.toggle_action_dimensions = active_dimensions
    _, loaded = make_pre_post_processors(config, pretrained_path=saved)
    _, fresh = make_pre_post_processors(config, dataset_stats=stats(config))
    actions = torch.tensor([[-0.5, 0.25, -0.5], [0.5, -0.25, 0.5]])
    unchanged = actions.clone()
    torch.testing.assert_close(
        loaded({"action": actions})["action"], fresh({"action": actions})["action"], atol=0, rtol=0
    )
    torch.testing.assert_close(actions, unchanged, atol=0, rtol=0)
    post.save_pretrained(tmp_path / "saved-again")
    assert (saved / "policy_postprocessor.json").read_bytes() == (
        tmp_path / "saved-again/policy_postprocessor.json"
    ).read_bytes()


@pytest.mark.parametrize("step_key", ["longwam_action_toggle", "LongWAMActionToggle"])
def test_pretrained_postprocessor_preserves_explicit_overrides(config, tmp_path, step_key):
    config.toggle_action_dimensions = [-1]
    pre, post = make_pre_post_processors(config, dataset_stats=stats(config))
    pre.save_pretrained(tmp_path, config_filename="input.json")
    post.save_pretrained(tmp_path, config_filename="output.json")
    if step_key == "LongWAMActionToggle":
        path = tmp_path / "output.json"
        saved = json.loads(path.read_text())
        entry = next(step for step in saved["steps"] if step.get("registry_name") == "longwam_action_toggle")
        del entry["registry_name"]
        entry["class"] = "lerobot.policies.longwam.processor_longwam.LongWAMActionToggle"
        path.write_text(json.dumps(saved))
    config.toggle_action_dimensions = []
    overrides = {step_key: {"dimensions": [0]}}
    _, loaded = make_pre_post_processors(
        config,
        pretrained_path=tmp_path,
        preprocessor_config_filename="input.json",
        postprocessor_config_filename="output.json",
        postprocessor_overrides=overrides,
    )
    actions = torch.tensor([[-0.5, 0.25, -0.5], [0.5, -0.25, 0.5]])
    expected = torch.tensor([[1.0, 0.5, -1.0], [-1.0, -0.5, 1.0]])
    torch.testing.assert_close(loaded({"action": actions})["action"], expected, atol=0, rtol=0)
    assert overrides == {step_key: {"dimensions": [0]}}
    assert config.toggle_action_dimensions == []


def test_pretrained_toggle_preserves_normalization_override(config, tmp_path):
    config.toggle_action_dimensions = [-1]
    pre, post = make_pre_post_processors(config, dataset_stats=stats(config))
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    config.toggle_action_dimensions = []
    replacement = stats(config)
    replacement["action"] = {"min": torch.full((3,), -4.0), "max": torch.full((3,), 4.0)}
    _, loaded = make_pre_post_processors(
        config,
        pretrained_path=tmp_path,
        postprocessor_overrides={"unnormalizer_processor": {"stats": replacement}},
    )
    actions = torch.tensor([[0.25, -0.25, 0.5]])
    torch.testing.assert_close(
        loaded({"action": actions})["action"], torch.tensor([[1.0, -1.0, 2.0]]), atol=0, rtol=0
    )


@pytest.mark.parametrize("malformed", ["duplicate_toggle", "missing_unnormalizer"])
def test_pretrained_toggle_rejects_ambiguous_pipeline(config, tmp_path, malformed):
    from lerobot.policies.longwam.processor_longwam import LongWAMActionToggle
    from lerobot.processor import UnnormalizerProcessorStep

    config.toggle_action_dimensions = []
    pre, post = make_pre_post_processors(config, dataset_stats=stats(config))
    if malformed == "duplicate_toggle":
        post.steps.extend([LongWAMActionToggle([-1]), LongWAMActionToggle([-1])])
        message = "at most one action toggle"
    else:
        post.steps = [step for step in post.steps if not isinstance(step, UnnormalizerProcessorStep)]
        message = "exactly one action unnormalizer"
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    config.toggle_action_dimensions = [-1]
    with pytest.raises(ValueError, match=message):
        make_pre_post_processors(config, pretrained_path=tmp_path)


@pytest.mark.parametrize(
    "input_size,camera_size",
    [
        ((16, 32), (16, 16)),
        ((32, 16), (16, 16)),
        ((16, 16), (16, 16)),
        ((32, 32), (16, 16)),
        ((23, 41), (16, 16)),
        ((41, 23), (16, 16)),
        ((41, 23), (16, 32)),
        ((23, 41), (32, 16)),
    ],
)
def test_training_and_inference_camera_geometry(config, input_size, camera_size):
    config.camera_size = camera_size
    pre, _ = make_pre_post_processors(config, dataset_stats=stats(config))
    height, width = input_size
    images = torch.ones(2, 3, height, width)
    if width >= height:
        images[..., width // 4 : 3 * width // 4] = 0
    else:
        images[..., height // 4 : 3 * height // 4, :] = 0
    images[1] = 1 - images[0]
    video = torch.stack((images, 1 - images), dim=1)

    def inputs(frames):
        return {
            **dict.fromkeys(config.camera_keys, frames),
            "observation.state": torch.zeros(*frames.shape[:-3], config.proprio_dim),
            "task": ["pick"] * frames.shape[0],
        }

    training = pre({**inputs(video), "action": torch.zeros(2, config.action_horizon, config.action_dim)})
    inference = pre(inputs(video.flatten(0, 1)))
    # Inference windows get the released per-frame pixels.
    torch.testing.assert_close(
        pre(inputs(video))[config.camera_keys[0]].flatten(0, 1), inference[config.camera_keys[0]]
    )
    for key in config.camera_keys:
        expected = inference[key].reshape(2, 2, 3, *camera_size)
        # Tensor training interpolation need not reproduce PIL's uint8 rounding.
        torch.testing.assert_close(training[key], expected, atol=2 / 255, rtol=0)
        if input_size in ((16, 32), (32, 16)):
            torch.testing.assert_close(training[key][0, 0], -torch.ones(3, *camera_size))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("input_size", [(256, 256), (480, 640), (41, 23), (128, 96)])
def test_inference_resize_matches_released_pil_pixels_on_device(device, input_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(0)
    images = torch.rand(2, 3, *input_size)
    height, width = 224, 224
    scale = max(width / input_size[1], height / input_size[0])
    resized = (round(input_size[1] * scale), round(input_size[0] * scale))
    left, top = (resized[0] - width) // 2, (resized[1] - height) // 2
    expected = torch.stack(
        [
            pil_to_tensor(
                to_pil_image(frame.mul(255).round().to(torch.uint8))
                .resize(resized, Image.Resampling.BILINEAR)
                .crop((left, top, left + width, top + height))
            )
            for frame in images
        ]
    ).to(torch.bfloat16)
    step = LongWAMObservations(("cam",), (height, width), "bfloat16")
    out = step.observation({"cam": images.to(device), "observation.state": torch.zeros(2, 8, device=device)})
    assert out["cam"].device.type == device
    assert torch.equal(out["cam"].cpu(), expected.mul(2 / 255).sub(1))


@pytest.mark.parametrize("mode", ["idm", "cod"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_train_save_load_and_sync_inference(config, tmp_path, mode, checkpointing):
    config.denoising, config.imagine_sigma = mode, 0 if mode == "cod" else 0.9
    config.use_gradient_checkpointing = checkpointing
    torch.manual_seed(7)
    policy = LongWAMPolicy(config)
    action_rope = policy.dit.action.rope_cos.clone()
    video_rope = policy.dit.video.rope.freqs_cos.clone()
    policy.bfloat16()
    torch.testing.assert_close(policy.dit.action.rope_cos, action_rope, atol=0, rtol=0)
    torch.testing.assert_close(policy.dit.video.rope.freqs_cos, video_rope, atol=0, rtol=0)
    policy.float()
    pre, post = make_pre_post_processors(config, dataset_stats=stats(config))
    assert any(type(step) is NormalizerProcessorStep for step in pre.steps)
    assert any(type(step) is TokenizerProcessorStep for step in pre.steps)
    assert list(config.training_sampler.offsets.observation[FeatureType.VISUAL]) == list(range(-16, 17, 4))
    frozen = {n: p.clone() for n, p in policy.named_parameters() if not p.requires_grad}
    trainable = {n: p.clone() for n, p in policy.named_parameters() if p.requires_grad}
    optimizer = config.get_optimizer_preset().build(policy.get_optim_params())
    training_batch = batch(config, temporal=True)
    for key, size in zip(config.camera_keys, ((16, 32), (32, 16)), strict=True):
        training_batch[key] = torch.rand(*training_batch[key].shape[:-2], *size)
    loss, metrics = policy(pre(training_batch))
    assert torch.isfinite(loss)
    assert set(metrics) == {"loss_video", "loss_action"}
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())
    optimizer.step()
    for prefix in ("dit.video.", "dit.action.", "proprio_encoder."):
        assert any(
            not torch.equal(trainable[n], p) for n, p in policy.named_parameters() if n.startswith(prefix)
        )
    assert all(torch.equal(frozen[n], p) for n, p in policy.named_parameters() if n in frozen)
    save = tmp_path / "native"
    policy.save_pretrained(save)
    pre.save_pretrained(save, config_filename="policy_preprocessor.json")
    post.save_pretrained(save, config_filename="policy_postprocessor.json")
    restored = LongWAMPolicy.from_pretrained(save, strict=True)
    loaded_pre, loaded_post = make_pre_post_processors(config, pretrained_path=save)
    policy.eval()
    original = SyncInferenceEngine(policy, pre, post)
    loaded = SyncInferenceEngine(restored, loaded_pre, loaded_post)
    for tick in range(config.n_action_steps + 1):  # two chunks
        observation = batch(config, value=tick / 4)
        expected = original.step(dict(observation), float(tick))
        actual = loaded.step(dict(observation), float(tick))
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        assert actual.shape == (1, config.action_dim)
    chunk = restored.predict_action_chunk(loaded_pre(window(config)))["action"]
    assert chunk.shape == (1, config.prediction_steps, config.action_dim)
    assert torch.isfinite(chunk).all()
    # An instruction switch re-encodes the text context.
    context = restored._text_context
    changed = loaded_pre(window(config, value=0.75, task="place"))
    restored.predict_action_chunk(changed)
    torch.testing.assert_close(restored._language[0], changed[OBS_LANGUAGE_TOKENS])
    assert restored._text_context is not context
    restored.reset()
    assert restored._language is None and restored._text_context is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", ["idm", "cod"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("autocast", [False, True])
def test_training_parameter_and_optimizer_precision(config, tmp_path, device, mode, dtype, autocast):
    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA with BF16 support")
    torch.manual_seed(7)
    config.denoising, config.imagine_sigma = mode, 0 if mode == "cod" else 0.9
    config.use_gradient_checkpointing = True
    # Save FP32 values first so loading into BF16 cannot silently pass an FP32 test.
    initial = LongWAMPolicy(config)
    checkpoint = tmp_path / "precision"
    initial.save_pretrained(checkpoint)
    config.dtype, config.device = dtype, device
    policy = LongWAMPolicy.from_pretrained(checkpoint, config=config, strict=True).train()
    for name, parameter in policy.named_parameters():
        assert parameter.dtype == dtype
        torch.testing.assert_close(
            parameter, initial.get_parameter(name).to(device=device, dtype=dtype), atol=0, rtol=0
        )
    before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
    optimizer = config.get_optimizer_preset().build(policy.get_optim_params())
    pre, _ = make_pre_post_processors(config, dataset_stats=stats(config))
    training_batch = pre(batch(config, temporal=True))
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
        loss, _ = policy(training_batch)
    assert torch.isfinite(loss)
    loss.backward()
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    assert trainable
    for parameter in trainable:
        assert parameter.grad is not None
        assert parameter.grad.dtype == dtype
        assert torch.isfinite(parameter.grad).all()
    optimizer.step()
    for parameter in trainable:
        for moment in ("exp_avg", "exp_avg_sq"):
            assert optimizer.state[parameter][moment].dtype == dtype
            assert torch.isfinite(optimizer.state[parameter][moment]).all()
    for prefix in ("dit.video.", "dit.action.", "proprio_encoder."):
        assert any(
            not torch.equal(before[name], parameter)
            for name, parameter in policy.named_parameters()
            if name.startswith(prefix)
        )
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None
            torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["idm", "cod"])
def test_strided_history_window_and_padding(config, mode):
    config.denoising, config.imagine_sigma = mode, 0 if mode == "cod" else 0.9
    policy = LongWAMPolicy(config)
    pre, post = make_pre_post_processors(config, dataset_stats=stats(config))
    seen = []
    predict = policy.predict_action_chunk

    def record(batch, **kwargs):
        seen.append(batch)
        return predict(batch, **kwargs)

    policy.predict_action_chunk = record
    executor = SyncInferenceEngine(policy, pre, post)
    for step in range(25):
        executor.step(batch(config, value=step / 25), float(step))
    # Every 4th of the last 16 ticks; before the episode, the first frame, marked as padding.
    camera = config.camera_keys[0]
    first, last = seen[0], seen[-1]
    expected_pixels = (torch.tensor([8, 12, 16, 20, 24]) / 25 * 255).round()
    torch.testing.assert_close(last[camera][0, :, 0, 0, 0], expected_pixels * (2 / 255) - 1)
    assert not last[f"pad.time.{camera}"].any()
    assert first[f"pad.time.{camera}"].tolist() == [[True] * 4 + [False]]
    assert torch.equal(first[camera][:, 0], first[camera][:, -1])
    data = pre(batch(config, temporal=True))
    data["pad.time.action"].fill_(True)
    for key in config.camera_keys:
        data[f"pad.time.{key}"].fill_(True)
    loss, _ = policy(data)
    assert loss.item() == 0


@pytest.mark.parametrize("mode", ["idm", "cod"])
@pytest.mark.parametrize("seed", [1, None])
def test_inference_seed_across_chunks_and_reset(config, mode, seed):
    config.denoising, config.inference_seed = mode, seed
    policy = LongWAMPolicy(config).eval()
    pre, _ = make_pre_post_processors(config, dataset_stats=stats(config))
    observation = pre(window(config))
    before = torch.get_rng_state().clone()
    first = policy.predict_action_chunk(observation)["action"]
    second = policy.predict_action_chunk(observation)["action"]
    policy.reset()
    third = policy.predict_action_chunk(observation)["action"]
    if seed is not None:
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        torch.testing.assert_close(first, third, atol=0, rtol=0)
        assert torch.equal(before, torch.get_rng_state())
    else:
        assert not torch.equal(first, second)
        assert not torch.equal(second, third)
        assert not torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("boundary", ["meta", "assigned_state"])
def test_restore_shared_text_weights_after_loading_boundary(config, boundary):
    policy = LongWAMPolicy(config)
    assert policy.text_encoder.shared.weight is policy.text_encoder.encoder.embed_tokens.weight
    if boundary == "meta":
        policy.to("meta")
    else:
        state = {name: value.clone() for name, value in policy.state_dict().items()}
        policy.load_state_dict(state, assign=True)
    assert policy.text_encoder.shared.weight is not policy.text_encoder.encoder.embed_tokens.weight
    policy.tie_weights()
    assert policy.text_encoder.shared.weight is policy.text_encoder.encoder.embed_tokens.weight
    assert not policy.text_encoder.shared.weight.requires_grad
