#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_model, save_model
from torch import nn

pytest.importorskip("transformers", reason="fastwam requires the `fastwam` extra (transformers)")
pytest.importorskip("diffusers", reason="fastwam requires the `fastwam` extra (diffusers)")

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies import FastWAMConfig, get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy
from lerobot.policies.fastwam.processor_fastwam import FastWAMActionToggleProcessorStep
from lerobot.policies.fastwam.wan import ActionDiT, FastWAM, MoT
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    RelativeActionsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.feature_spec import FeatureSpec


class FakeFastWAMCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.dit = nn.Linear(2, 2)
        self.encode_prompt_calls: list[list[str]] = []

    def training_loss(self, sample, reduction="mean"):
        assert sample["video"].ndim == 5
        assert sample["context"].ndim == 3
        zero = sample[ACTION].sum() * 0.0
        if reduction == "none":
            return zero + torch.ones(sample[ACTION].shape[0]), {"loss_action": 1.0}
        return zero + torch.tensor(1.0), {"loss_action": 1.0}

    def encode_prompt(self, prompt):
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        self.encode_prompt_calls.append(prompts)
        return torch.zeros(len(prompts), 5, 4096), torch.ones(len(prompts), 5, dtype=torch.bool)

    def infer_action(self, **kwargs):
        return {"action": torch.ones(1, kwargs["action_horizon"], 3)}


def test_fastwam_is_registered_and_publicly_exported():
    cfg = make_policy_config(
        "fastwam",
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        base_model_id=None,
    )

    assert isinstance(cfg, FastWAMConfig)
    assert cfg.type == "fastwam"
    assert get_policy_class("fastwam") is FastWAMPolicy


def test_config_validates_features_model_ids_and_saved_auto_route(tmp_path):
    cfg = FastWAMConfig()
    cfg.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())

    assert saved["pretrained_path"] is None
    assert cfg.image_features["observation.images.image"].type == FeatureType.VISUAL
    assert cfg.action_feature.shape == (7,)
    assert cfg.robot_state_feature.shape == (8,)
    with pytest.raises(ValueError, match="image feature"):
        FastWAMConfig(input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(8,))})
    with pytest.raises(ValueError, match="proprio_dim"):
        FastWAMConfig(proprio_dim=None, use_relative_actions=True)
    assert FastWAMConfig(tokenizer_model_id="somebody/other-tokenizer").tokenizer_model_id == (
        "somebody/other-tokenizer"
    )


def test_preprocessor_passes_images_through_and_postprocessor_toggles_actions(tmp_path):
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(2, 2),
        device="cpu",
        toggle_action_dimensions=[-1],
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 2, 2)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        base_model_id=None,
    )
    dataset_stats = {
        "observation.images.image": {
            "mean": torch.full((3, 1, 1), 0.2),
            "std": torch.full((3, 1, 1), 0.1),
        },
        OBS_STATE: {
            "mean": torch.tensor([1.0, 3.0]),
            "std": torch.tensor([2.0, 4.0]),
        },
        ACTION: {
            "mean": torch.zeros(3),
            "std": torch.ones(3),
        },
    }

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_stats)
    processed = preprocessor(
        {
            "observation.images.image": torch.tensor(
                [
                    [[0.0, 0.5], [1.0, 0.5]],
                    [[0.0, 0.5], [1.0, 0.5]],
                    [[0.0, 0.5], [1.0, 0.5]],
                ]
            ),
            OBS_STATE: torch.tensor([3.0, 7.0]),
        }
    )
    preprocessor.save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    postprocessor.save_pretrained(tmp_path, config_filename="policy_postprocessor.json")
    _, loaded_postprocessor = make_pre_post_processors(cfg, pretrained_path=str(tmp_path))

    # VISUAL normalization is IDENTITY
    expected_image = torch.tensor(
        [[[[0.0, 0.5], [1.0, 0.5]], [[0.0, 0.5], [1.0, 0.5]], [[0.0, 0.5], [1.0, 0.5]]]]
    )
    assert preprocessor.name == "policy_preprocessor"
    assert postprocessor.name == "policy_postprocessor"
    assert torch.allclose(processed["observation.images.image"], expected_image)
    assert torch.allclose(processed[OBS_STATE], torch.tensor([[1.0, 1.0]]))
    assert torch.equal(dataset_stats["observation.images.image"]["mean"], torch.full((3, 1, 1), 0.2))
    assert any(isinstance(step, FastWAMActionToggleProcessorStep) for step in loaded_postprocessor.steps)
    assert torch.equal(
        loaded_postprocessor(torch.tensor([[0.25, 0.5, 1.0]])), torch.tensor([[0.25, 0.5, -1.0]])
    )


@pytest.mark.parametrize("saved_with_relative_pair", [False, True])
def test_relative_actions_opt_in_on_a_saved_checkpoint(tmp_path, saved_with_relative_pair):
    # `lerobot/fastwam_base` predates relative actions and has no relative/absolute steps; a
    # checkpoint saved by the current code has a disabled pair. Both must accept the training opt-in.
    names = ["j0", "j1", "gripper"]
    kwargs = {"action_dim": 3, "proprio_dim": 3, "device": "cpu", "base_model_id": None}
    stats = {key: {"mean": torch.zeros(3), "std": torch.ones(3)} for key in (OBS_STATE, ACTION)}
    preprocessor, postprocessor = make_pre_post_processors(FastWAMConfig(**kwargs), dataset_stats=stats)
    if not saved_with_relative_pair:
        preprocessor.steps = [
            s for s in preprocessor.steps if not isinstance(s, RelativeActionsProcessorStep)
        ]
        postprocessor.steps = [
            s for s in postprocessor.steps if not isinstance(s, AbsoluteActionsProcessorStep)
        ]
    preprocessor.save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    postprocessor.save_pretrained(tmp_path, config_filename="policy_postprocessor.json")

    cfg = FastWAMConfig(**kwargs, use_relative_actions=True, action_feature_names=names)
    # Eval and rollout pass no relative override: the checkpoint's processors are kept as saved.
    preprocessor, _ = make_pre_post_processors(cfg, pretrained_path=str(tmp_path))
    relative_steps = [s for s in preprocessor.steps if isinstance(s, RelativeActionsProcessorStep)]
    assert [s.enabled for s in relative_steps] == ([False] if saved_with_relative_pair else [])

    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(tmp_path),
        # What lerobot_train sends when fine-tuning with `use_relative_actions=true`.
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "relative_actions_processor": {
                "enabled": True,
                "exclude_joints": ["gripper"],
                "action_names": names,
            },
        },
        postprocessor_overrides={"absolute_actions_processor": {"enabled": True}},
    )

    pre_types = [type(step) for step in preprocessor.steps]
    post_types = [type(step) for step in postprocessor.steps]
    assert pre_types.index(RelativeActionsProcessorStep) + 1 == pre_types.index(NormalizerProcessorStep)
    assert post_types.index(UnnormalizerProcessorStep) + 1 == post_types.index(AbsoluteActionsProcessorStep)
    state = torch.tensor([[1.0, 2.0, 3.0]])
    processed = preprocessor({OBS_STATE: state, ACTION: torch.tensor([[[2.0, 2.0, 0.5]]])})
    assert torch.equal(processed[ACTION], torch.tensor([[[1.0, 0.0, 0.5]]]))
    assert torch.equal(postprocessor(torch.tensor([[[1.0, 0.0, 0.5]]])), torch.tensor([[[2.0, 2.0, 0.5]]]))


def test_forward_returns_per_sample_losses_under_reduction_none(monkeypatch):
    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: FakeFastWAMCore())
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(16, 16),
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 16)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        base_model_id=None,
    )
    policy = FastWAMPolicy(cfg)
    batch = {
        "observation.images.image": torch.zeros(2, 3, 16, 16),
        OBS_STATE: torch.zeros(2, 2),
        ACTION: torch.zeros(2, 4, 3),
        "context": torch.zeros(2, 5, 4096),
        "context_mask": torch.ones(2, 5, dtype=torch.bool),
    }

    scalar_loss, _ = policy.forward(batch)
    per_sample_loss, _ = policy.forward(batch, reduction="none")

    assert scalar_loss.shape == ()
    assert per_sample_loss.shape == (2,)


def test_forward_masks_padded_video_frames_with_the_camera_padding(monkeypatch):
    """Frames past the end of the episode (camera `pad.time.*` from delta-timestamp loading) reach the core
    as `image_is_pad`, which drops them from the video loss."""
    samples = []

    class CapturingCore(FakeFastWAMCore):
        def training_loss(self, sample, reduction="mean"):
            samples.append(sample)
            return super().training_loss(sample, reduction=reduction)

    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: CapturingCore())
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(16, 32),
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 16)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 16)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        base_model_id=None,
    )
    policy = FastWAMPolicy(cfg)
    is_pad = torch.tensor([[False] * 5, [False, False, False, True, True]])
    batch = {
        "observation.images.image": torch.zeros(2, 5, 3, 16, 16),
        "observation.images.wrist": torch.zeros(2, 5, 3, 16, 16),
        "pad.time.observation.images.image": is_pad,
        "pad.time.observation.images.wrist": is_pad,
        OBS_STATE: torch.zeros(2, 2),
        ACTION: torch.zeros(2, 4, 3),
        "context": torch.zeros(2, 5, 4096),
        "context_mask": torch.ones(2, 5, dtype=torch.bool),
    }
    policy.forward(batch)
    assert samples[-1]["video"].shape == (2, 3, 5, 16, 32)
    assert torch.equal(samples[-1]["image_is_pad"], is_pad)
    # A single-frame batch (no per-frame padding) and a precomputed mask are left as they are.
    policy.forward({**batch, "pad.time.observation.images.image": torch.zeros(2, dtype=torch.bool)})
    assert "image_is_pad" not in samples[-1]
    own = torch.zeros(2, 5, dtype=torch.bool)
    policy.forward({**batch, "image_is_pad": own})
    assert samples[-1]["image_is_pad"] is own

    # The core drops padded frames from the video loss. With 2 frames per latent step, the steps are
    # [frame 0, frames 1-2, frames 3-4]; the second sample's last step is padding and is left out.
    core = SimpleNamespace(vae=SimpleNamespace(temporal_downsample_factor=2))
    loss_tokens = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 30.0]])
    pred = loss_tokens.sqrt()[:, None, :, None, None]
    target = torch.zeros_like(pred)
    pad = torch.tensor([[False] * 5, [False, False, False, True, True]])
    per_sample = FastWAM._compute_video_loss_per_sample(core, pred, target, pad, True)
    torch.testing.assert_close(per_sample, torch.tensor([2.0, 1.5]))


@pytest.mark.dataset
def test_rabc_sample_weighter_uses_the_full_action_horizon(monkeypatch):
    hf_datasets = pytest.importorskip("datasets")
    from types import SimpleNamespace

    from lerobot.rewards.sarm import rabc
    from lerobot.rewards.scoring import SignalDescriptor
    from lerobot.utils.sample_weighting import SampleWeightingConfig, make_sample_weighter

    scores = hf_datasets.Dataset.from_dict(
        {
            "index": list(range(40)),
            "episode_index": [0] * 40,
            "frame_index": list(range(40)),
            "progress": [0.0] * 40,
        }
    )
    monkeypatch.setattr(rabc, "load_scores", lambda dataset, name, columns: scores.select_columns(columns))
    monkeypatch.setattr(
        rabc,
        "load_signal_descriptors",
        lambda dataset, name: {
            "progress": SignalDescriptor(description="Task progress.", greater_is_better=True)
        },
    )

    cfg = FastWAMConfig(action_horizon=16, n_action_steps=4, base_model_id=None)
    weighter = make_sample_weighter(
        SampleWeightingConfig(type="rabc", score_name="sarm", signal_name="progress"),
        SimpleNamespace(config=cfg),
        torch.device("cpu"),
        dataset=SimpleNamespace(
            meta=SimpleNamespace(
                total_frames=40,
                total_episodes=1,
                episodes=[{"dataset_from_index": 0, "dataset_to_index": 40}],
            ),
            episodes=None,
        ),
    )
    assert weighter.chunk_size == 16


def test_policy_forward_and_predict_action_adapt_lerobot_batches(monkeypatch):
    captured = []

    class CapturingCore(FakeFastWAMCore):
        def infer_action(self, **kwargs):
            captured.append(
                {
                    "image_shape": tuple(kwargs["input_image"].shape),
                    "proprio_shape": tuple(kwargs["proprio"].shape),
                    "prompt": kwargs["prompt"],
                    "context_shape": tuple(kwargs["context"].shape),
                    "compile_action_infer": kwargs["compile_action_infer"],
                }
            )
            return {"action": torch.full((1, kwargs["action_horizon"], 3), float(len(captured)))}

    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: CapturingCore())
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(16, 16),
        compile_action_infer=True,
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 16)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        base_model_id=None,
    )
    policy = FastWAMPolicy(cfg)

    loss, metrics = policy.forward(
        {
            "observation.images.image": torch.zeros(1, 3, 16, 16),
            OBS_STATE: torch.zeros(1, 2),
            ACTION: torch.zeros(1, 4, 3),
            "context": torch.zeros(1, 5, 4096),
            "context_mask": torch.ones(1, 5, dtype=torch.bool),
        }
    )
    action = policy.predict_action_chunk(
        {
            "observation.images.image": torch.stack(
                [
                    torch.zeros(3, 16, 16),
                    torch.ones(3, 16, 16),
                ]
            ),
            OBS_STATE: torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
            "task": ["task 0", "task 1"],
        }
    )

    assert loss.item() == 1.0
    assert metrics["loss_action"] == 1.0
    assert action.shape == (2, 4, 3)
    assert action[:, 0, 0].tolist() == [1.0, 2.0]
    assert [item["image_shape"] for item in captured] == [(1, 3, 16, 16), (1, 3, 16, 16)]
    assert [item["proprio_shape"] for item in captured] == [(1, 2), (1, 2)]
    # The task is encoded once per episode and the cached context is forwarded instead of the raw
    # prompt, so `infer_action` sees `prompt=None` and a per-item slice of the encoded context.
    assert [item["prompt"] for item in captured] == [None, None]
    assert [item["context_shape"] for item in captured] == [(1, 5, 4096), (1, 5, 4096)]
    assert policy.model.encode_prompt_calls == [
        [
            cfg.prompt_template.format(task="task 0"),
            cfg.prompt_template.format(task="task 1"),
        ]
    ]
    assert all(item["compile_action_infer"] for item in captured)

    # A second call with the same tasks reuses the cache; `reset()` drops it.
    policy.predict_action_chunk(
        {
            "observation.images.image": torch.stack([torch.zeros(3, 16, 16), torch.ones(3, 16, 16)]),
            OBS_STATE: torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
            "task": ["task 0", "task 1"],
        }
    )
    assert len(policy.model.encode_prompt_calls) == 1
    policy.reset()
    policy.predict_action_chunk(
        {
            "observation.images.image": torch.stack([torch.zeros(3, 16, 16), torch.ones(3, 16, 16)]),
            OBS_STATE: torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
            "task": ["task 0", "task 1"],
        }
    )
    assert len(policy.model.encode_prompt_calls) == 2


def test_predicted_video_splits_the_clip_back_into_cameras(monkeypatch):
    class VideoCore(FakeFastWAMCore):
        def infer_video(self, **kwargs):
            assert kwargs["num_video_frames"] == 5
            assert kwargs["prompt"] is None and kwargs["context"] is not None
            clip = torch.zeros(5, 16, 32, 3, dtype=torch.uint8)
            for t in range(5):
                clip[t, :, :16] = t
                clip[t, :, 16:] = 10 + t
            return clip

    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: VideoCore())
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=None,
        action_horizon=8,
        n_action_steps=4,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(16, 32),
        return_predicted_video=True,
        input_features={
            # Unequal declared widths: the input stacking still resizes each camera to 16 wide.
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 24)),
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 8)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        base_model_id=None,
    )
    policy = FastWAMPolicy(cfg)
    # Rollout's --use_torch_compile wraps predict_action_chunk, so select_action must go through it.
    chunk_calls = []
    predict_action_chunk = policy.predict_action_chunk
    policy.predict_action_chunk = lambda *args, **kwargs: chunk_calls.append(1) or predict_action_chunk(
        *args, **kwargs
    )
    batch = {
        "observation.images.top": torch.zeros(1, 3, 16, 16),
        "observation.images.wrist": torch.zeros(1, 3, 16, 16),
        "task": "task",
    }

    outputs = [policy.select_action(batch) for _ in range(4)]

    assert chunk_calls == [1]
    assert [isinstance(output, dict) for output in outputs] == [True, False, True, False]
    for output, t in ((outputs[0], 1), (outputs[2], 2)):
        frames = output["prediction"]["observation"]
        assert set(frames) == {"observation.images.top", "observation.images.wrist"}
        assert frames["observation.images.top"].shape == (1, 3, 16, 16)
        assert frames["observation.images.top"].unique().tolist() == [t]
        assert frames["observation.images.wrist"].unique().tolist() == [10 + t]


def _tiny_fastwam() -> FastWAM:
    expert_kwargs = {
        "hidden_dim": 8,
        "action_dim": 3,
        "ffn_dim": 16,
        "text_dim": 8,
        "freq_dim": 8,
        "eps": 1.0e-6,
        "num_heads": 2,
        "attn_head_dim": 4,
        "num_layers": 1,
        "fp32_attention": False,
    }
    video_expert = ActionDiT(**expert_kwargs)
    action_expert = ActionDiT(**expert_kwargs)
    mot = MoT(
        mixtures={"video": video_expert, "action": action_expert},
        mot_checkpoint_mixed_attn=False,
    )
    return FastWAM(
        video_expert=video_expert,
        action_expert=action_expert,
        mot=mot,
        vae=nn.Identity(),
        text_dim=8,
    )


def test_cached_inference_paths_support_fullgraph_compile():
    torch.manual_seed(0)
    model = _tiny_fastwam().eval()
    video_expert, mot = model.video_expert, model.mot
    video_tokens = torch.randn(1, 3, 8)
    video_freqs = video_expert.freqs[:3].view(3, 1, -1)
    video_t_mod = torch.zeros(1, 6, 8)
    video_context = torch.randn(1, 2, 8)
    action_context = torch.randn(1, 2, 8)
    video_context_mask = torch.ones(1, 3, 2, dtype=torch.bool)
    action_context_mask = torch.ones(1, 2, 2, dtype=torch.bool)
    video_attention_mask = torch.ones(3, 3, dtype=torch.bool)
    attention_mask = torch.ones(5, 5, dtype=torch.bool)
    action_latents = torch.randn(1, 2, 3)

    compiled_prefill = torch.compile(mot.prefill_video_cache, backend="eager", fullgraph=True)
    compiled_action = torch.compile(
        model._predict_action_noise_with_cache,
        backend="eager",
        fullgraph=True,
    )

    with torch.no_grad():
        video_cache = compiled_prefill(
            video_tokens=video_tokens,
            video_freqs=video_freqs,
            video_t_mod=video_t_mod,
            video_context_payload={"context": video_context, "mask": video_context_mask},
            video_attention_mask=video_attention_mask,
        )
        expected = model._predict_action_noise_with_cache(
            latents_action=action_latents,
            timestep_action=torch.zeros(1),
            context=action_context,
            context_mask=action_context_mask[:, 0],
            video_kv_cache=video_cache,
            attention_mask=attention_mask,
            video_seq_len=3,
        )
        output = compiled_action(
            latents_action=action_latents,
            timestep_action=torch.zeros(1),
            context=action_context,
            context_mask=action_context_mask[:, 0],
            video_kv_cache=video_cache,
            attention_mask=attention_mask,
            video_seq_len=3,
        )

    assert len(video_cache) == 1
    assert output.shape == (1, 2, 3)
    torch.testing.assert_close(output, expected)


class CoreWithFrozenComponents(FakeFastWAMCore):
    """Fake core mirroring the real one: frozen VAE / text encoder held as
    *unregistered* attributes (via `object.__setattr__`) so they are excluded from
    `state_dict()` and the saved checkpoint, but still moved by the `_apply` override."""

    def __init__(self):
        super().__init__()
        object.__setattr__(self, "vae", nn.Linear(2, 2))
        object.__setattr__(self, "text_encoder", nn.Linear(2, 2))
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.vae._apply(fn)
        self.text_encoder._apply(fn)
        return self


@pytest.mark.parametrize(
    "model_device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA loading requires CUDA"),
        ),
    ],
)
@pytest.mark.parametrize("map_location", ["cpu", "cuda:0"])
def test_checkpoint_load_stages_weights_on_cpu(monkeypatch, tmp_path, model_device, map_location):
    reference = FakeFastWAMCore().to(dtype=torch.bfloat16)
    checkpoint = tmp_path / "model.safetensors"
    save_model(reference, checkpoint)
    target = FakeFastWAMCore().to(device=model_device, dtype=torch.bfloat16)
    original_parameters = dict(target.named_parameters())

    def load_on_cpu(model, filename, *, strict, device):
        assert device == "cpu"
        return load_model(model, filename, strict=strict, device=device)

    monkeypatch.setattr("lerobot.policies.pretrained.load_model_as_safetensor", load_on_cpu)
    loaded = FastWAMPolicy._load_as_safetensor(target, str(checkpoint), map_location, strict=True)

    assert loaded is target
    for name, parameter in target.named_parameters():
        assert parameter is original_parameters[name], name
        assert parameter.device == torch.device(model_device), name
        assert parameter.dtype == torch.bfloat16, name
    torch.testing.assert_close(
        {name: tensor.cpu() for name, tensor in target.state_dict().items()},
        reference.state_dict(),
        rtol=0,
        atol=0,
    )


def test_from_pretrained_uses_base_loader_and_skips_wan_backbone(monkeypatch, tmp_path):
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        base_model_id=None,
    )

    def build_core(self, config):
        core = CoreWithFrozenComponents()
        with torch.no_grad():
            core.dit.weight.fill_(0.5)
        return core

    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", build_core)

    reference = FastWAMPolicy(cfg)
    with torch.no_grad():
        reference.model.dit.weight.fill_(1.25)  # a distinctive, trained-looking weight
    reference.save_pretrained(tmp_path)

    # Building from Wan2.2 must never happen on a checkpoint load.
    def fail_if_wan_pretrained_is_loaded(*args, **kwargs):
        raise AssertionError("from_pretrained must not initialize or download the Wan2.2 backbone")

    monkeypatch.setattr(
        "lerobot.policies.fastwam.wan.modular.FastWAM.from_wan22_pretrained",
        fail_if_wan_pretrained_is_loaded,
    )

    policy = FastWAMPolicy.from_pretrained(tmp_path)

    assert isinstance(policy.model, CoreWithFrozenComponents)
    # The bundled checkpoint weights overwrote the freshly built (0.5) DiT weights.
    assert torch.allclose(policy.model.dit.weight, torch.full_like(policy.model.dit.weight, 1.25))


def test_save_pretrained_excludes_frozen_components(monkeypatch, tmp_path):
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        base_model_id=None,
    )
    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: CoreWithFrozenComponents())
    policy = FastWAMPolicy(cfg)

    save_dir = tmp_path / "saved"
    policy.save_pretrained(save_dir)

    assert (save_dir / "model.safetensors").is_file()
    # No Wan sidecar files either: the frozen backbone comes from the diffusers repo.
    assert not (save_dir / "Wan2.2_VAE.safetensors").exists()
    assert not (save_dir / "google").exists()

    with safe_open(save_dir / "model.safetensors", framework="pt") as f:
        keys = set(f.keys())
    # Lean checkpoint: only the trainable DiT is saved; the frozen VAE / UMT5 text
    # encoder are excluded (loaded from the diffusers/transformers repos at init).
    assert any(key.startswith("model.dit.") for key in keys)
    assert not any(key.startswith("model.vae.") for key in keys)
    assert not any(key.startswith("model.text_encoder.") for key in keys)


def test_frozen_components_excluded_from_params_but_follow_device_moves(monkeypatch):
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        base_model_id=None,
    )
    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: CoreWithFrozenComponents())
    policy = FastWAMPolicy(cfg)

    # Unregistered: excluded from state_dict and from the optimizer's parameter set.
    sd = policy.state_dict()
    assert not any(k.startswith("model.vae.") or k.startswith("model.text_encoder.") for k in sd)
    param_names = [n for n, _ in policy.named_parameters()]
    assert not any("vae" in n or "text_encoder" in n for n in param_names)

    # ...but the `_apply` override still carries them through `.to()` (dtype stands in
    # for device on a CPU box), so they never strand off the rest of the model.
    policy.to(torch.float64)
    assert policy.model.dit.weight.dtype == torch.float64  # registered
    assert policy.model.vae.weight.dtype == torch.float64  # unregistered, moved via _apply
    assert policy.model.text_encoder.weight.dtype == torch.float64


def test_the_recorded_device_follows_device_moves():
    model = _tiny_fastwam()
    # Frozen VAE and text encoder stand-ins, kept out of the module tree like the real ones.
    object.__setattr__(model, "vae", nn.Linear(2, 2).requires_grad_(False))
    object.__setattr__(model, "text_encoder", nn.Linear(2, 2).requires_grad_(False))
    assert "_device_marker" not in model.state_dict()
    meta = torch.device("meta")

    # A policy moves the core from its own `_apply`, as this parent does. Meta stands in for a GPU.
    nn.Sequential(model).to("meta")
    assert model.device == model.vae.weight.device == model.text_encoder.weight.device == meta

    # Moving only the core's weights to the CPU, where FSDP2 CPU offload keeps them, leaves the device alone.
    model.mot.to_empty(device="cpu")
    assert model.device == meta


def test_pretrained_config_round_trips_fastwam_features(tmp_path):
    cfg = FastWAMConfig(action_dim=7, proprio_dim=8, image_size=(224, 448), base_model_id=None)
    cfg.save_pretrained(tmp_path)

    loaded = PreTrainedConfig.from_pretrained(tmp_path)

    assert loaded.type == "fastwam"
    assert loaded.image_features["observation.images.image"].type == FeatureType.VISUAL
    assert loaded.action_feature.shape == (7,)
    assert loaded.robot_state_feature.shape == (8,)


def test_vae_adapter_empty_build_encode_decode_shapes():
    """Offline glue check of the diffusers-backed VAE adapter (random weights).

    Validates the encode/decode contract — 48 latent channels, 16x spatial / 4x
    temporal compression, list-or-batch input, scaling round-trip — without any
    weight download. (Numerical fidelity vs the original Wan VAE is a separate,
    GPU + real-weights verification step.)
    """
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKLWan

    from lerobot.policies.fastwam.wan import WanVideoVAE38

    # Production always loads a real pretrained VAE from the diffusers repo; here we
    # build the same architecture with random weights and dummy standardization stats
    # to exercise the adapter's shape/scaling contract offline (fidelity is checked
    # separately, with real weights, on GPU).
    arch = {
        "base_dim": 160,
        "decoder_base_dim": 256,
        "z_dim": 48,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_scales": [],
        "temporal_downsample": [False, True, True],
        "dropout": 0.0,
        "is_residual": True,
        "in_channels": 12,
        "out_channels": 12,
        "patch_size": 2,
        "scale_factor_spatial": 16,
        "scale_factor_temporal": 4,
        "clip_output": False,
        "latents_mean": [0.0] * 48,
        "latents_std": [1.0] * 48,
    }
    raw = AutoencoderKLWan.from_config(arch)
    vae = WanVideoVAE38(dtype=torch.float32, device="cpu", pretrained=raw)
    assert vae.z_dim == 48
    assert vae.upsampling_factor == 16
    assert vae.temporal_downsample_factor == 4

    video = torch.rand(1, 3, 5, 32, 32) * 2 - 1  # [B,C,T,H,W] in [-1,1]
    latents = vae.encode(video)
    assert latents.shape == (1, 48, 2, 2, 2)  # T'=(5-1)//4+1, H'=W'=32//16

    decoded = vae.decode(latents)
    assert decoded.shape[0] == 1 and decoded.shape[1] == 3 and decoded.shape[-2:] == (32, 32)
    assert decoded.min() >= -1.0 and decoded.max() <= 1.0

    # list input is accepted and equals the batched path
    assert torch.equal(vae.encode([video[0]]), latents)


def test_chunk_serving_declares_the_horizon_and_accepts_any_camera_size(monkeypatch):
    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: FakeFastWAMCore())
    cfg = FastWAMConfig(
        action_dim=3,
        proprio_dim=2,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(16, 16),
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 16)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        base_model_id=None,
    )
    assert cfg.observation_delta_indices == [0, 1, 2, 3, 4]

    policy = FastWAMPolicy(cfg)
    spec = policy.chunk_inference_spec()

    assert (spec.prediction_steps, spec.execution_steps) == (4, 2)
    camera = FeatureSpec(
        "observation.images.image", (480, 640, 3), "uint8", kind="rgb", semantics="RGB pixels"
    )
    state = FeatureSpec(OBS_STATE, (2,), "float32", semantics="joint positions")
    policy.validate_chunk_input_features((camera, state))
    with pytest.raises(ValueError, match="RGB camera"):
        policy.validate_chunk_input_features((replace(camera, kind="tensor"), state))
    with pytest.raises(ValueError, match="Tensor feature shape"):
        policy.validate_chunk_input_features((camera, replace(state, shape=(3,))))
    with pytest.raises(ValueError, match="names must exactly match"):
        policy.validate_chunk_input_features((camera,))
    policy.config.n_obs_steps = 2
    with pytest.raises(ValueError, match="n_obs_steps=1"):
        policy.chunk_inference_spec()
