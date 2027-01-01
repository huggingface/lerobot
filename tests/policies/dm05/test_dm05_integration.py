#!/usr/bin/env python

# Copyright 2026 Dexmal and HuggingFace Inc. team. All rights reserved.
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

import fnmatch
import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

pytest.importorskip("transformers")

from lerobot.common.train_utils import generate_model_card, publish_trained_model
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.inference import FeatureSpec, ObservationSnapshot, PolicyRunner, SyncInferenceEngine
from lerobot.policies.dm05.configuration_dm05 import DM05Config
from lerobot.policies.dm05.core.modeling import (
    DM05CoreModelConfig,
    DM05ForCausalLM,
    masked_flow_matching_loss,
)
from lerobot.policies.dm05.core.tokenization import DM05Tokenization
from lerobot.policies.dm05.modeling_dm05 import DM05Policy, prepare_compiled_suffix_inputs
from lerobot.policies.dm05.processor_dm05 import (
    MODEL_INPUT_PREFIX,
    STATE_BINS,
    DM05ClipNormalizedProcessorStep,
    DM05StateBinsProcessorStep,
    DM05TokenizerProcessorStep,
    make_dm05_pre_post_processors,
)
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    RelativeActionsProcessorStep,
    UnnormalizerProcessorStep,
    create_transition,
    load_pretrained_policy_processors,
)
from lerobot.utils.constants import (
    ACTION,
    NOISE,
    OBS_STATE,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)


class _FakeProcessor:
    pass


def _tokenizer_step(pipeline) -> DM05TokenizerProcessorStep:
    """Return the step that owns DM05 tokenization and the Gemma assets."""
    return next(step for step in pipeline.steps if isinstance(step, DM05TokenizerProcessorStep))


def _dm05_config(**kwargs) -> DM05Config:
    config = DM05Config(
        device="cpu",
        chunk_size=2,
        n_action_steps=2,
        max_state_dim=32,
        max_action_dim=32,
        **kwargs,
    )
    config.input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 2, 2)),
    }
    config.output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,)),
    }
    return config


def _tiny_core_config() -> DM05CoreModelConfig:
    text = {
        "model_type": "gemma3_text",
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "max_position_embeddings": 128,
        "layer_types": ["full_attention", "full_attention"],
        "sliding_window": 4096,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 1,
    }
    vision = {
        "model_type": "siglip_vision_model",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_channels": 3,
        "image_size": 16,
        "patch_size": 8,
    }
    action = {**text, "vocab_size": 16}
    return DM05CoreModelConfig(
        vlm_config={
            "model_type": "gemma3",
            "text_config": text,
            "vision_config": vision,
            "mm_tokens_per_image": 4,
            "image_token_index": 127,
            "boi_token_index": 125,
            "eoi_token_index": 126,
        },
        action_config=action,
        action_dim=4,
        chunk_size=2,
        bf16=False,
        gradient_checkpointing=False,
        vlm_gradient_checkpointing=False,
        ae_gradient_checkpointing=False,
        freeze_vlm_embedding=False,
        llm_attn_implementation="eager",
        vision_attn_implementation="eager",
        action_attn_implementation="eager",
    )


def _save_tiny_real_processor(path: Path, *, memory: bool = False):
    """Create a network-free Gemma3Processor with DM05's real multimodal code path."""

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import Gemma3ImageProcessor, Gemma3Processor, PreTrainedTokenizerFast

    tokens = [f"<unused_{index}>" for index in range(128)]
    replacements = {
        0: "<pad>",
        1: "<eos>",
        2: "<bos>",
        3: "<unk>",
        4: "<start_of_turn>",
        5: "<end_of_turn>",
        6: "user",
        7: "model",
        8: "Task:",
        9: "State:",
        10: "Head",
        11: "image:",
        12: "pick",
        13: "0",
        14: "255",
        125: "<start_of_image>",
        126: "<end_of_image>",
        127: "<image_soft_token>",
    }
    if memory:
        replacements.update({15: "<unused0>", 16: "<unused1>", 17: "\n"})
    for index, token in replacements.items():
        tokens[index] = token
    backend = Tokenizer(WordLevel({token: index for index, token in enumerate(tokens)}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
        image_token="<image_soft_token>",
        boi_token="<start_of_image>",
        eoi_token="<end_of_image>",
        additional_special_tokens=[
            "<start_of_turn>",
            "<end_of_turn>",
            "<start_of_image>",
            "<end_of_image>",
            "<image_soft_token>",
            *(["<unused0>", "<unused1>", "\n"] if memory else []),
        ],
    )
    chat_template = """{% for message in messages %}<start_of_turn>{{ message['role'] }}
{% for item in message['content'] %}{% if item['type'] == 'image' %}<start_of_image>{% else %}{{ item['text'] }}{% endif %}{% endfor %}<end_of_turn>
{% endfor %}{% if add_generation_prompt %}<start_of_turn>model
{% endif %}"""
    processor = Gemma3Processor(
        Gemma3ImageProcessor(size={"height": 16, "width": 16}, do_pan_and_scan=False),
        tokenizer,
        chat_template=chat_template,
        image_seq_length=4,
    )
    processor.save_pretrained(path)
    return processor


def test_dm05_memory_real_forward_backward_and_checkpoint_roundtrip(tmp_path, monkeypatch):
    torch.manual_seed(0)
    processor_path = tmp_path / "source_processor"
    _save_tiny_real_processor(processor_path, memory=True)
    config = _dm05_config(
        use_memory=True,
        memory_image_key="observation.images.front",
        memory_frames=2,
        memory_stride=1,
        core_config=_tiny_core_config().to_dict(),
        processor_name_or_path=str(processor_path),
        dtype=torch.float32,
        vlm_gradient_checkpointing=False,
        ae_gradient_checkpointing=False,
    )
    config.max_state_dim = config.max_action_dim = 4
    policy = DM05Policy(config)
    # Gemma zero-initializes this projection; emulate nonzero pretrained weights for the gradient check.
    torch.nn.init.normal_(
        policy.model.model.vlm.model.multi_modal_projector.mm_input_projection_weight, std=0.02
    )
    stats = {key: {"q01": [-1.0] * 3, "q99": [1.0] * 3} for key in (OBS_STATE, ACTION)}
    pre, post = make_dm05_pre_post_processors(config, stats)
    observation = {
        OBS_STATE: torch.zeros(1, 3),
        "observation.images.front": torch.rand(1, 3, 3, 16, 16),
        "pad.time.observation.images.front": torch.tensor([[True, False, False]]),
        "task": ["pick"],
    }
    batch = pre({**observation, ACTION: torch.zeros(1, 2, 3)})
    pixels = batch[f"{MODEL_INPUT_PREFIX}history_pixel_values"].requires_grad_()
    assert pixels.shape == (1, 3, 16, 16)
    assert batch[f"{MODEL_INPUT_PREFIX}history_mask"].sum() == 16
    loss, _ = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert pixels.grad is not None and torch.isfinite(pixels.grad).all() and pixels.grad.abs().sum() > 0
    vision_tower = policy.model.model.vlm.model.vision_tower
    vision_model = getattr(vision_tower, "vision_model", vision_tower)
    vision_grad = vision_model.embeddings.patch_embedding.weight.grad
    assert vision_grad is not None and torch.isfinite(vision_grad).all() and vision_grad.abs().sum() > 0
    assert policy.model.model.action_out_proj.weight.grad is not None

    policy.config.diffusion_steps = 1
    noise = torch.randn(1, 2, 3)
    inference = pre(dict(observation))
    expected = post({**inference, **policy.predict_action_chunk({**inference, NOISE: noise})})[ACTION]
    checkpoint = tmp_path / "checkpoint"
    policy.save_pretrained(checkpoint)
    pre.save_pretrained(checkpoint, config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
    post.save_pretrained(checkpoint, config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json")
    saved = json.loads((checkpoint / f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json").read_text())
    tokenizer = next(step for step in saved["steps"] if step["registry_name"] == "dm05_tokenizer_processor")
    assert tokenizer["artifacts"]["processor_name_or_path"] == "dm05_processor"
    shutil.rmtree(processor_path)
    monkeypatch.chdir(tmp_path)
    reloaded = DM05Policy.from_pretrained("checkpoint", local_files_only=True, strict=True)
    loaded_pre, loaded_post = make_pre_post_processors(reloaded.config, pretrained_path="checkpoint")
    torch.testing.assert_close(reloaded.state_dict(), policy.state_dict(), atol=0, rtol=0)
    restored = loaded_pre(dict(observation))
    for key in ("input_ids", "attention_mask", "history_mask", "history_pixel_values"):
        torch.testing.assert_close(
            restored[f"{MODEL_INPUT_PREFIX}{key}"], batch[f"{MODEL_INPUT_PREFIX}{key}"]
        )
    reloaded.config.diffusion_steps = 1
    actual = loaded_post({**restored, **reloaded.predict_action_chunk({**restored, NOISE: noise})})[ACTION]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.isfinite(actual).all()


@pytest.mark.dataset
def test_dm05_memory_inference_batches_are_the_training_samples(tmp_path, empty_lerobot_dataset_factory):
    """At every chunk boundary DM05-MEM tokenizes the history a dataset sample holds at that frame."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    camera, frames = "observation.images.front", 10
    processor_path = tmp_path / "processor"
    _save_tiny_real_processor(processor_path, memory=True)
    config = _dm05_config(
        use_memory=True,
        memory_image_key=camera,
        memory_frames=2,
        memory_stride=2,
        diffusion_steps=1,
        core_config=_tiny_core_config().to_dict(),
        processor_name_or_path=str(processor_path),
        dtype=torch.float32,
    )
    config.max_state_dim = config.max_action_dim = 4
    names = ["a", "b", "c"]
    features = {
        OBS_STATE: {"dtype": "float32", "shape": (3,), "names": names},
        camera: {"dtype": "image", "shape": (3, 16, 16), "names": ["channels", "height", "width"]},
        ACTION: {"dtype": "float32", "shape": (3,), "names": names},
    }
    dataset = empty_lerobot_dataset_factory(root=tmp_path / "ds", features=features, use_videos=False)
    for _ in range(frames):
        image = torch.rand(3, 16, 16)
        dataset.add_frame({OBS_STATE: torch.zeros(3), camera: image, ACTION: torch.zeros(3), "task": "pick"})
    dataset.save_episode()
    dataset.finalize()
    loaded = LeRobotDataset(dataset.repo_id, root=dataset.root, sampler=config.training_sampler)

    policy = DM05Policy(config)
    stats = {key: {"q01": [-1.0] * 3, "q99": [1.0] * 3} for key in (OBS_STATE, ACTION)}
    pre, post = make_dm05_pre_post_processors(config, stats)
    batches = []
    predict = policy.predict_action_chunk
    policy.predict_action_chunk = lambda batch: batches.append(batch) or predict(batch)
    engine = SyncInferenceEngine(policy, pre, post)
    calls = []
    for t in range(len(loaded)):  # the sampler drops the frames whose chunk ends past the episode
        if not engine.queued_actions:
            calls.append(t)
        sample = loaded[t]
        engine.step(
            {OBS_STATE: sample[OBS_STATE][None], camera: sample[camera][-1][None], "task": ["pick"]}, t
        )

    assert calls == list(range(0, len(loaded), 2))
    for t, batch in zip(calls, batches, strict=True):
        sample = loaded[t]
        expected = pre(
            {
                OBS_STATE: sample[OBS_STATE][None],
                camera: sample[camera][None],  # offsets -4, -2, 0
                f"pad.time.{camera}": sample[f"pad.time.{camera}"][None],
                "task": [sample["task"]],
            }
        )
        assert (
            batch[f"{MODEL_INPUT_PREFIX}history_mask"].sum()
            == 16 * (~sample[f"pad.time.{camera}"][:-1]).sum()
        )
        for key in ("input_ids", "attention_mask", "history_mask", "history_pixel_values", "pixel_values"):
            name = f"{MODEL_INPUT_PREFIX}{key}"
            assert (name in batch) == (name in expected), (t, key)
            if name in batch:
                torch.testing.assert_close(batch[name], expected[name], atol=0, rtol=0)


def test_dm05_config_defaults_and_validation(monkeypatch, tmp_path):
    config = make_policy_config(policy_type="dm05", chunk_size=10, n_action_steps=10)
    config.validate_features()

    assert isinstance(config, DM05Config)
    assert get_policy_class("dm05") is DM05Policy
    assert config.pretrained_name_or_path == "Dexmal/DM05"
    assert config.license == "gemma"
    assert (
        config.use_relative_actions,
        config.add_state,
    ) == (False, True)
    assert config.input_features[OBS_STATE].shape == (14,)
    assert config.output_features[ACTION].shape == (14,)
    assert config.get_optimizer_preset().type == "adamw"
    monkeypatch.setattr("lerobot.common.train_utils.ModelCard.validate", lambda _self: None)
    assert generate_model_card(config).data.license == "gemma"
    for invalid_steps in (0, -1):
        with pytest.raises(ValueError, match="diffusion_steps must be positive"):
            DM05Config(diffusion_steps=invalid_steps)
    with pytest.raises(ValueError, match="exactly 256 state bins"):
        DM05Config(n_bins=128)

    relative_config = _dm05_config(use_relative_actions=True)
    relative_config.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(4,))
    with pytest.raises(ValueError, match="equal state/action dimensions"):
        relative_config.validate_features()
    relative_config.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(3,))
    relative_config.normalization_mapping["ACTION"] = NormalizationMode.MEAN_STD
    with pytest.raises(ValueError, match="do not support MEAN_STD"):
        relative_config.validate_features()

    core_mismatch_config = _dm05_config()
    core_mismatch_config.core_config = {"action_dim": 31}
    with pytest.raises(ValueError, match="must match DM05 core action_dim"):
        core_mismatch_config.validate_features()

    config.save_pretrained(tmp_path)
    saved_config = json.loads((tmp_path / "config.json").read_text())
    assert not {"norm_stats_sample_size", "norm_stats_sample_seed"} & saved_config.keys()


def test_dm05_tokenization_builds_opendm_style_user_content_without_random_branches():
    tokenization = DM05Tokenization(
        processor=_FakeProcessor(),
        add_state=False,
    )
    images = [torch.zeros(3, 1, 1), torch.ones(3, 1, 1)]
    meta = {
        "robot_type": "franka",
        "control_mode": "relative",
        "dataset_meta": {"image_keys": ["images_1", "observation.images.left_wrist"]},
    }

    user_content = tokenization._build_user_content(
        prompt="Pick up the mug",
        images=images,
        state_bins=None,
        meta_data=meta,
        speed_text="0.5",
    )

    assert user_content[0]["text"] == (
        "Robot: franka\nControl mode: relative\nOverall speed: 0.5\nTask: Pick up the mug.\nHead image: "
    )
    assert user_content[1]["type"] == "image"
    assert user_content[2]["text"] == "Left wrist image: "
    assert user_content[3]["type"] == "image"
    assert all("State:" not in item.get("text", "") for item in user_content)

    state_tokenization = DM05Tokenization(processor=_FakeProcessor(), add_state=True)
    state_content = state_tokenization._build_user_content(
        prompt="Pick up the mug",
        images=[images[0]],
        state_bins=[0, 255],
        meta_data={"dataset_meta": {"image_keys": ["images_1"]}},
        speed_text=None,
    )

    assert state_content[0]["text"].startswith("Overall speed: 0.5\nTask: Pick up the mug.\n")
    assert state_content[-1]["text"] == "States: 0 255"


def test_dm05_processors_roundtrip(tmp_path):
    processor_path = tmp_path / "source_processor"
    _save_tiny_real_processor(processor_path)
    config = _dm05_config(
        use_relative_actions=False,
        processor_name_or_path=str(processor_path),
    )
    config.action_feature_names = ["joint_0", "joint_1", "gripper"]
    stats = {
        OBS_STATE: {"q01": [-10.0] * 3, "q99": [10.0] * 3},
        ACTION: {"q01": [-10.0] * 3, "q99": [10.0] * 3},
    }
    preprocessor, postprocessor = make_dm05_pre_post_processors(config=config, dataset_stats=stats)

    preprocessor.save_pretrained(tmp_path, config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
    postprocessor.save_pretrained(tmp_path, config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json")

    loaded_preprocessor, loaded_postprocessor = make_pre_post_processors(config, pretrained_path=tmp_path)
    dcp_only_dir = tmp_path / "dcp_only"
    loaded_preprocessor.save_pretrained(dcp_only_dir)
    assert (dcp_only_dir / "dm05_processor" / "processor_config.json").exists()
    assert (dcp_only_dir / "dm05_processor" / "chat_template.jinja").is_file()

    assert {path.name for path in tmp_path.glob("*normalizer_processor.safetensors")} == {
        "policy_preprocessor_step_4_normalizer_processor.safetensors",
        "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
    }
    assert not list(tmp_path.glob("*dm05*normalizer*.safetensors"))
    assert (tmp_path / "dm05_processor" / "processor_config.json").exists()
    assert [type(step).__name__ for step in loaded_preprocessor.steps[4:]] == [
        "NormalizerProcessorStep",
        "DM05ClipNormalizedProcessorStep",
        "DM05StateBinsProcessorStep",
        "DeviceProcessorStep",
        "DM05TokenizerProcessorStep",
    ]

    default_processed = loaded_preprocessor(
        {
            OBS_STATE: torch.tensor([1.0, 2.0, 3.0]),
            ACTION: torch.tensor([[4.0, 5.0, 6.0]]),
            "observation.images.front": torch.zeros(3, 16, 16),
        }
    )

    assert default_processed["task"] == "Execute the robot action."
    assert default_processed["observation.images.front"].device.type == "cpu"
    assert default_processed[STATE_BINS] == [[140, 153, 165]]
    assert any(isinstance(step, DM05StateBinsProcessorStep) for step in loaded_preprocessor.steps)
    assert any(isinstance(step, DM05TokenizerProcessorStep) for step in loaded_preprocessor.steps)
    assert default_processed[f"{MODEL_INPUT_PREFIX}input_ids"].ndim == 2
    assert f"{MODEL_INPUT_PREFIX}pixel_values" in default_processed
    relative_step = next(
        step for step in loaded_preprocessor.steps if isinstance(step, RelativeActionsProcessorStep)
    )
    absolute_step = next(
        step for step in loaded_postprocessor.steps if isinstance(step, AbsoluteActionsProcessorStep)
    )
    assert not relative_step.enabled and not absolute_step.enabled
    torch.testing.assert_close(default_processed[ACTION], torch.tensor([[0.4, 0.5, 0.6]]))
    torch.testing.assert_close(
        loaded_postprocessor(default_processed)[ACTION],
        torch.tensor([[4.0, 5.0, 6.0]]),
        atol=2e-6,
        rtol=0,
    )
    numpy_action = loaded_postprocessor(
        {**default_processed, ACTION: default_processed[ACTION].to(torch.bfloat16)}
    )[ACTION]
    assert numpy_action.dtype == torch.float32

    replacement_stats = {
        OBS_STATE: {"q01": [-2.0] * 3, "q99": [2.0] * 3},
        ACTION: {"q01": [-4.0] * 3, "q99": [4.0] * 3},
    }
    overridden_preprocessor, overridden_postprocessor = make_pre_post_processors(
        config,
        pretrained_path=tmp_path,
        preprocessor_overrides={
            "normalizer_processor": {
                "features": {**config.input_features, **config.output_features},
                "stats": replacement_stats,
            },
            "rename_observations_processor": {
                "rename_map": {"observation.images.camera": "observation.images.front"}
            },
        },
        postprocessor_overrides={"unnormalizer_processor": {"stats": replacement_stats}},
    )
    overridden_normalizer = next(
        step for step in overridden_preprocessor.steps if isinstance(step, NormalizerProcessorStep)
    )
    overridden_unnormalizer = next(
        step for step in overridden_postprocessor.steps if isinstance(step, UnnormalizerProcessorStep)
    )
    assert set(overridden_normalizer.normalize_observation_keys) == {OBS_STATE}
    torch.testing.assert_close(overridden_normalizer._tensor_stats[ACTION]["q99"], torch.full((3,), 4.0))
    torch.testing.assert_close(overridden_unnormalizer._tensor_stats[ACTION]["q99"], torch.full((3,), 4.0))
    renamed = overridden_preprocessor(
        {
            OBS_STATE: torch.zeros(3),
            ACTION: torch.zeros(1, 3),
            "observation.images.camera": torch.zeros(3, 16, 16),
        }
    )
    assert "observation.images.front" in renamed
    assert torch.is_tensor(renamed["observation.images.front"])

    outlier = {
        OBS_STATE: torch.zeros(3),
        ACTION: torch.tensor([[20.0, 0.0, 0.0]]),
        "observation.images.front": torch.zeros(3, 16, 16),
    }
    clipped = loaded_preprocessor(outlier.copy())
    unclipped_config = _dm05_config(
        use_relative_actions=False,
        norm_clip=False,
        processor_name_or_path=str(processor_path),
    )
    unclipped_preprocessor, _ = make_dm05_pre_post_processors(unclipped_config, stats)
    unclipped = unclipped_preprocessor(outlier.copy())
    assert clipped[ACTION][0, 0] == 1
    assert unclipped[ACTION][0, 0] > 1
    assert [step.clip_state for step in unclipped_preprocessor.steps if hasattr(step, "clip_state")] == [
        False
    ]

    # Absolute actions do not require state/action dimensions to match.
    asymmetric_config = _dm05_config()
    asymmetric_config.processor_name_or_path = str(processor_path)
    asymmetric_config.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(2,))
    asymmetric_stats = {
        OBS_STATE: {"q01": [-1.0] * 2, "q99": [1.0] * 2},
        ACTION: {"q01": [-1.0] * 3, "q99": [1.0] * 3},
    }
    asymmetric_preprocessor, _ = make_dm05_pre_post_processors(asymmetric_config, asymmetric_stats)
    asymmetric = asymmetric_preprocessor(
        {
            OBS_STATE: torch.zeros(2),
            ACTION: torch.zeros(3),
            "observation.images.front": torch.zeros(3, 16, 16),
        }
    )
    assert asymmetric[ACTION].shape[-1] == 3
    assert asymmetric["observation.images.front"].shape[-2:] == (16, 16)


def test_dm05_relative_actions_use_generation_state_for_training_and_inference(tmp_path):
    processor_path = tmp_path / "processor"
    _save_tiny_real_processor(processor_path)
    config = _dm05_config(
        use_relative_actions=True,
        processor_name_or_path=str(processor_path),
    )
    config.action_feature_names = ["joint_0", "joint_1", "gripper"]
    stats = {
        OBS_STATE: {"q01": [-100.0] * 3, "q99": [100.0] * 3},
        ACTION: {"q01": [-10.0] * 3, "q99": [10.0] * 3},
    }
    preprocessor, postprocessor = make_dm05_pre_post_processors(config, stats)

    class InferenceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(chunk_size=2, action_dim=32)
            normalized_relative = torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]])
            self.actions = torch.nn.functional.pad(normalized_relative, (0, 29))
            self.calls = 0

        def inference_action(self, **_kwargs):
            self.calls += 1
            return self.actions

    policy = object.__new__(DM05Policy)
    torch.nn.Module.__init__(policy)
    policy.config = config
    policy.model = InferenceModel()
    policy._compile_suffix_active = False
    policy._prepare_model_inputs = lambda _batch, include_actions: {
        "input_ids": torch.ones(1, 1, dtype=torch.long)
    }
    observation = {"observation.images.front": torch.zeros(3, 16, 16)}
    generation_batch = preprocessor({OBS_STATE: torch.tensor([10.0, 20.0, 30.0]), **observation})
    direct_chunk = policy.predict_action_chunk(generation_batch)
    torch.testing.assert_close(
        postprocessor({**generation_batch, ACTION: direct_chunk[ACTION]})[ACTION],
        torch.tensor([[[11.0, 22.0, 3.0], [14.0, 25.0, 6.0]]]),
        atol=2e-5,
        rtol=0,
    )

    # The whole chunk is converted against the state it was generated from: the second action
    # keeps that anchor even though the state has moved on when it executes.
    executor = SyncInferenceEngine(policy, preprocessor, postprocessor)
    image = {"observation.images.front": torch.zeros(1, 3, 16, 16)}
    first = executor.step({OBS_STATE: torch.tensor([[10.0, 20.0, 30.0]]), **image}, 0)
    second = executor.step({OBS_STATE: torch.tensor([[100.0, 200.0, 300.0]]), **image}, 1)

    torch.testing.assert_close(first, torch.tensor([[11.0, 22.0, 3.0]]), atol=2e-5, rtol=0)
    torch.testing.assert_close(second, torch.tensor([[14.0, 25.0, 6.0]]), atol=2e-5, rtol=0)
    assert policy.model.calls == 2

    processed = preprocessor(
        {
            OBS_STATE: torch.tensor([[10.0, 20.0, 30.0]]),
            ACTION: torch.tensor([[[11.0, 22.0, 3.0], [14.0, 25.0, 6.0]]]),
            "observation.images.front": torch.zeros(1, 3, 2, 2),
        }
    )

    # Both timesteps use the same generation-time state; the gripper stays absolute.
    torch.testing.assert_close(
        processed[ACTION],
        torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]]),
        atol=2e-6,
        rtol=0,
    )


def test_dm05_action_dim_mask_and_fixed_noise_cover_training_and_inference():
    model = DM05ForCausalLM(_tiny_core_config()).eval()
    captured = []
    model.model.action_in_proj.register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach().clone())
    )
    common = {
        "input_ids": torch.tensor([[2, 5]]),
        "attention_mask": torch.ones(1, 2, dtype=torch.long),
        "token_type_ids": torch.zeros(1, 2, dtype=torch.long),
        "action_dim_mask": torch.tensor([[True, True, False, False]]),
    }
    model(
        **common,
        actions=torch.full((1, 2, 4), 7.0),
        action_is_pad=torch.zeros(1, 2, dtype=torch.bool),
        has_actions=torch.ones(1, dtype=torch.bool),
    )
    assert torch.count_nonzero(captured[-1][..., 2:]) == 0

    with pytest.raises(ValueError, match="must be provided together"):
        model(**common, prefill_actions=torch.zeros(1, 2, 4))
    with pytest.raises(ValueError, match="must be provided together"):
        model.inference_action(**common, action_prefill_len=torch.tensor([1]))
    with pytest.raises(ValueError, match="only supported with use_compiled_suffix"):
        model.inference_action(**common, action_prefix_mask=torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="must be provided together"):
        prepare_compiled_suffix_inputs(
            SimpleNamespace(compile_suffix_pad_length=None),
            model,
            {"input_ids": common["input_ids"], "prefill_actions": torch.zeros(1, 2, 4)},
            dtype=torch.float32,
        )

    first_actions = torch.tensor([[[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0]]])
    leaked_actions = first_actions.clone()
    leaked_actions[:, 1] = 1_000_000
    padded = torch.tensor([[False, True]])
    torch.manual_seed(123)
    first_loss = model(
        **common,
        actions=first_actions,
        action_is_pad=padded,
        has_actions=torch.ones(1, dtype=torch.bool),
    ).loss
    first_flow_input = captured[-1]
    torch.manual_seed(123)
    leaked_loss = model(
        **common,
        actions=leaked_actions,
        action_is_pad=padded,
        has_actions=torch.ones(1, dtype=torch.bool),
    ).loss
    leaked_flow_input = captured[-1]
    assert torch.count_nonzero(first_flow_input[:, 1]) == 0
    assert torch.count_nonzero(leaked_flow_input[:, 1]) == 0
    torch.testing.assert_close(first_loss, leaked_loss)

    noise = torch.full((1, 2, 4), 7.0)
    first = model.inference_action(**common, diffusion_steps=1, initial_noise=noise)
    second = model.inference_action(**common, diffusion_steps=1, initial_noise=noise)
    assert torch.count_nonzero(captured[-1][..., 2:]) == 0
    assert torch.count_nonzero(first[..., 2:]) == 0
    torch.testing.assert_close(first, second)

    class InferenceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(chunk_size=2, action_dim=32)
            self.kwargs = None

        def inference_action(self, **kwargs):
            self.kwargs = kwargs
            return kwargs["initial_noise"]

    policy = object.__new__(DM05Policy)
    torch.nn.Module.__init__(policy)
    policy.config = _dm05_config()
    policy.model = InferenceModel()
    policy._compile_suffix_active = False
    policy._prepare_model_inputs = lambda _batch, include_actions: {
        "input_ids": torch.ones(1, 1, dtype=torch.long),
        "action_dim_mask": torch.cat(
            [torch.ones(1, 3, dtype=torch.bool), torch.zeros(1, 29, dtype=torch.bool)], dim=1
        ),
    }
    policy.config.device = "cuda:7"
    policy.to("cpu")
    assert policy.config.device == "cpu"

    policy_noise = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    actions = policy.predict_action_chunk({NOISE: policy_noise})[ACTION]

    assert policy.model.kwargs["initial_noise"].shape == (1, 2, 32)
    torch.testing.assert_close(actions, policy_noise)
    assert torch.count_nonzero(policy.model.kwargs["initial_noise"][..., 3:]) == 0
    with pytest.raises(ValueError, match="noise action dimension"):
        policy.predict_action_chunk({NOISE: torch.zeros(1, 2, 1)})
    with pytest.raises(ValueError, match="diffusion_steps must be positive"):
        model.inference_action(**common, diffusion_steps=0, initial_noise=noise)


def test_dm05_gradient_checkpointing_includes_vision_tower():
    model = DM05ForCausalLM(_tiny_core_config())
    model.enable_gradient_checkpointing(
        vlm_gradient_checkpointing=True,
        ae_gradient_checkpointing=True,
        ae_layers=2,
    )
    assert model.model.vlm.model.language_model.gradient_checkpointing
    assert model.model.vlm.model.vision_tower.encoder.gradient_checkpointing
    assert model.model.action_expert.gradient_checkpointing
    assert model.model.action_expert.gradient_checkpointing_layers == 2


def test_dm05_tiny_real_processor_core_save_and_offline_hub_reload(monkeypatch, tmp_path, caplog):
    processor_path = tmp_path / "processor"
    original_processor = _save_tiny_real_processor(processor_path)
    core_config = _tiny_core_config()
    config = _dm05_config(
        core_config=core_config.to_dict(),
        pretrained_name_or_path=".",
        processor_name_or_path=str(processor_path),
        dtype=torch.float32,
        use_relative_actions=True,
        vlm_gradient_checkpointing=False,
        ae_gradient_checkpointing=False,
        freeze_vlm_embedding=False,
    )
    config.action_feature_names = ["joint_0", "joint_1", "joint_2", "gripper"]
    config.max_state_dim = 4
    config.max_action_dim = 4
    config.input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 16)),
    }
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,))}
    config.pretrained_revision = "runtime-revision"
    policy = DM05Policy(config)
    checkpoint = tmp_path / "checkpoint" / "pretrained_model"
    (checkpoint.parent / "training_state").mkdir(parents=True)

    # The gathered weights deliberately differ from the live model so this cannot pass by accident.
    gathered_state_dict = {key: value.detach().clone() for key, value in policy.state_dict().items()}
    sentinel_key = next(
        key
        for key, value in gathered_state_dict.items()
        if value.is_floating_point() and "embed_tokens.weight" not in key and "lm_head.weight" not in key
    )
    gathered_state_dict[sentinel_key] = gathered_state_dict[sentinel_key] + 1

    def gather_with_sentinel(model):
        state_dict = dict(model.state_dict())
        state_dict[sentinel_key] = gathered_state_dict[sentinel_key]
        return state_dict

    with monkeypatch.context() as save_monkeypatch:
        save_monkeypatch.setattr("lerobot.distributed.full_model_state_dict", gather_with_sentinel)

        non_main_checkpoint = tmp_path / "non_main"
        save_monkeypatch.setattr("lerobot.distributed.is_main_process", lambda: False)
        policy.save_pretrained(non_main_checkpoint)
        assert not any(non_main_checkpoint.iterdir())

        save_monkeypatch.setattr("lerobot.distributed.is_main_process", lambda: True)
        policy.save_pretrained(checkpoint)

    stats = {
        OBS_STATE: {"q01": [-1.0] * 4, "q99": [1.0] * 4},
        ACTION: {"q01": [-1.0] * 4, "q99": [1.0] * 4},
    }
    preprocessor, postprocessor = make_dm05_pre_post_processors(policy.config, stats)
    preprocessor.save_pretrained(
        checkpoint,
        config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
    )
    postprocessor.save_pretrained(
        checkpoint,
        config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
    )

    saved_state_dict = load_file(checkpoint / "model.safetensors")
    expected_state_dict = {
        key: value
        for key, value in gathered_state_dict.items()
        if key != "model.model.vlm.model.language_model.embed_tokens.weight"
    }
    saved_config = json.loads((checkpoint / "config.json").read_text())
    torch.testing.assert_close(saved_state_dict, expected_state_dict)
    assert saved_config["pretrained_name_or_path"] == "."
    assert saved_config["processor_name_or_path"] is None
    assert saved_config["pretrained_revision"] is None
    assert policy.config.processor_name_or_path == str(processor_path)
    assert policy.config.pretrained_revision == "runtime-revision"
    assert saved_config["core_config"]["model_type"] == "dexbotic_dm05"
    assert saved_config["core_config"]["_name_or_path"] == "."
    assert PreTrainedConfig.from_pretrained(checkpoint).type == "dm05"

    sample = {
        "prompt": "pick",
        "images": [torch.ones(3, 16, 16)],
        "state_bins": None,
        "meta_data": {},
    }
    before = DM05Tokenization(original_processor, add_state=False).tokenize_robot_batch([sample])
    after = DM05Tokenization(
        _tokenizer_step(preprocessor)._load_processor(), add_state=False
    ).tokenize_robot_batch([sample])
    torch.testing.assert_close(after, before)
    assert "labels" not in before

    cache_dir = tmp_path / "hub_cache"
    snapshot = cache_dir / "models--org--tiny-dm05" / "snapshots" / ("a" * 40)

    class FakeHubApi:
        def __init__(self, **_kwargs):
            pass

        def create_repo(self, repo_id, **kwargs):
            assert repo_id == "org/tiny-dm05"
            return SimpleNamespace(repo_id=repo_id)

        def upload_folder(self, *, folder_path, allow_patterns, **kwargs):
            snapshot.mkdir(parents=True, exist_ok=True)
            patterns = allow_patterns or ["**"]
            for source_file in Path(folder_path).rglob("*"):
                if not source_file.is_file():
                    continue
                relative_path = source_file.relative_to(folder_path)
                if any(
                    fnmatch.fnmatch(relative_path.as_posix(), pattern)
                    or fnmatch.fnmatch(source_file.name, pattern)
                    for pattern in patterns
                ):
                    destination = snapshot / relative_path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_file, destination)
            refs = snapshot.parents[1] / "refs"
            refs.mkdir(exist_ok=True)
            (refs / "main").write_text("a" * 40)
            return SimpleNamespace(repo_url=SimpleNamespace(url="https://huggingface.co/org/tiny-dm05"))

    class FakeCard:
        def save(self, path):
            Path(path).write_text("# Tiny DM05\n")

    class FakeTrainConfig:
        dataset = SimpleNamespace(repo_id="org/tiny-dataset")

        def save_pretrained(self, path):
            Path(path, "train_config.json").write_text("{}\n")

    def fake_model_push_to_hub(repo_id, **_kwargs):
        assert repo_id == "org/tiny-dm05"
        snapshot.mkdir(parents=True)
        policy.save_pretrained(snapshot)
        refs = snapshot.parents[1] / "refs"
        refs.mkdir()
        (refs / "main").write_text("a" * 40)

    policy.config.repo_id = "org/tiny-dm05"
    monkeypatch.setattr("lerobot.common.train_utils.HfApi", FakeHubApi)
    monkeypatch.setattr("lerobot.utils.hub.HfApi", FakeHubApi)
    monkeypatch.setattr("lerobot.common.train_utils.generate_model_card", lambda *args, **kwargs: FakeCard())
    monkeypatch.setattr(policy, "push_to_hub", fake_model_push_to_hub)
    publish_trained_model(FakeTrainConfig(), policy, preprocessor, postprocessor, None)
    assert (snapshot / "dm05_processor" / "chat_template.jinja").exists()
    hub_reloaded = DM05Policy.from_pretrained(
        "org/tiny-dm05",
        cache_dir=cache_dir,
        local_files_only=True,
        strict=True,
    )
    torch.testing.assert_close(hub_reloaded.state_dict(), policy.state_dict())
    hub_preprocessor, _ = make_pre_post_processors(hub_reloaded.config, pretrained_path=snapshot)
    hub_step = _tokenizer_step(hub_preprocessor)
    # The reloaded step points at the assets bundled in the snapshot, not at the original source.
    assert Path(hub_step.processor_name_or_path).name == "dm05_processor"
    hub_tokens = DM05Tokenization(hub_step._load_processor(), add_state=False).tokenize_robot_batch([sample])
    torch.testing.assert_close(hub_tokens, before)

    monkeypatch.chdir(checkpoint.parent)
    reloaded = DM05Policy.from_pretrained(checkpoint.name, strict=True)
    torch.testing.assert_close(reloaded.state_dict(), gathered_state_dict)

    no_state_config = PreTrainedConfig.from_pretrained(checkpoint.name)
    no_state_config.add_state = False
    no_state_config.image_keys = ["observation.images.front"]
    no_state_config.tokenizer_max_length = 64
    no_state_config.processor_name_or_path = str(processor_path)
    no_state_step = _tokenizer_step(make_dm05_pre_post_processors(no_state_config, stats)[0])
    assert no_state_step.add_state is False
    assert no_state_step.tokenizer_max_length == 64
    assert no_state_step.image_keys == ["observation.images.front"]

    resumed_preprocessor, _ = make_pre_post_processors(reloaded.config, pretrained_path=checkpoint.name)
    resumed_normalizer = next(
        step for step in resumed_preprocessor.steps if isinstance(step, NormalizerProcessorStep)
    )
    torch.testing.assert_close(resumed_normalizer._tensor_stats[ACTION]["q99"], torch.ones(4))
    relative_step = next(
        step for step in resumed_preprocessor.steps if isinstance(step, RelativeActionsProcessorStep)
    )
    assert relative_step.enabled

    absolute_config = PreTrainedConfig.from_pretrained(checkpoint.name)
    absolute_config.use_relative_actions = False
    with pytest.raises(ValueError, match="cannot be loaded"):
        DM05Policy.from_pretrained(checkpoint.name, config=absolute_config)

    config_path = checkpoint / "config.json"
    relative_payload = json.loads(config_path.read_text())
    relative_payload["use_relative_actions"] = False
    config_path.write_text(json.dumps(relative_payload))
    relative_config = PreTrainedConfig.from_pretrained(checkpoint.name)
    relative_config.use_relative_actions = True
    # Enabling relative actions on an absolute-action checkpoint warns rather than raising: the
    # dataset's own statistics are fitted to absolute actions, which costs signal but still trains.
    with caplog.at_level(logging.WARNING, logger="lerobot.policies.dm05.modeling_dm05"):
        DM05Policy.from_pretrained(
            checkpoint.name,
            config=relative_config,
            dataset_meta=SimpleNamespace(repo_id="org/dataset", root=tmp_path, stats=None),
            dataset_stats=None,
        )
    assert "absolute-action checkpoint" in caplog.text
    relative_payload["use_relative_actions"] = True
    config_path.write_text(json.dumps(relative_payload))

    inference_batch = preprocessor(
        {
            OBS_STATE: torch.zeros(4),
            "observation.images.front": torch.ones(3, 16, 16),
            "task": "pick",
        }
    )
    reloaded.config.diffusion_steps = 1
    predicted_actions = reloaded.predict_action_chunk({**inference_batch, NOISE: torch.zeros(1, 2, 4)})
    actions = postprocessor({**inference_batch, **predicted_actions})[ACTION]
    assert actions.shape == (1, 2, 4)
    assert actions.dtype == torch.float32
    assert torch.isfinite(actions).all()

    # The remote runner uses the same saved policy/processors without legacy RPC dependencies.
    serving_pre, serving_post = make_pre_post_processors(reloaded.config, pretrained_path=checkpoint)
    joint_names = tuple(reloaded.config.action_feature_names)
    runner = PolicyRunner(
        reloaded,
        serving_pre,
        serving_post,
        action_interval=1 / 30,
        features=(
            FeatureSpec(OBS_STATE, (4,), "float32", names=joint_names, semantics="joint positions"),
            FeatureSpec(
                "observation.images.front", (16, 16, 3), "uint8", kind="rgb", semantics="front camera"
            ),
        ),
        action_feature=FeatureSpec(ACTION, (4,), "float32", names=joint_names, semantics="joint positions"),
    )
    torch.manual_seed(42)
    expected_actions = postprocessor({**inference_batch, **reloaded.predict_action_chunk(inference_batch)})[
        ACTION
    ][0]
    torch.manual_seed(42)
    chunk = runner.predict(
        ObservationSnapshot(
            features={
                OBS_STATE: np.zeros(4, dtype=np.float32),
                "observation.images.front": np.full((16, 16, 3), 255, dtype=np.uint8),
            },
            capture_time=3.0,
            task="pick",
        )
    )
    torch.testing.assert_close(chunk.canonical_actions, expected_actions)
    assert chunk.execution_steps == 2
    assert chunk.canonical_actions.shape == (2, 4)
    assert torch.isfinite(chunk.canonical_actions).all()
    runner.reset(full=True)

    policy_batch = preprocessor(
        {
            OBS_STATE: torch.zeros(1, 4),
            ACTION: torch.zeros(1, 2, 4),
            "pad.time.action": torch.tensor([[False, True]]),
            "observation.images.front": torch.ones(1, 3, 16, 16),
            "task": ["pick"],
        }
    )
    loss, metrics = reloaded(policy_batch)
    assert loss.isfinite()
    assert metrics == {}
    loss.backward()
    assert reloaded.model.model.action_out_proj.weight.grad is not None
    assert reloaded.model.model.vlm.model.language_model.layers[-1].self_attn.k_proj.weight.grad is not None


def test_dm05_padding_mask_excludes_fabricated_targets_and_preserves_sample_weighting():
    batch = {
        f"{MODEL_INPUT_PREFIX}input_ids": torch.ones(1, 1, dtype=torch.long),
        f"{MODEL_INPUT_PREFIX}attention_mask": torch.ones(1, 1, dtype=torch.long),
        f"{MODEL_INPUT_PREFIX}token_type_ids": torch.zeros(1, 1, dtype=torch.long),
        f"{MODEL_INPUT_PREFIX}pixel_values": torch.zeros(1, 3, 2, 2),
        ACTION: torch.tensor([[[4.0, 5.0, 6.0], [40.0, 50.0, 60.0]]]),
        "pad.time.action": torch.tensor([[False, True]]),
    }

    class _ShapeOnlyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(action_dim=32)

    policy = object.__new__(DM05Policy)
    torch.nn.Module.__init__(policy)
    policy.config = _dm05_config()
    policy.model = _ShapeOnlyModel()
    converted = policy._prepare_model_inputs(batch, include_actions=True)

    assert torch.equal(converted["action_is_pad"], torch.tensor([[False, True]]))
    assert converted["actions"].shape == (1, 2, 32)
    assert torch.equal(converted["action_dim_mask"][0, :3], torch.ones(3, dtype=torch.bool))
    assert not converted["action_dim_mask"][0, 3:].any()

    prediction = torch.zeros(1, 2, 3)
    target = torch.tensor([[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]])
    loss = masked_flow_matching_loss(
        prediction,
        target,
        action_dim_mask=torch.tensor([[True, True, False]]),
        action_is_pad=converted["action_is_pad"],
        has_actions=torch.tensor([True]),
    )
    torch.testing.assert_close(loss, torch.tensor(2.5))
    all_pad_prediction = prediction.clone().requires_grad_()
    all_pad_loss = masked_flow_matching_loss(
        all_pad_prediction,
        target,
        action_is_pad=torch.ones(1, 2, dtype=torch.bool),
        has_actions=torch.tensor([True]),
    )
    assert all_pad_loss.isfinite()
    all_pad_loss.backward()
    assert torch.count_nonzero(all_pad_prediction.grad) == 0

    sample_balanced_loss = masked_flow_matching_loss(
        torch.zeros(2, 2, 1),
        torch.tensor([[[1.0], [1.0]], [[3.0], [100.0]]]),
        action_is_pad=torch.tensor([[False, False], [False, True]]),
        has_actions=torch.tensor([True, True]),
    )
    # Preserve DM05's original sample-balanced reduction: (1^2 + 3^2) / 2.
    torch.testing.assert_close(sample_balanced_loss, torch.tensor(5.0))


def test_dm05_pretrained_processors_follow_the_active_config(tmp_path):
    processor_path = tmp_path / "processor"
    _save_tiny_real_processor(processor_path)
    stats = {
        OBS_STATE: {"q01": [-1.0] * 3, "q99": [1.0] * 3},
        ACTION: {"q01": [-1.0] * 3, "q99": [1.0] * 3},
    }
    checkpoint = tmp_path / "checkpoint"
    for pipeline in make_dm05_pre_post_processors(
        _dm05_config(processor_name_or_path=str(processor_path)), stats
    ):
        pipeline.save_pretrained(checkpoint)

    # A fine-tuning run's config owns the camera set, state prompting and clipping.
    active = _dm05_config(processor_name_or_path=str(processor_path), add_state=False, norm_clip=False)
    active.input_features["observation.images.wrist"] = PolicyFeature(
        type=FeatureType.VISUAL, shape=(3, 2, 2)
    )
    preprocessor, _ = make_pre_post_processors(active, pretrained_path=checkpoint)
    tokenizer = _tokenizer_step(preprocessor)
    clip = next(step for step in preprocessor.steps if isinstance(step, DM05ClipNormalizedProcessorStep))
    assert tokenizer.image_keys == ["observation.images.front", "observation.images.wrist"]
    assert tokenizer.add_state is False
    assert (clip.clip_state, clip.clip_action) == (False, False)

    # Explicit overrides still win over the config.
    preprocessor, _ = make_pre_post_processors(
        active,
        pretrained_path=checkpoint,
        preprocessor_overrides={"dm05_tokenizer_processor": {"add_state": True}},
    )
    assert _tokenizer_step(preprocessor).add_state is True
    assert _tokenizer_step(preprocessor).image_keys == [
        "observation.images.front",
        "observation.images.wrist",
    ]

    # A base checkpoint saves no cameras: loaded on its own it refuses to guess them from the
    # batch, and loaded for fine-tuning it takes the dataset's.
    config_path = checkpoint / f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json"
    saved = json.loads(config_path.read_text())
    tokenizer_entry = next(s for s in saved["steps"] if s["registry_name"] == "dm05_tokenizer_processor")
    tokenizer_entry["config"]["image_keys"] = None
    config_path.write_text(json.dumps(saved))
    observation = {
        OBS_STATE: torch.zeros(3),
        "observation.images.front": torch.zeros(3, 16, 16),
        "observation.images.wrist": torch.zeros(3, 16, 16),
    }
    unpinned, _ = load_pretrained_policy_processors(checkpoint)
    with pytest.raises(ValueError, match="no cameras configured"):
        unpinned(dict(observation))
    pinned, _ = make_pre_post_processors(active, pretrained_path=checkpoint)
    assert _tokenizer_step(pinned).image_keys == ["observation.images.front", "observation.images.wrist"]
    assert f"{MODEL_INPUT_PREFIX}input_ids" in pinned(dict(observation))


def test_dm05_tokenizer_letterboxes_non_square_cameras():
    class _RecordingTokenization:
        def tokenize_robot_batch(self, samples):
            self.images = samples[0]["images"]
            return {"input_ids": torch.ones(1, 1, dtype=torch.long)}

    step = DM05TokenizerProcessorStep(
        processor_name_or_path="unused", add_state=False, image_keys=["observation.images.front"]
    )
    step._tokenization = recorder = _RecordingTokenization()
    # A 2x4 white frame, as OpenDM sees it: centred on a black 4x4 square before the resize.
    observation = {OBS_STATE: torch.zeros(1, 3), "observation.images.front": torch.ones(1, 3, 2, 4)}
    step(create_transition(observation=observation, complementary_data={"task": ["pick"]}))

    (image,) = recorder.images
    assert image.shape == (3, 4, 4)
    assert torch.equal(image[:, 1:3], torch.ones(3, 2, 4))
    assert not image[:, 0].any() and not image[:, 3].any()


def test_dm05_dataset_features_keep_pretrained_camera_keys():
    dataset_features = {
        OBS_STATE: {"dtype": "float32", "shape": (6,), "names": None},
        "observation.images.top": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
        ACTION: {"dtype": "float32", "shape": (6,), "names": [f"joint_{i}" for i in range(6)]},
    }

    # A checkpoint with cameras keeps its keys, so --rename_map maps the dataset onto them.
    pretrained = _dm05_config()
    pretrained.set_dataset_feature_metadata(dataset_features)
    assert set(pretrained.input_features) == {OBS_STATE, "observation.images.front"}
    assert pretrained.input_features[OBS_STATE].shape == (6,)
    assert pretrained.action_feature_names == [f"joint_{i}" for i in range(6)]

    # A base checkpoint declares no cameras, so it takes the dataset's.
    base = _dm05_config()
    base.input_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(14,))}
    base.set_dataset_feature_metadata(dataset_features)
    assert set(base.input_features) == {OBS_STATE, "observation.images.top", "observation.images.wrist"}
    assert base.input_features[OBS_STATE].shape == (6,)
