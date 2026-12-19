#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""Test script to verify Wall-X policy integration with LeRobot"""

from types import SimpleNamespace

import pytest
import torch

# Skip if required dependencies are not available
pytest.importorskip("peft")
pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.factory import make_policy_config, make_pre_post_processors  # noqa: E402
from lerobot.policies.pretrained import PreTrainedPolicy  # noqa: E402
from lerobot.policies.wall_x import (
    WallXConfig,  # noqa: E402
    modeling_wall_x,  # noqa: E402
)
from lerobot.policies.wall_x.constant import WALL_X_PROMPT_SEGMENTS  # noqa: E402
from lerobot.policies.wall_x.modeling_wall_x import Qwen2_5_VLMoEForAction, WallXPolicy  # noqa: E402
from lerobot.policies.wall_x.processor_wall_x import (  # noqa: E402
    WallXPromptProcessorStep,
    make_wall_x_pre_post_processors,
)
from lerobot.policies.wall_x.qwen_model import Qwen2_5_VLMoEModel, Qwen2_5_VLTextConfig  # noqa: E402
from lerobot.policies.wall_x.utils import get_wallx_normal_text, preprocesser_call  # noqa: E402
from lerobot.processor import (  # noqa: E402
    RenderRuntimeMessagesStep,
    RenderTrainingMessagesStep,
    batch_to_transition,
    transition_to_batch,
)
from lerobot.utils.constants import MESSAGES_RENDERED, QUERY_KIND, QUERY_TEXT  # noqa: E402
from lerobot.utils.random_utils import set_seed  # noqa: E402
from tests.utils import require_cuda, require_hf_token  # noqa: E402


def test_from_pretrained_logs_non_strict_state_dict_keys(monkeypatch):
    class FakeConfig:
        text_config = SimpleNamespace(pad_token_id=None)
        pad_token_id = None

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class FakeTokenizer:
        pad_token_id = 0

        def __len__(self):
            return 1

    class FakeProcessor:
        tokenizer = FakeTokenizer()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeProcessor()

    class FakeModel(Qwen2_5_VLMoEForAction):
        config_class = FakeConfig

        def __init__(self, *args, **kwargs):
            pass

        def resize_token_embeddings(self, *args, **kwargs):
            pass

        def load_state_dict(self, *args, **kwargs):
            assert kwargs["strict"] is False
            return ["missing.weight"], ["unexpected.weight"]

    logged = []
    monkeypatch.setattr(
        modeling_wall_x.Qwen2_5_VLMoEModel,
        "_require_eager_attention",
        staticmethod(lambda *args: None),
    )
    monkeypatch.setattr(modeling_wall_x, "AutoProcessor", FakeAutoProcessor)
    monkeypatch.setattr(modeling_wall_x, "cached_file", lambda *args, **kwargs: "weights.safetensors")
    monkeypatch.setattr(modeling_wall_x, "load_file", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        modeling_wall_x,
        "log_model_loading_keys",
        lambda missing, unexpected: logged.append((missing, unexpected)),
    )

    FakeModel.from_pretrained("example/wall-x")

    assert logged == [(["missing.weight"], ["unexpected.weight"])]


def test_moe_model_captures_requested_hidden_states_and_attentions():
    hidden_size = 16
    expert_config = {
        "hidden_size": hidden_size,
        "intermediate_size": 32,
        "hidden_act": "silu",
    }
    config = Qwen2_5_VLTextConfig(
        vocab_size=32,
        hidden_size=hidden_size,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        layer_types=["full_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1_000_000.0,
            "mrope_section": [1, 1, 0],
        },
        num_experts=2,
        experts=[expert_config, expert_config],
        dim_inputs=(hidden_size, hidden_size),
        mlp_moe=True,
    )
    config._attn_implementation = "eager"
    model = Qwen2_5_VLMoEModel(config)
    input_ids = torch.tensor([[1, 2, 3]])

    output = model(
        input_ids=input_ids,
        moe_token_types=torch.zeros_like(input_ids),
        output_hidden_states=True,
        output_attentions=True,
    )

    assert len(output.hidden_states) == config.num_hidden_layers + 1
    assert len(output.attentions) == config.num_hidden_layers


def _make_unloaded_policy(**config_values):
    policy = WallXPolicy.__new__(WallXPolicy)
    torch.nn.Module.__init__(policy)
    config_values.setdefault("text_temperature", 0.0)
    config_values.setdefault("text_top_p", 1.0)
    policy.config = SimpleNamespace(chunk_size=3, **config_values)
    return policy


def _model_inputs() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "pixel_values": torch.zeros(1, 3, 2, 2),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "moe_token_types": torch.zeros(1, 3, dtype=torch.bool),
    }


def test_recipe_prompt_targets_only_selected_assistant_and_keeps_action_supervision():
    step = WallXPromptProcessorStep(image_keys=["observation.images.face_view"], chunk_size=3)
    segments, predicts_action = step._recipe_segments(
        [
            {"role": "user", "content": "What should the robot do?"},
            {"role": "assistant", "content": "Reach for the cup."},
        ],
        ["high_level", "low_level"],
        [1],
        "pick up the cup",
        ["front view"],
    )

    prompt = "".join(segment["text"] for segment in segments)
    spans = []
    offset = 0
    for segment in segments:
        if segment["target"]:
            spans.append((offset, offset + len(segment["text"])))
        offset += len(segment["text"])
    assert predicts_action
    assert len(spans) == 1
    assert prompt[slice(*spans[0])] == "Reach for the cup.<|im_end|>"
    assert prompt.count("<|action|>") == 3
    assert "Proprioception: <|propri|>" in prompt


def test_recipe_and_generation_use_the_same_subtask_user_turn():
    step = WallXPromptProcessorStep(image_keys=["observation.images.face_view"], chunk_size=3)
    messages = [{"role": "user", "content": "clear the table\nPredict the next action in language.\n"}]

    training, _ = step._recipe_segments(messages, ["high_level"], [], "", ["front view"])
    generation = step._generation_segments(messages, ["front view"])

    assert "".join(segment["text"] for segment in generation) == (
        "".join(segment["text"] for segment in training) + "<|im_start|>assistant\n"
    )


def test_low_level_recipe_fallback_uses_the_native_action_prompt():
    step = WallXPromptProcessorStep(image_keys=["observation.images.face_view"], chunk_size=3)
    rendered = step.complementary_data(
        {
            "task": ["clear the table"],
            MESSAGES_RENDERED: [[{"role": "user", "content": "clear the table"}]],
            "message_streams": [["low_level"]],
            "target_message_indices": [[]],
        }
    )

    expected, generated_subtask = get_wallx_normal_text(
        {"instruction": "clear the table"},
        action_chunk_size=3,
        frame_idx=0,
        priority_order=None,
        img_keys=["observation.images.face_view"],
        generate_subtask_ratio=0.0,
    )

    assert not generated_subtask
    assert "".join(segment["text"] for segment in rendered[WALL_X_PROMPT_SEGMENTS][0]) == expected


def test_text_targets_follow_expanded_image_placeholders():
    class Tokenized(dict):
        __getattr__ = dict.__getitem__

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 0

        @staticmethod
        def encode(value):
            return [10_000 if value == "<|action|>" else 10_001]

        @staticmethod
        def __call__(texts, *, return_offsets_mapping, **kwargs):
            del kwargs
            length = len(texts[0])
            tokenized = Tokenized(
                input_ids=torch.arange(1, length + 1).unsqueeze(0),
                attention_mask=torch.ones(1, length, dtype=torch.long),
            )
            if return_offsets_mapping:
                tokenized["offset_mapping"] = torch.tensor([[[index, index + 1] for index in range(length)]])
            return tokenized

    class ImageProcessor:
        merge_size = 1

        @staticmethod
        def __call__(**kwargs):
            del kwargs
            return {"image_grid_thw": torch.tensor([[1, 2, 2]])}

    processor = SimpleNamespace(tokenizer=Tokenizer(), image_processor=ImageProcessor())
    text = "prefix <|image_pad|> target"
    target_start = text.index("target")
    inputs = preprocesser_call(
        processor,
        text=text,
        images=[[torch.zeros(3, 2, 2)]],
        target_spans=[[(target_start, target_start + len("target"))]],
    )

    final_target_start = target_start + len("<|image_pad|>") * 3
    assert torch.all(inputs.labels[0, :final_target_start] == -100)
    assert torch.equal(
        inputs.labels[0, final_target_start : final_target_start + len("target")],
        inputs.input_ids[0, final_target_start : final_target_start + len("target")],
    )


def test_policy_combines_text_and_flow_losses_with_configured_weights(monkeypatch):
    policy = _make_unloaded_policy(flow_loss_weight=2.0, text_loss_weight=0.25)
    policy.model = SimpleNamespace(
        __call__=None,
    )
    outputs = SimpleNamespace(
        loss=torch.tensor(99.0),
        flow_loss=torch.tensor(3.0),
        cross_entropy_loss=torch.tensor(4.0),
        channel_loss_dict=None,
    )
    policy.model = lambda **kwargs: outputs
    monkeypatch.setattr(policy, "_pretokenized_inputs", lambda batch, **kwargs: batch)

    loss, metrics = policy.forward({**_model_inputs(), "messages_rendered": [[{"role": "user"}]]})

    assert loss.item() == 7.0
    assert metrics["flow_loss"].item() == 3.0
    assert metrics["cross_entropy_loss"].item() == 4.0


def test_policy_preserves_original_action_only_loss(monkeypatch):
    policy = _make_unloaded_policy(flow_loss_weight=2.0, text_loss_weight=0.25)
    outputs = SimpleNamespace(
        loss=torch.tensor(9.0),
        flow_loss=torch.tensor(3.0),
        cross_entropy_loss=torch.tensor(4.0),
        channel_loss_dict=None,
    )
    policy.model = lambda **kwargs: outputs
    monkeypatch.setattr(policy, "_pretokenized_inputs", lambda batch, **kwargs: batch)

    loss, _ = policy.forward(_model_inputs())

    assert loss.item() == 9.0


def test_generation_preparation_synthesizes_cache_positions():
    input_ids = torch.tensor([[1, 2, 3]])

    prepared = Qwen2_5_VLMoEForAction.prepare_inputs_for_generation(
        SimpleNamespace(),
        input_ids,
        attention_mask=torch.ones_like(input_ids),
    )

    assert torch.equal(prepared["cache_position"], torch.arange(3))


def test_policy_answers_a_rendered_vqa_question():
    assert WallXPolicy.generate_text is not PreTrainedPolicy.generate_text
    assert WallXPolicy.supports_text_generation is not PreTrainedPolicy.supports_text_generation
    assert not hasattr(WallXPolicy, "generate_texts")

    question = "What is the capital of France?"
    rendered = RenderRuntimeMessagesStep()(batch_to_transition({QUERY_KIND: "vqa", QUERY_TEXT: question}))
    messages = transition_to_batch(rendered)["messages_rendered"]
    assert messages == [{"role": "user", "content": question}]
    assert (
        "".join(
            segment["text"]
            for segment in WallXPromptProcessorStep(
                image_keys=["observation.images.face_view"], chunk_size=3
            )._generation_segments(messages, ["front view"])
        )
        == "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nObservation: front view: "
        "<|vision_start|><|image_pad|><|vision_end|>\n"
        "Instruction: What is the capital of France?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    class Tokenizer:
        eos_token_id = 2
        pad_token_id = 0

        @staticmethod
        def batch_decode(token_ids, **kwargs):
            del kwargs
            assert torch.equal(token_ids, torch.tensor([[7, 8]]))
            return ["Paris"]

    class Model:
        processor = SimpleNamespace(tokenizer=Tokenizer())

        @staticmethod
        def generate(input_ids, **kwargs):
            del kwargs
            return torch.cat([input_ids, torch.tensor([[7, 8]])], dim=1)

    policy = _make_unloaded_policy()
    policy.model = Model()
    batch = _model_inputs()

    assert policy.generate_text(batch) == "Paris"
    assert policy.supports_text_generation()


def test_wall_x_runtime_query_is_rendered_by_the_default_input_pipeline():
    config = WallXConfig(device="cpu")
    config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.face_view": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)),
    }
    config.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    }
    stats = {
        "observation.state": {"mean": torch.zeros(7), "std": torch.ones(7)},
        "action": {"mean": torch.zeros(7), "std": torch.ones(7)},
    }

    preprocessor, _ = make_pre_post_processors(config, dataset_stats=stats)
    batch = transition_to_batch(
        preprocessor.steps[0](
            batch_to_transition(
                {
                    "observation.state": torch.zeros(7),
                    "observation.images.face_view": torch.zeros(3, 8, 8),
                    "task": "current subtask",
                    QUERY_KIND: "next_subtask",
                    QUERY_TEXT: "clear the table",
                }
            )
        )
    )

    assert isinstance(preprocessor.steps[0], RenderRuntimeMessagesStep)
    assert isinstance(preprocessor.steps[1], RenderTrainingMessagesStep)
    assert any(isinstance(step, WallXPromptProcessorStep) for step in preprocessor.steps)
    assert batch["messages_rendered"] == [
        {"role": "user", "content": "clear the table\nPredict the next action in language.\n"}
    ]
    assert QUERY_KIND not in batch
    assert QUERY_TEXT not in batch


def test_wall_x_loads_an_explicit_external_recipe(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text("messages:\n  - {role: user, content: '${task}', stream: low_level}\n")
    config = WallXConfig(device="cpu", recipe_path=str(path))

    assert config.recipe is not None
    assert config.recipe["messages"] is not None


@require_cuda
@require_hf_token
def test_policy_instantiation():
    # Create config
    set_seed(42)
    config = WallXConfig(device="cuda")

    # Set up input_features and output_features in the config
    config.input_features = {
        "observation.state": PolicyFeature(
            type=FeatureType.STATE,
            shape=(7,),
        ),
        "observation.images.face_view": PolicyFeature(
            type=FeatureType.VISUAL,
            shape=(3, 224, 224),
        ),
    }

    config.output_features = {
        "action": PolicyFeature(
            type=FeatureType.ACTION,
            shape=(7,),
        ),
    }

    # Create dummy dataset stats
    dataset_stats = {
        "observation.state": {
            "mean": torch.zeros(7),
            "std": torch.ones(7),
        },
        "action": {
            "mean": torch.zeros(7),
            "std": torch.ones(7),
        },
        "observation.images.face_view": {
            "mean": torch.zeros(3, 224, 224),
            "std": torch.ones(3, 224, 224),
        },
    }

    # Instantiate policy
    policy = WallXPolicy(config)
    preprocessor, postprocessor = make_wall_x_pre_post_processors(config=config, dataset_stats=dataset_stats)
    # Test forward pass with dummy data
    batch_size = 1
    device = config.device
    batch = {
        "observation.state": torch.randn(batch_size, 7, dtype=torch.float32, device=device),
        "action": torch.randn(batch_size, config.chunk_size, 7, dtype=torch.float32, device=device),
        "observation.images.face_view": torch.rand(
            batch_size, 3, 224, 224, dtype=torch.float32, device=device
        ),  # Use rand for [0,1] range
        "task": ["Pick up the object"] * batch_size,
    }
    batch = preprocessor(batch)
    try:
        loss, loss_dict = policy.forward(batch)
        print(f"Forward pass successful. Loss: {loss_dict['loss']:.4f}")
    except Exception as e:
        print(f"Forward pass failed: {e}")
        raise

    # Test inference
    batch = {
        "observation.state": torch.randn(batch_size, 7, dtype=torch.float32, device=device),
        "observation.images.face_view": torch.rand(
            batch_size, 3, 224, 224, dtype=torch.float32, device=device
        ),  # Use rand for [0,1] range
        "task": ["Pick up the object"] * batch_size,
    }
    batch = preprocessor(batch)
    try:
        with torch.no_grad():
            action = policy.select_action(batch)
            action = postprocessor(action)
            print(f"Action: {action}")
        print(f"Action prediction successful. Action shape: {action.shape}")
    except Exception as e:
        print(f"Action prediction failed: {e}")
        raise


@require_cuda
@require_hf_token
def test_config_creation():
    """Test policy config creation through factory."""
    try:
        config = make_policy_config(
            policy_type="wall_x",
        )
        print("Config created successfully through factory")
        print(f"  Config type: {type(config).__name__}")
    except Exception as e:
        print(f"Config creation failed: {e}")
        raise


def test_subtask_prompt_is_token_exact_with_the_trained_template():
    """WALL-OSS declares its mode in the user turn, so the template must match upstream."""
    img_keys = ["observation.images.face_view"]
    upstream, generated_subtask = get_wallx_normal_text(
        {"instruction": "clear the table", "subtask_generation": "pick the cup"},
        action_chunk_size=1,
        frame_idx=0,
        priority_order=None,
        img_keys=list(img_keys),
        generate_subtask_ratio=1.0,
    )
    assert generated_subtask

    ours = "".join(
        segment["text"]
        for segment in WallXPromptProcessorStep(
            image_keys=["observation.images.face_view"], chunk_size=1
        )._generation_segments(
            [{"role": "user", "content": "clear the table\nPredict the next action in language.\n"}],
            ["front view"],
        )
    )

    # Compare the user turn only: upstream appends its own assistant target, ours ends
    # at the generation prompt.
    assert ours.split("<|im_start|>assistant")[0] == upstream.split("<|im_start|>assistant")[0]


@pytest.mark.parametrize("recipe_enabled", [False, True])
def test_recipe_config_round_trip_and_optional_rendering(recipe_enabled):
    import draccus

    config = WallXConfig(device="cpu")
    if not recipe_enabled:
        config.recipe = None
    restored = draccus.decode(WallXConfig, draccus.encode(config))
    assert restored.recipe == config.recipe
    runtime = RenderRuntimeMessagesStep(restored.recipe)
    training = RenderTrainingMessagesStep(restored.recipe)
    if recipe_enabled:
        assert runtime.recipe is not None
        assert training.recipe == runtime.recipe
    else:
        from lerobot.processor.converters import create_transition

        transition = create_transition(action=torch.ones(1), complementary_data={"task": "tidy"})
        assert training(transition) is transition


def test_padded_actions_are_kept_out_of_the_flow_loss() -> None:
    """Steps past the episode end (`pad.time.action`) carry no weight in the flow loss."""
    from lerobot.policies.wall_x.modeling_wall_x import Qwen2_5_VLMoEForAction
    from lerobot.policies.wall_x.qwen_model.configuration_qwen2_5_vl import Qwen2_5_VLConfig

    hidden, action_id, propri_id = 16, 30, 31
    expert = {"hidden_size": hidden, "intermediate_size": 32, "hidden_act": "silu"}
    config = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": hidden,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 64,
            "layer_types": ["full_attention", "full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e6, "mrope_section": [1, 1, 0]},
            "num_experts": 2,
            "experts": [expert, expert],
            "dim_inputs": (hidden, hidden),
            "mlp_moe": True,
            "dof_config": {"arm": 4},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "out_hidden_size": hidden,
            "num_heads": 2,
            "intermediate_size": 32,
            "fullatt_block_indexes": [0],
        },
    )
    config._attn_implementation = "eager"
    config.agent_pos_config = {"arm": 4}
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda token: {"<|action|>": action_id, "<|propri|>": propri_id}[token]
    )
    torch.manual_seed(0)
    model = Qwen2_5_VLMoEForAction(config, processor=SimpleNamespace(tokenizer=tokenizer)).train()

    batch_size, steps = 2, 4
    input_ids = torch.cat(
        [torch.tensor([[1, 2, 3, 4]] * batch_size), torch.full((batch_size, steps), action_id)], dim=1
    )
    action = torch.nn.functional.pad(torch.randn(batch_size, steps, 3), (0, 1))
    dof_mask = torch.nn.functional.pad(torch.ones(batch_size, steps, 3), (0, 1))
    action_is_pad = torch.tensor([[False, False, True, True], [False, False, False, False]])

    captured = {}
    flow_loss_fn = model.action_preprocessor.flow_loss

    def capture(*args, **kwargs):
        captured["elementwise"] = flow_loss_fn(*args, **kwargs)
        return captured["elementwise"]

    model.action_preprocessor.flow_loss = capture
    out = model(
        mode="train",
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        moe_token_types=input_ids == action_id,
        action_chunk=action,
        dof_mask=dof_mask,
        action_is_pad=action_is_pad,
    )

    elementwise = captured["elementwise"].detach()  # [B * T, D], rows in (sample, step) order
    valid = (~action_is_pad).reshape(-1, 1).float()
    expected = (elementwise * valid).sum() / (valid.sum() * elementwise.shape[-1])
    torch.testing.assert_close(out.flow_loss.detach(), expected)
    assert not torch.allclose(out.flow_loss.detach(), elementwise.mean())


def test_policy_forward_passes_action_is_pad_to_the_model() -> None:
    """`WallXPolicy.forward` hands the batch's `pad.time.action` to the training forward."""
    received = {}

    class RecordingModel(torch.nn.Module):
        def get_rope_index(self, *args, **kwargs):
            return torch.zeros(3, 1, 2, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long)

        def forward(self, **kwargs):
            received.update(kwargs)
            loss = torch.tensor(1.0)
            return SimpleNamespace(loss=loss, flow_loss=loss, cross_entropy_loss=None, channel_loss_dict=None)

    policy = WallXPolicy.__new__(WallXPolicy)
    torch.nn.Module.__init__(policy)
    policy.model = RecordingModel()
    action_is_pad = torch.tensor([[False, True]])
    policy.forward(
        {
            "input_ids": torch.ones(1, 2, dtype=torch.long),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "pixel_values": torch.zeros(1),
            "image_grid_thw": torch.ones(1, 3, dtype=torch.long),
            "moe_token_types": torch.zeros(1, 2, dtype=torch.bool),
            "pad.time.action": action_is_pad,
        }
    )
    assert received["mode"] == "train"
    assert received["action_is_pad"] is action_is_pad
