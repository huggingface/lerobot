#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""FineART-VLA: registration, config/processor round-trips, and forward parity with PI0.5."""

import json
import shutil
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import draccus
import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from huggingface_hub import save_torch_state_dict

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig  # noqa: E402
from lerobot.policies import (  # noqa: E402
    FineARTVLAConfig,
    get_policy_class,
    make_policy_config,
    make_pre_post_processors,
)
from lerobot.policies.common.flow_matching import (  # noqa: E402
    FlowConvention,
    make_flow_matching_inputs,
)
from lerobot.policies.fineart_vla.modeling_fineart_vla import (  # noqa: E402
    FineARTVLAPolicy,
    FineARTVLAPytorch,
    _get_loc_tokenizer,
)
from lerobot.policies.fineart_vla.processor_fineart_vla import (  # noqa: E402
    _loc_token,
    _messages_vqa_to_loc,
    _vqa_answer_to_loc,
)
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
)
from tests.utils import require_cuda  # noqa: E402


@dataclass
class _CLIConfig:
    policy: PreTrainedConfig


@pytest.mark.parametrize("reference", ["hub", "pinned", "local"])
def test_generation_tokenizer_resolves_reference(monkeypatch, tmp_path, reference):
    monkeypatch.setattr("lerobot.policies.fineart_vla.modeling_fineart_vla._LOC_TOKENIZER_CACHE", {})
    repo_id = "google/paligemma-3b-pt-224"
    revision = "0123456789abcdef" if reference == "pinned" else None
    name = f"{repo_id}@{revision}" if revision else repo_id
    if reference == "local":
        local_path = tmp_path / "tokenizer@local"
        local_path.mkdir()
        name = repo_id = str(local_path)
    loader = MagicMock()
    register = MagicMock()

    tokenizer = _get_loc_tokenizer(name, loader, register)

    loader.from_pretrained.assert_called_once_with(repo_id, revision=revision, code_revision=revision)
    register.assert_called_once_with(loader.from_pretrained.return_value)
    assert tokenizer is register.return_value
    assert _get_loc_tokenizer(name, loader, register) is tokenizer
    assert loader.from_pretrained.call_count == register.call_count == 1


def test_generation_tokenizer_cache_keeps_revisions_separate(monkeypatch):
    monkeypatch.setattr("lerobot.policies.fineart_vla.modeling_fineart_vla._LOC_TOKENIZER_CACHE", {})
    loader = MagicMock()
    loader.from_pretrained.side_effect = [object(), object()]
    register = MagicMock(side_effect=lambda tokenizer: tokenizer)
    names = [f"google/paligemma-3b-pt-224@{revision}" for revision in ("first-sha", "second-sha")]

    first, second = (_get_loc_tokenizer(name, loader, register) for name in names)

    assert first is not second
    assert _get_loc_tokenizer(names[0], loader, register) is first
    assert _get_loc_tokenizer(names[1], loader, register) is second
    assert loader.from_pretrained.call_count == register.call_count == 2


def test_policy_is_registered_under_its_canonical_name():
    config = make_policy_config("fineart_vla", device="cpu", enable_fast_action_loss=False)
    parsed = draccus.parse(_CLIConfig, args=["--policy.type=fineart_vla", "--policy.device=cpu"]).policy
    assert type(config) is type(parsed) is FineARTVLAConfig
    assert config.type == parsed.type == "fineart_vla"

    policy_class = get_policy_class("fineart_vla")
    assert policy_class.__name__ == "FineARTVLAPolicy"
    assert policy_class.config_class is FineARTVLAConfig
    assert "fineart_vla" in PreTrainedConfig.get_known_choices()


def test_config_save_load_roundtrip(tmp_path):
    config = FineARTVLAConfig(device="cpu", flow_num_repeats=3, text_loss_weight=0.5)
    config.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["type"] == "fineart_vla"

    restored = PreTrainedConfig.from_pretrained(tmp_path)
    assert type(restored) is FineARTVLAConfig
    assert restored.recipe == config.recipe
    assert restored.flow_num_repeats == 3
    assert restored.text_loss_weight == 0.5


@pytest.mark.dataset
def test_recipe_path_is_resolved_once_into_the_config(tmp_path):
    pytest.importorskip("datasets", reason="recipes require lerobot[dataset]")
    config = FineARTVLAConfig(device="cpu", recipe_path="recipes/subtask.yaml")
    assert config.recipe_path is None
    assert config.recipe is not None

    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    # The checkpoint keeps the recipe it trained with instead of re-reading the file on load.
    assert saved["recipe_path"] is None
    assert PreTrainedConfig.from_pretrained(tmp_path).recipe == config.recipe


@pytest.mark.parametrize(("text_loss_weight", "enable_fast_action_loss"), [(1.0, False), (0.0, True)])
def test_train_expert_only_rejects_vlm_supervision(text_loss_weight, enable_fast_action_loss):
    with pytest.raises(ValueError, match="train_expert_only"):
        FineARTVLAConfig(
            device="cpu",
            train_expert_only=True,
            text_loss_weight=text_loss_weight,
            enable_fast_action_loss=enable_fast_action_loss,
        )


def test_train_expert_only_without_vlm_supervision():
    config = FineARTVLAConfig(
        device="cpu", train_expert_only=True, text_loss_weight=0.0, enable_fast_action_loss=False
    )
    assert config.train_expert_only


class _ActionTokenizer:
    def __call__(self, actions):
        return np.asarray(actions).round().astype(np.int64)

    def save_pretrained(self, path):
        path.mkdir(parents=True)
        (path / "processor_config.json").write_text('{"processor_class": "_ActionTokenizer"}\n')


class _PaligemmaTokenizer:
    vocab_size = 4096
    bos_token_id = 2

    def encode(self, text, **kwargs):
        return [10, 11] if text == "Action: " else [12]


@pytest.mark.dataset
@pytest.mark.parametrize(
    "coord,expected", [(0, "<loc0000>"), (0.25, "<loc0256>"), (0.5, "<loc0512>"), (1, "<loc1023>")]
)
def test_location_tokens_read_unit_coordinates(coord, expected):
    assert _loc_token(coord) == expected


@pytest.mark.dataset
def test_point_target_reads_unit_coordinates_in_yx_order():
    answer = {"label": "cup", "point_format": "xy", "point": [0.5, 0.25]}
    assert _vqa_answer_to_loc(answer) == "cup <loc0256><loc0512>"


@pytest.mark.dataset
def test_box_target_reads_unit_coordinates_in_yxyx_order():
    answer = {"detections": [{"label": "cup", "bbox_format": "xyxy", "bbox": [0, 0.25, 0.5, 1]}]}
    assert _vqa_answer_to_loc(answer) == "cup <loc0256><loc0000><loc1023><loc0512>"


@pytest.mark.dataset
def test_message_conversion_only_changes_supervised_target():
    content = json.dumps({"label": "cup", "point_format": "xy", "point": [0.5, 0.5]})
    messages = [{"role": "user", "content": content}, {"role": "assistant", "content": content}]
    result = _messages_vqa_to_loc(messages, [1])
    assert result[0] == messages[0]
    assert result[1]["content"] == "cup <loc0512><loc0512>"
    assert messages[1]["content"] == content


@pytest.mark.dataset
def test_processor_save_load_roundtrip_embeds_action_tokenizer(tmp_path, monkeypatch):
    pytest.importorskip("datasets", reason="recipes require lerobot[dataset]")
    pytest.importorskip("av", reason="recipes require lerobot[dataset]")
    from lerobot.datasets.recipe import MessageTurn, TrainingRecipe
    from lerobot.processor import ActionTokenizerProcessorStep, DataProcessorPipeline, NormalizerProcessorStep
    from lerobot.processor.converters import identity_transition
    from lerobot.processor.render_messages_processor import RenderTrainingMessagesStep

    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoProcessor.from_pretrained",
        lambda path, **kwargs: _ActionTokenizer(),
    )
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _PaligemmaTokenizer(),
    )

    recipe = TrainingRecipe(
        messages=[
            MessageTurn(role="user", content="${task}", stream="high_level"),
            MessageTurn(role="assistant", content="${subtask}", stream="high_level", target=True),
        ]
    )
    normalizer = NormalizerProcessorStep(
        features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        norm_map={FeatureType.ACTION: NormalizationMode.MIN_MAX},
        stats={ACTION: {"min": torch.tensor([-1.0, -2.0]), "max": torch.tensor([1.0, 2.0])}},
    )
    source_tokenizer = tmp_path / "fast_tokenizer"
    source_tokenizer.mkdir()
    action_tokenizer = ActionTokenizerProcessorStep(
        action_tokenizer_name=str(source_tokenizer), max_action_tokens=16, fast_skip_tokens=128
    )
    pipeline = DataProcessorPipeline(
        [normalizer, RenderTrainingMessagesStep(recipe), action_tokenizer],
        name="policy_preprocessor",
        to_transition=identity_transition,
        to_output=identity_transition,
    )
    action = torch.tensor([[[0.2, 0.8]]])
    expected_tokens = pipeline.steps[-1]._tokenize_action(action)[0]

    checkpoint = tmp_path / "checkpoint"
    pipeline.save_pretrained(checkpoint)
    DataProcessorPipeline(
        [], name="policy_postprocessor", to_transition=identity_transition, to_output=identity_transition
    ).save_pretrained(checkpoint)
    assert (checkpoint / "action_tokenizer" / "processor_config.json").is_file()

    # The checkpoint must be self-contained: the original tokenizer directory is gone.
    shutil.rmtree(source_tokenizer)
    loaded, _ = make_pre_post_processors(
        FineARTVLAConfig(device="cpu", auto_fit_fast_tokenizer=False), pretrained_path=str(checkpoint)
    )
    assert asdict(loaded.steps[1].recipe) == asdict(recipe)
    torch.testing.assert_close(loaded.steps[0].state_dict()["action.min"], torch.tensor([-1.0, -2.0]))
    torch.testing.assert_close(loaded.steps[-1]._tokenize_action(action)[0], expected_tokens)


def _parity_features():
    return {
        "input_features": {
            "observation.images.base": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(8,))},
    }


@require_cuda
def test_forward_matches_pi05_when_language_losses_are_off():
    """With text CE, FAST and knowledge insulation off, FineART-VLA must reduce to PI0.5."""
    common = {"device": "cuda", "dtype": torch.float32, "chunk_size": 10, "n_action_steps": 10}
    generator = torch.Generator().manual_seed(0)
    batch_size, seq_len = 2, 16
    batch = {
        "observation.images.base": torch.rand(batch_size, 3, 224, 224, generator=generator),
        "observation.state": torch.randn(batch_size, 8, generator=generator),
        ACTION: torch.randn(batch_size, 10, 8, generator=generator),
        OBS_LANGUAGE_TOKENS: torch.randint(0, 1000, (batch_size, seq_len), generator=generator),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(batch_size, seq_len, dtype=torch.bool),
    }
    batch = {key: value.cuda() for key, value in batch.items()}

    # Two fp32 3B policies do not fit a 24 GB GPU together: run PI0.5 first, keep its weights
    # on the CPU, and free the GPU before building FineART-VLA from the same weights.
    # Both are built on the GPU: initializing 3B weights on the CPU takes over a minute each.
    pi05 = fineart = None
    try:
        with torch.device("cuda"):
            pi05 = PI05Policy(PI05Config(**common, **_parity_features())).eval()
        with torch.no_grad():
            torch.manual_seed(1)
            pi05_loss, _ = pi05.forward(batch)
            torch.manual_seed(2)
            pi05_actions = pi05.predict_action_chunk(batch)
        weights = {key: value.cpu() for key, value in pi05.state_dict().items()}
        del pi05
        pi05 = None
        torch.cuda.empty_cache()

        with torch.device("cuda"):
            fineart = FineARTVLAPolicy(
                FineARTVLAConfig(
                    **common,
                    **_parity_features(),
                    text_loss_weight=0.0,
                    enable_fast_action_loss=False,
                    knowledge_insulation=False,
                    use_liger_kernels=False,
                )
            )
        fineart.load_state_dict(weights, strict=True)
        del weights
        fineart = fineart.eval()
        with torch.no_grad():
            torch.manual_seed(1)
            fineart_loss, _ = fineart.forward(batch)
            torch.manual_seed(2)
            fineart_actions = fineart.predict_action_chunk(batch)

        torch.testing.assert_close(fineart_loss, pi05_loss, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(fineart_actions, pi05_actions, rtol=1e-4, atol=1e-4)
    finally:
        # A failure must not leave 13 GB of weights on the GPU for the tests that run after it.
        del pi05, fineart
        torch.cuda.empty_cache()


@pytest.fixture
def flow_model():
    """Exercise the training paths with a trainable projection and no pretrained backbone."""
    model = FineARTVLAPytorch.__new__(FineARTVLAPytorch)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(chunk_size=2, knowledge_insulation=False)
    model.gradient_checkpointing_enabled = False
    model.action_out_proj = torch.nn.Linear(3, 3)
    with torch.no_grad():
        model.action_out_proj.weight.copy_(torch.eye(3) * 0.25)
        model.action_out_proj.bias.fill_(0.1)
    backbone = MagicMock()
    backbone.paligemma.model.language_model.layers[0].self_attn.q_proj.weight = torch.empty(())
    backbone.forward.side_effect = lambda **kwargs: (kwargs["inputs_embeds"], None)
    model.paligemma_with_expert = backbone
    prefix = torch.zeros(2, 1, 3)
    prefix_pad = torch.ones(2, 1, dtype=torch.bool)
    model.embed_prefix = MagicMock(return_value=(prefix, prefix_pad, torch.zeros_like(prefix_pad)))

    def embed_suffix(x_t, time):
        pad = torch.ones(x_t.shape[:2], dtype=torch.bool)
        att = torch.zeros_like(pad)
        att[:, 0] = True
        return x_t, pad, att, time[:, None]

    model.embed_suffix = MagicMock(side_effect=embed_suffix)
    model._prepare_attention_masks_4d = MagicMock(side_effect=lambda mask, **kwargs: mask[:, None])
    return model


def test_flow_forward_loss_and_gradients(flow_model):
    actions = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3).requires_grad_()
    noise = torch.ones_like(actions)
    time = torch.tensor([0.25, 0.75])
    x_t, target, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)

    loss = flow_model([], [], None, None, actions, noise, time)

    embedded_x, embedded_time = flow_model.embed_suffix.call_args.args
    torch.testing.assert_close(embedded_x, x_t)
    assert embedded_time is time
    expected = torch.nn.functional.mse_loss(target, flow_model.action_out_proj(x_t), reduction="none")
    torch.testing.assert_close(loss, expected)
    loss.mean().backward()
    assert actions.grad is not None and actions.grad.isfinite().all() and actions.grad.abs().sum() > 0
    grad = flow_model.action_out_proj.weight.grad
    assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0


@pytest.mark.parametrize("num_repeats", [1, 3])
def test_fused_flow_loss_preserves_draw_order_and_gradients(flow_model, num_repeats):
    actions = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3).requires_grad_()
    noise = torch.arange(num_repeats * 12, dtype=torch.float32).reshape(-1, 2, 3) / 7
    time = torch.linspace(0.1, 0.9, num_repeats * 2)
    flow_model.sample_noise = MagicMock(return_value=noise)
    flow_model.sample_time = MagicMock(return_value=time)
    policy = FineARTVLAPolicy.__new__(FineARTVLAPolicy)
    torch.nn.Module.__init__(policy)
    policy.model = flow_model
    policy.config = SimpleNamespace(
        chunk_size=2,
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        use_manual_attention=False,
        use_flex_attention=False,
    )
    policy._flow_block_diag = torch.block_diag(*[torch.ones(2, 2, dtype=torch.bool)] * num_repeats)
    prefix, pad, att = flow_model.embed_prefix()
    path = policy._combined_prefix_and_flow if num_repeats == 1 else policy._amortized_prefix_and_flow
    kwargs = {} if num_repeats == 1 else {"num_repeats": num_repeats}

    prefix_out, loss = path(actions, prefix, pad, att, 1, 0, None, reduction="none", **kwargs)

    assert prefix_out is prefix
    flow_model.sample_noise.assert_called_once_with((num_repeats * 2, 2, 3), actions.device)
    flow_model.sample_time.assert_called_once_with(num_repeats * 2, actions.device)
    x_t, target, _ = make_flow_matching_inputs(
        actions.repeat(num_repeats, 1, 1), noise, time, convention=FlowConvention.NOISE_AT_ONE
    )
    embedded_x, embedded_time = flow_model.embed_suffix.call_args.args
    torch.testing.assert_close(embedded_x, x_t)
    assert embedded_time is time
    # Select each sample's draws explicitly, independently of the production view/transpose.
    expected_suffix = torch.stack([torch.cat(list(x_t[i::2]), dim=0) for i in range(2)])
    actual_suffix = flow_model.paligemma_with_expert.forward.call_args.kwargs["inputs_embeds"][1]
    torch.testing.assert_close(actual_suffix, expected_suffix)
    per_draw = torch.nn.functional.mse_loss(target, flow_model.action_out_proj(x_t), reduction="none")
    expected = torch.stack([per_draw[i::2, :, :2].mean() for i in range(2)])
    torch.testing.assert_close(loss, expected)
    _, masked_loss = path(
        actions, prefix, pad, att, 1, 0, torch.tensor([True, False]), reduction="mean", **kwargs
    )
    torch.testing.assert_close(masked_loss, expected[0])
    loss.mean().backward()
    assert actions.grad is not None and actions.grad.isfinite().all() and actions.grad.abs().sum() > 0
    grad = flow_model.action_out_proj.weight.grad
    assert grad is not None and grad.isfinite().all() and grad[:2].abs().sum() > 0
    assert torch.count_nonzero(grad[2]) == 0  # Padded action dimensions do not contribute to the loss.


@pytest.mark.parametrize("input_name", ["prefix_mask", "states", "state_masks"])
def test_flow_forward_routes_optional_inputs_to_pi05(flow_model, monkeypatch, input_name):
    parent_forward = MagicMock(return_value=torch.tensor(0.5))
    monkeypatch.setattr("lerobot.policies.pi05.modeling_pi05.PI05Pytorch.forward", parent_forward)
    args = ([], [], None, None, torch.zeros(2, 2, 3), torch.ones(2, 2, 3), torch.ones(2))
    optional = dict.fromkeys(("prefix_mask", "states", "state_masks"))
    optional[input_name] = torch.ones(2, 2, dtype=torch.bool)

    assert flow_model(*args, **optional) is parent_forward.return_value

    parent_forward.assert_called_once_with(*args, **optional)
    flow_model.embed_prefix.assert_not_called()
    flow_model.embed_suffix.assert_not_called()


class _TinyPolicy(torch.nn.Module):
    """Stand-in exposing the hooks FineART-VLA's loader calls, without the 3B backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Linear(2, 2)
        self.converted = False

    def _convert_openpi_state_dict(self, state_dict):
        self.converted = True
        return {f"model.{key}": value for key, value in state_dict.items()}


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("sharded", [False, True])
def test_loader_converts_only_pi05_format_checkpoints(tmp_path, native, sharded):
    source = torch.nn.Linear(2, 2)
    prefix = "model." if native else ""
    save_torch_state_dict(
        {f"{prefix}{key}": value for key, value in source.state_dict().items()},
        tmp_path,
        max_shard_size=1 if sharded else "1TB",
    )
    files = FineARTVLAPolicy._resolve_weight_files(str(tmp_path))
    policy = FineARTVLAPolicy._load_weight_files(_TinyPolicy(), files, "cpu", strict=True)

    assert policy.converted is not native
    torch.testing.assert_close(policy.model.weight, source.weight)
    torch.testing.assert_close(policy.model.bias, source.bias)
