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

import os

import pytest
import torch

pytest.importorskip("transformers")

from safetensors.torch import load_file  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration  # noqa: E402

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig  # noqa: E402
from lerobot.policies.ora import (  # noqa: E402
    OraConfig,
    OraPolicy,
    make_ora_pre_post_processors,
    modeling_ora,  # noqa: E402
)
from lerobot.policies.ora.action_codec_ora import OraActionCodec, save_ora_codec  # noqa: E402
from lerobot.policies.ora.processor_ora import (  # noqa: E402
    ORA_ACTION_SLOTS,
    ORA_LOSS_MASK,
    ORA_STEP_TOKENS,
    OraRelativeActionsProcessorStep,
    make_ora_pre_post_processors_from_pretrained,
    matrix_to_rot6d,
    rot6d_to_matrix,
)
from lerobot.processor import PolicyProcessorPipeline, bind_relative_anchor  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    QUERY_KIND,
    QUERY_TEXT,
)

pytestmark = pytest.mark.dataset

CAMERAS = {"observation.images.base_0_rgb": (3, 48, 80), "observation.images.wrist_0_rgb": (3, 32, 32)}
STATE_DIM = ACTION_DIM = 3
SPECIAL = [
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
]


def tiny_vlm(folder):
    """A byte-level tokenizer with Qwen's control tokens and a 2+2-layer Qwen3.5, saved like a Hub repository."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<|endoftext|>", pad_token="<|endoftext|>"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL})
    tokenizer.add_tokens(["<think>", "</think>"])
    tokenizer.save_pretrained(folder)
    ids = dict(zip(SPECIAL, tokenizer.convert_tokens_to_ids(SPECIAL), strict=True))
    config = Qwen3_5Config(
        text_config={
            "vocab_size": len(tokenizer),
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 2,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
        },
        image_token_id=ids["<|image_pad|>"],
        video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"],
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(config).save_pretrained(folder)


def tiny_codec(folder, seed=0, **recorded):
    torch.manual_seed(seed)
    codec = OraActionCodec(
        {
            "action_dim": ACTION_DIM,
            "chunk_length": 5,
            "width": 16,
            "depth": 1,
            "decoder_depth": 1,
            "heads": 2,
            "latent_positions": 5,
            "fsq_groups": 1,
            "fsq_levels": [4, 4],
            "clip_value": 4.0,
            "mu_law": 30.0,
            "action_names": ["joint_0", "joint_1", "gripper"],
            **recorded,
        }
    )
    codec.set_statistics(torch.zeros(3), torch.ones(3), torch.tensor([False, False, True]))
    save_ora_codec(codec, folder)


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    root = tmp_path_factory.mktemp("ora")
    tiny_vlm(root / "vlm")
    tiny_codec(root / "codec", seed=0)
    tiny_codec(root / "other_codec", seed=1)
    return root


def make_config(assets, **overrides) -> OraConfig:
    kwargs = {
        "vlm": str(assets / "vlm"),
        "action_codec": str(assets / "codec"),
        "device": "cpu",
        "n_history_steps": 3,
        "image_min_pixels": 1024,
        "image_max_pixels": 4096,
        "opening_reasoning": False,
        "action_temperature": 0.0,
        "adaptive_action_temperature": False,
        "action_history_mask_prob": 0.0,
        "input_features": {
            **{key: PolicyFeature(type=FeatureType.VISUAL, shape=shape) for key, shape in CAMERAS.items()},
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    }
    kwargs.update(overrides)
    return OraConfig(**kwargs)


STATS = {OBS_STATE: {"q01": torch.full((STATE_DIM,), -1.0), "q99": torch.full((STATE_DIM,), 1.0)}}


def window_batch(config: OraConfig, batch_size: int = 2, seed: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    window = config.n_history_steps
    batch = {
        key: torch.rand(batch_size, window, *shape, generator=generator) for key, shape in CAMERAS.items()
    }
    batch[OBS_STATE] = torch.rand(batch_size, window, STATE_DIM, generator=generator) * 2 - 1
    batch[ACTION] = torch.rand(batch_size, window * config.chunk_size, ACTION_DIM, generator=generator) - 0.5
    batch[f"{OBS_STATE}_is_pad"] = torch.zeros(batch_size, window, dtype=torch.bool)
    batch["task"] = ["stack the cubes"] * batch_size
    return batch


def step_observation(window: dict, step: int) -> dict:
    observation = {key: window[key][:1, step] for key in [*CAMERAS, OBS_STATE]}
    observation["task"] = window["task"][:1]
    return observation


def test_training_reduces_the_loss(assets):
    config = make_config(assets)
    # Built before the policy, the processors complete the config: the policy still starts from the weights.
    preprocessor, _ = make_ora_pre_post_processors(config, dataset_stats=STATS)
    policy = OraPolicy(config)
    vlm = load_file(assets / "vlm" / "model.safetensors")
    layer = "model.language_model.layers.0.mlp.gate_proj.weight"
    torch.testing.assert_close(policy.vlm.state_dict()[layer], vlm[layer])
    codec = load_file(assets / "codec" / "model.safetensors")
    for name, value in policy.action_codec.state_dict().items():
        torch.testing.assert_close(value, codec[name])
    batch = preprocessor(window_batch(config))
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=3e-3)
    losses = []
    for _ in range(15):
        loss, metrics = policy.forward(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        assert all(isinstance(value, float) for value in metrics.values())
    assert losses[-1] < losses[0] * 0.5
    assert {"loss", "action_loss", "action_accuracy", "text_loss"} <= metrics.keys()


def test_episode_session_matches_the_training_window(assets, monkeypatch):
    """Step-by-step inference with the full-attention cache cropped after each action gives the logits of one
    pass over the window under the eviction mask (opening kept, step 1 evicted before step 2)."""
    config = make_config(assets)
    policy = OraPolicy(config).eval()
    preprocessor, _ = make_ora_pre_post_processors(config, dataset_stats=STATS)
    window = window_batch(config, batch_size=1)

    recorded, codes = [], []
    sample = modeling_ora.sample_token

    def record(logits, *args):
        recorded.append(logits)
        codes.append(sample(logits, *args))
        return codes[-1]

    monkeypatch.setattr(modeling_ora, "sample_token", record)
    for step in range(config.n_history_steps):
        policy.predict_action_chunk(preprocessor(step_observation(window, step)))

    batch = preprocessor(window)
    slots = batch[ORA_ACTION_SLOTS][0]
    token_ids = batch[OBS_LANGUAGE_TOKENS].clone()
    token_ids[0, slots >= 0] = torch.tensor(codes)[slots[slots >= 0]]
    with torch.no_grad():
        hidden = policy.window_hidden_states(batch, token_ids)[0]
        expected = policy.vlm.lm_head(hidden[torch.nonzero(slots >= 0)[:, 0] - 1]).float()
    torch.testing.assert_close(torch.stack(recorded), expected, atol=2e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("compile_mode", ["reduce-overhead", "default"])
def test_compiled_actions_match_eager_ones(assets, monkeypatch, compile_mode):
    """`compile_model` replays recorded action turns (and compiles the decoder) without changing the logits."""
    config = make_config(assets, device="cuda", n_history_steps=6)
    eager = OraPolicy(config).to("cuda").eval()
    compiled = OraPolicy(make_config(assets, device="cuda", compile_model=True, compile_mode=compile_mode))
    compiled.load_state_dict(eager.state_dict())
    compiled.to("cuda").eval()
    preprocessor, _ = make_ora_pre_post_processors(config, dataset_stats=STATS)
    window = window_batch(config, batch_size=1)

    recorded = []
    sample = modeling_ora.sample_token

    def record(logits, *args):
        recorded[-1].append(logits)
        return sample(logits, *args)

    monkeypatch.setattr(modeling_ora, "sample_token", record)
    for policy in (eager, compiled):
        recorded.append([])
        for step in range(config.n_history_steps):
            policy.predict_action_chunk(preprocessor(step_observation(window, step)))
    torch.testing.assert_close(torch.stack(recorded[1]), torch.stack(recorded[0]), atol=1e-4, rtol=1e-4)
    stats = compiled._action_runtime.stats
    assert stats["replays"] > 0
    assert (stats["compiled_step_requests"] > 0) == (compile_mode != "reduce-overhead")


def test_reasoning_targets_are_supervised_and_masked_history_is_not(assets):
    """The default recipe reasons with a chain of thought written at the frame, or else with the subtask on the frame
    where it starts, as Ora reasons when its plan moves on, and acts on the task alone later in the subtask."""
    config = make_config(assets, action_history_mask_prob=0.999)
    policy = OraPolicy(config)
    preprocessor, _ = make_ora_pre_post_processors(config, dataset_stats=STATS)
    subtask = {
        "role": "assistant",
        "content": "red on blue",
        "style": "subtask",
        "timestamp": 1.0,
        "camera": None,
        "tool_calls": None,
    }
    sample = window_batch(config, batch_size=1)
    sample.update({"index": torch.tensor([7]), "language_persistent": [[subtask]], "language_events": [[]]})
    later = preprocessor({**sample, "timestamp": torch.tensor([1.5])})
    assert config.token_ids["think"] not in later[OBS_LANGUAGE_TOKENS][0]
    batch = preprocessor({**sample, "timestamp": torch.tensor([1.0])})
    token_ids, supervised = batch[OBS_LANGUAGE_TOKENS][0], batch[ORA_LOSS_MASK][0]
    text = preprocessor.steps[-2].tokenizer.decode(token_ids[supervised & (batch[ORA_ACTION_SLOTS][0] < 0)])
    assert text == "<think>\nred on blue\n</think>\n\n<|im_end|><|im_end|>"
    # The two past steps are masked, the last one acts after its reasoning turn: 5 supervised action tokens.
    assert int((batch[ORA_ACTION_SLOTS][0] >= 0).sum()) == policy.action_codec.tokens_per_chunk
    assert (
        int((token_ids == config.token_ids["action_mask"]).sum()) == 2 * policy.action_codec.tokens_per_chunk
    )
    cot = {
        "role": "assistant",
        "content": "the red cube is left",
        "style": "cot",
        "camera": None,
        "tool_calls": None,
    }
    # A chain of thought on the frame replaces the subtask starting there.
    batch = preprocessor({**sample, "language_events": [[cot]], "timestamp": torch.tensor([1.0])})
    token_ids, supervised = batch[OBS_LANGUAGE_TOKENS][0], batch[ORA_LOSS_MASK][0]
    text = preprocessor.steps[-2].tokenizer.decode(token_ids[supervised & (batch[ORA_ACTION_SLOTS][0] < 0)])
    assert text == "<think>\nthe red cube is left\n</think>\n\n<|im_end|><|im_end|>"


def test_a_new_instruction_opens_a_kept_reasoning_turn(assets, monkeypatch):
    """A task change mid-episode (`/subtask`) is fed as upstream's operator chat: the observation with the new
    instruction, a forced reasoning reply kept in context, then the action. It also reopens an ended task."""
    config = make_config(assets, max_text_tokens=4)
    # The greedy route after the re-sent observation depends on the new token rows' random initialization.
    torch.manual_seed(0)
    policy = OraPolicy(config).eval()
    preprocessor, _ = make_ora_pre_post_processors(config, dataset_stats=STATS)
    window = window_batch(config, batch_size=1)
    fed = []
    feed = policy._feed

    def record(session, tokens, *args):
        fed.append(list(tokens))
        return feed(session, tokens, *args)

    monkeypatch.setattr(policy, "_feed", record)

    def step(index: int, task: str) -> dict:
        fed.clear()
        observation = step_observation(window, index)
        observation["task"] = [task]
        batch = preprocessor(observation)
        policy.predict_action_chunk(batch)
        return batch

    step(0, "stack the cubes")
    batch = step(1, "stack the cubes")
    assert fed[0] == batch[ORA_STEP_TOKENS][0].tolist()

    session = policy._sessions[0]
    session.done, kept = True, session.kept_length
    batch = step(2, "put the red cube away")
    assert fed[0] == batch[OBS_LANGUAGE_TOKENS][0].tolist()
    assert fed[1][0] == config.token_ids["think"]
    # Everything before the observation is sent again (the instruction turn and its reply) stays in context.
    resent = fed.index(batch[ORA_STEP_TOKENS][0].tolist())
    assert session.kept_length == kept + sum(len(tokens) for tokens in fed[:resent])
    assert not session.done


def end_effector_poses(*shape: int, generator: torch.Generator) -> torch.Tensor:
    """Two arms of [x, y, z, 6D rotation, gripper] with random proper rotations, (*shape, 20)."""
    q = torch.linalg.qr(torch.randn(*shape, 2, 3, 3, generator=generator)).Q
    rotations = q * torch.linalg.det(q)[..., None, None]
    position, gripper = (
        torch.rand(*shape, 2, 3, generator=generator),
        torch.rand(*shape, 2, 1, generator=generator),
    )
    return torch.cat([position, matrix_to_rot6d(rotations), gripper], -1).flatten(-2)


def test_end_effector_poses_are_composed_as_poses():
    """Released contract: per arm, position = anchor + delta, rotation = R_delta @ R_anchor, gripper absolute."""
    generator = torch.Generator().manual_seed(0)
    step = OraRelativeActionsProcessorStep(enabled=True, exclude_joints=[], pose_arms=[0, 10])
    state, actions = end_effector_poses(2, generator=generator), end_effector_poses(2, 4, generator=generator)

    delta = step.relative(actions, state)
    torch.testing.assert_close(step.absolute(delta, state), actions)
    anchor = rot6d_to_matrix(state[:, None, 13:19])
    torch.testing.assert_close(
        rot6d_to_matrix(delta[..., 13:19]) @ anchor, rot6d_to_matrix(actions[..., 13:19])
    )
    torch.testing.assert_close(delta[..., 10:13], actions[..., 10:13] - state[:, None, 10:13])
    torch.testing.assert_close(delta[..., [9, 19]], actions[..., [9, 19]])
    # Holding after the end of the task keeps the anchor pose and the last gripper commands.
    still = step.absolute(step.still(actions[:, -1]), state)
    held = torch.cat([state[:, :9], actions[:, -1, 9:10], state[:, 10:19], actions[:, -1, 19:]], -1)
    torch.testing.assert_close(still, held)


def test_synchronous_actions_run_one_chunk_behind_the_observations(assets, monkeypatch):
    """Released contract (action_start_offset = n_action_steps = 5): the chunk played from tick t was predicted,
    and is anchored, at tick t - 5; the first observation predicts the first two chunks."""
    config = make_config(assets, use_relative_actions=True, relative_exclude_joints=[])
    policy = OraPolicy(config)
    preprocessor, postprocessor = make_ora_pre_post_processors(config, dataset_stats=STATS)
    bind_relative_anchor(policy, preprocessor)
    predicted_from = []

    def predict(batch):  # chunk k holds the relative action k
        predicted_from.append(batch["tick"])
        return torch.full((1, config.chunk_size, ACTION_DIM), float(len(predicted_from) - 1))

    monkeypatch.setattr(policy, "predict_action_chunk", predict)
    played = []
    for tick in range(15):
        observation = {OBS_STATE: torch.full((STATE_DIM,), float(tick) / 100)}
        batch = preprocessor({**observation, **{key: torch.rand(shape) for key, shape in CAMERAS.items()}})
        played.append(postprocessor(policy.select_action({**batch, "tick": tick}))[0, 0].item())
        if tick == 7:  # a text query between two actions takes no anchor
            policy.drop_queued_actions()
            preprocessor(
                {
                    **observation,
                    QUERY_KIND: "vqa",
                    QUERY_TEXT: "what is on the table?",
                    **{key: torch.rand(shape) for key, shape in CAMERAS.items()},
                }
            )

    # The query at tick 7 dropped the rest of chunk 1: chunk 2 (predicted, and anchored, at tick 5) plays from 8.
    assert predicted_from == [0, 0, 5, 8, 13]
    expected = [0.0] * 5 + [1.0] * 3 + [2.05] * 5 + [3.08] * 2
    torch.testing.assert_close(torch.tensor(played), torch.tensor(expected))


def test_relative_actions_follow_the_fine_tuning_config(assets, tmp_path):
    """A checkpoint saved with pose arms, loaded for a joint-space fine-tune, takes the new config's settings."""
    released = make_config(assets, use_relative_actions=True, pose_action_arms=[])
    OraPolicy(released)  # fills in the codec's configuration
    preprocessor, postprocessor = make_ora_pre_post_processors(released, dataset_stats=STATS)
    preprocessor.steps[2].pose_arms = [0]  # as a 20-D pose checkpoint would record
    preprocessor.save_pretrained(tmp_path)
    postprocessor.save_pretrained(tmp_path)

    fine_tune = make_config(assets, use_relative_actions=False, action_start_offset=0)
    OraPolicy(fine_tune)
    preprocessor, postprocessor = make_ora_pre_post_processors_from_pretrained(fine_tune, str(tmp_path))
    relative = preprocessor.get_step(OraRelativeActionsProcessorStep)
    assert (relative.enabled, relative.pose_arms, relative.anchor_lag) == (False, [], 0)
    assert not postprocessor.steps[1].enabled


def test_a_step_after_the_episode_end_is_trained_to_end_the_task(assets):
    config = make_config(assets)
    policy = OraPolicy(config)
    preprocessor, _ = make_ora_pre_post_processors(config, dataset_stats=STATS)
    sample = window_batch(config, batch_size=1)
    action_pad = torch.zeros(1, config.n_history_steps, config.chunk_size, dtype=torch.bool)
    action_pad[:, -1] = True  # the last step's chunk lies entirely after the episode's end
    sample[f"{ACTION}_is_pad"] = action_pad.flatten(1)
    batch = preprocessor(sample)
    token_ids, supervised = batch[OBS_LANGUAGE_TOKENS][0], batch[ORA_LOSS_MASK][0]
    is_slot = batch[ORA_ACTION_SLOTS][0] >= 0
    assert token_ids[supervised & ~is_slot].tolist() == [config.token_ids["im_end"]] * 2 + [
        config.token_ids["task_done"]
    ]
    assert int(is_slot.sum()) == 2 * policy.action_codec.tokens_per_chunk
    loss, _ = policy.forward(batch)
    assert torch.isfinite(loss)


def test_save_reload_and_act_through_the_processors(assets, tmp_path, monkeypatch):
    config = make_config(assets)
    policy = OraPolicy(config)
    preprocessor, postprocessor = make_ora_pre_post_processors(config, dataset_stats=STATS)
    policy.save_pretrained(tmp_path / "ckpt")
    preprocessor.save_pretrained(tmp_path / "ckpt")
    postprocessor.save_pretrained(tmp_path / "ckpt")

    monkeypatch.chdir(tmp_path)
    reloaded = OraPolicy.from_pretrained("ckpt")
    pre = PolicyProcessorPipeline.from_pretrained("ckpt", config_filename="policy_preprocessor.json")
    for (name, value), reloaded_value in zip(
        policy.state_dict().items(), reloaded.state_dict().values(), strict=True
    ):
        torch.testing.assert_close(value, reloaded_value, msg=name)
    assert not os.path.isabs(pre.steps[-2].tokenizer_name)
    # Reasoning is decoded with the checkpoint's tokenizer, without the VLM it was built from.
    reloaded.config.vlm = str(tmp_path / "removed_vlm")
    assert reloaded.tokenizer.get_vocab() == pre.steps[-2].tokenizer.get_vocab()

    observation = step_observation(window_batch(config, batch_size=1), 0)
    expected = policy.select_action(preprocessor(dict(observation)))
    action = reloaded.select_action(pre(dict(observation)))
    torch.testing.assert_close(postprocessor(action), postprocessor(expected))
    assert action.shape == (1, ACTION_DIM)


def test_a_new_codec_replaces_the_checkpoints(assets, tmp_path):
    config = make_config(assets)
    policy = OraPolicy(config)
    policy.save_pretrained(tmp_path / "ckpt")

    swapped_config = PreTrainedConfig.from_pretrained(tmp_path / "ckpt")
    swapped_config.action_codec = str(assets / "other_codec")
    swapped = OraPolicy.from_pretrained(tmp_path / "ckpt", config=swapped_config)

    expected = load_file(assets / "other_codec" / "model.safetensors")
    for name, value in swapped.action_codec.state_dict().items():
        torch.testing.assert_close(value, expected[name])
    torch.testing.assert_close(swapped.vlm.lm_head.weight, policy.vlm.lm_head.weight)
    assert swapped.config.action_codec_config["source"] == str(assets / "other_codec")
    with pytest.raises(FileNotFoundError, match="with its preprocessor"):
        _ = swapped.tokenizer  # saved without its preprocessor, the checkpoint has no tokenizer
    assert swapped.config.normalization_mapping["ACTION"] == NormalizationMode.IDENTITY


def test_a_base_with_another_codec_keeps_the_trained_codec(assets, tmp_path):
    """A LoRA adapter trained on a new codec reloads its base, which still holds the original codec."""
    OraPolicy(make_config(assets)).save_pretrained(tmp_path / "base")
    trained = OraPolicy(make_config(assets, action_codec=str(assets / "other_codec")))
    reloaded = OraPolicy.from_pretrained(tmp_path / "base", config=trained.config)

    expected = load_file(assets / "other_codec" / "model.safetensors")
    for name, value in reloaded.action_codec.state_dict().items():
        torch.testing.assert_close(value, expected[name])

    moved = OraPolicy(make_config(assets, action_codec=str(assets / "other_codec"))).config
    moved.action_codec = str(tmp_path / "moved_codec")
    with pytest.raises(FileNotFoundError, match="--policy.action_codec"):
        OraPolicy.from_pretrained(tmp_path / "base", config=moved)


def test_a_codec_trained_on_other_dimensions_is_refused(assets, tmp_path):
    tiny_codec(tmp_path / "relative_codec", relative_action_names=["joint_0", "joint_1"])
    names = ["joint_0", "joint_1", "gripper"]
    relative = make_config(
        assets,
        action_codec=str(tmp_path / "relative_codec"),
        action_feature_names=names,
        use_relative_actions=True,
    )
    OraPolicy(relative)
    absolute = make_config(assets, action_codec=str(tmp_path / "relative_codec"), action_feature_names=names)
    with pytest.raises(ValueError, match="relative dimensions"):
        OraPolicy(absolute)
    reordered = make_config(
        assets,
        action_codec=str(tmp_path / "relative_codec"),
        action_feature_names=["joint_1", "joint_0", "gripper"],
        use_relative_actions=True,
    )
    with pytest.raises(ValueError, match="in this order"):
        OraPolicy(reordered)


def test_eviction_mask_follows_the_upstream_rule():
    steps = torch.tensor([[0, 0, 1, 1, 2, 2, -1]])
    preserved = torch.tensor([[True, True, False, False, False, False, False]])
    padding = torch.tensor([[True] * 6 + [False]])
    mask = modeling_ora.eviction_mask(steps, preserved, padding)[0, 0]
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 1, 0, 0],
            [1, 1, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected)
