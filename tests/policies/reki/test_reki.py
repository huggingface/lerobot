# Copyright 2026 Kyutai and The HuggingFace Inc. team. All rights reserved.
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

"""Offline unit and contract tests for the REKI Vision-Language-Action policy."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub import save_torch_state_dict

pytest.importorskip("transformers")

from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402
from tokenizers.pre_tokenizers import Whitespace  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config  # noqa: E402
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor  # noqa: E402
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.inference.rtc import validate_local_chunk_policy  # noqa: E402
from lerobot.optim.factory import make_optimizer_and_scheduler  # noqa: E402
from lerobot.policies.factory import (  # noqa: E402
    get_policy_class,
    make_policy_config,
    make_pre_post_processors,
)
from lerobot.policies.reki import (  # noqa: E402
    RekiConfig,
    RekiPolicy,
    make_reki_pre_post_processors,
)
from lerobot.policies.reki.configuration_reki import CAMERA_ROLE_TOKEN_IDS  # noqa: E402
from lerobot.policies.reki.processor_reki import (  # noqa: E402
    REKI_K_EFF,
    RekiPreprocessorStep,
    euler_xyz_to_rotvec_np,
    recenter_euler_roll_inplace,
    resolve_camera_keys_and_roles,
    rotvec_to_euler_xyz_np,
    structured_prompt,
)
from lerobot.policies.reki.qwen3_5_with_expert import RegisterAdaRMSNorm, RegisterCache  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS, OBS_STATE  # noqa: E402
from lerobot.utils.feature_spec import FeatureSpec  # noqa: E402
from lerobot.utils.import_utils import _peft_available  # noqa: E402

TINY_VOCAB_SIZE = 256
TINY_EXPERT_HIDDEN = 32
TINY_EXPERT_INTERMEDIATE = 64
TINY_EXPERT_LAYERS = 2
TINY_EXPERT_HEADS = 2
TINY_EXPERT_REGISTERS = 4
TINY_CHUNK_SIZE = 6
TINY_MAX_ACTION_DIM = 16
TINY_IMAGE_SIZE = 64
ACTION_DIM = 7
STATE_DIM = 8

QWEN_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}"
    "{% else %}{% for item in message['content'] %}"
    "{% if item['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
    "{% endfor %}{% endif %}<|im_end|>\n"
    "{% endfor %}"
)

BASE_WORDS = [
    "<unk>",
    "<pad>",
    "user",
    "assistant",
    "embodiment",
    "franka",
    "so101",
    "unknown",
    "instruction",
    "Pick",
    "pick",
    "up",
    "the",
    "red",
    "cube",
    "Open",
    "open",
    "drawer",
    "fps",
    "10",
    "20",
    "50",
    "control",
    "mode",
    "delta",
    "end",
    "effector",
    "joint",
    ":",
    ".",
    "-",
    "\n",
]

SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
]


def _build_tiny_qwen3_5_dir(root: Path, *, vocab_size: int = TINY_VOCAB_SIZE) -> tuple[Path, dict[str, Any]]:
    """Write a self-contained tiny Qwen3.5 config + processor folder requiring zero network access."""
    root.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {}
    for word in BASE_WORDS:
        if word not in vocab:
            vocab[word] = len(vocab)
    while len(vocab) < 96:
        vocab[f"tok_{len(vocab)}"] = len(vocab)
    for sp in SPECIAL_TOKENS:
        vocab[sp] = len(vocab)

    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<|im_end|>",
        additional_special_tokens=SPECIAL_TOKENS,
    )
    fast_tok.chat_template = QWEN_CHAT_TEMPLATE

    img_proc = Qwen2VLImageProcessor(
        min_pixels=32 * 32,
        max_pixels=TINY_IMAGE_SIZE * TINY_IMAGE_SIZE,
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
    )
    vid_proc = Qwen3VLVideoProcessor()
    proc = Qwen3VLProcessor(
        image_processor=img_proc,
        tokenizer=fast_tok,
        video_processor=vid_proc,
        chat_template=QWEN_CHAT_TEMPLATE,
    )
    proc.save_pretrained(root)

    qwen_cfg = Qwen3_5Config(
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "tie_word_embeddings": True,
            "pad_token_id": vocab["<pad>"],
            "eos_token_id": vocab["<|im_end|>"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "in_channels": 3,
            "out_hidden_size": 64,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 64,
        },
        image_token_id=vocab["<|image_pad|>"],
        video_token_id=vocab["<|video_pad|>"],
        vision_start_token_id=vocab["<|vision_start|>"],
        vision_end_token_id=vocab["<|vision_end|>"],
        tie_word_embeddings=True,
    )
    cfg_dict = qwen_cfg.to_dict()
    (root / "config.json").write_text(json.dumps(cfg_dict))
    return root, cfg_dict


@pytest.fixture(scope="module")
def tiny_vlm_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Module-scoped tiny offline Qwen3.5 VLM directory and serialized config dict."""
    vlm_dir = tmp_path_factory.mktemp("tiny_qwen3_5")
    return _build_tiny_qwen3_5_dir(vlm_dir)


def _default_features(
    state_dim: int = STATE_DIM,
    action_dim: int = ACTION_DIM,
    cameras: tuple[str, ...] = ("observation.images.top", "observation.images.wrist"),
) -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    in_feats: dict[str, PolicyFeature] = {
        cam: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 48)) for cam in cameras
    }
    if state_dim > 0:
        in_feats[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(state_dim,))
    out_feats = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))}
    return in_feats, out_feats


def _identity_stats(
    state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM
) -> dict[str, dict[str, torch.Tensor]]:
    return {
        OBS_STATE: {
            "q01": -torch.ones(state_dim, dtype=torch.float32),
            "q99": torch.ones(state_dim, dtype=torch.float32),
        },
        ACTION: {
            "q01": -torch.ones(action_dim, dtype=torch.float32),
            "q99": torch.ones(action_dim, dtype=torch.float32),
        },
    }


def _make_tiny_reki_config(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
    *,
    state_dim: int = STATE_DIM,
    action_dim: int = ACTION_DIM,
    cameras: tuple[str, ...] = ("observation.images.top", "observation.images.wrist"),
    **overrides: Any,
) -> RekiConfig:
    vlm_dir, vlm_cfg_dict = tiny_vlm_bundle
    in_feats, out_feats = _default_features(state_dim=state_dim, action_dim=action_dim, cameras=cameras)
    params: dict[str, Any] = {
        "device": "cpu",
        "dtype": torch.float32,
        "vlm_model_id": str(vlm_dir),
        "vlm_config": vlm_cfg_dict,
        "load_vlm_weights": False,
        "chunk_size": TINY_CHUNK_SIZE,
        "n_action_steps": None,
        "max_action_dim": TINY_MAX_ACTION_DIM,
        "history_k": 3,
        "history_stride_s": 0.3,
        "fps": 20.0,
        "image_size": TINY_IMAGE_SIZE,
        "action_expert_hidden_size": TINY_EXPERT_HIDDEN,
        "action_expert_intermediate_size": TINY_EXPERT_INTERMEDIATE,
        "action_expert_num_layers": TINY_EXPERT_LAYERS,
        "action_expert_num_heads": TINY_EXPERT_HEADS,
        "action_expert_num_registers": TINY_EXPERT_REGISTERS,
        "robot_type": "franka",
        "control_mode": "delta end-effector",
        "flow_draws": 2,
        "num_inference_steps": 3,
        "train_vision_blocks": 1,
        "gradient_checkpointing": False,
        "state_dropout_prob": 0.0,
        "camera_dropout_prob": 0.0,
        "shuffle_cameras": False,
        "embodiment_dropout_prob": 0.0,
        "fps_dropout_prob": 0.0,
        "input_features": in_feats,
        "output_features": out_feats,
    }
    params.update(overrides)
    return RekiConfig(**params)


def _sample_raw_batch(
    *,
    batch_size: int = 2,
    history_k: int = 3,
    chunk_size: int = TINY_CHUNK_SIZE,
    state_dim: int = STATE_DIM,
    action_dim: int = ACTION_DIM,
    cameras: tuple[str, ...] = ("observation.images.top", "observation.images.wrist"),
    training: bool = True,
    seed: int = 7,
) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    batch: dict[str, Any] = {}
    for cam in cameras:
        if training and history_k > 1:
            batch[cam] = torch.rand(batch_size, history_k, 3, 48, 48, generator=gen)
        else:
            batch[cam] = torch.rand(batch_size, 3, 48, 48, generator=gen)
    if state_dim > 0:
        if training and history_k > 1:
            batch[OBS_STATE] = torch.rand(batch_size, history_k, state_dim, generator=gen) * 1.6 - 0.8
        else:
            batch[OBS_STATE] = torch.rand(batch_size, state_dim, generator=gen) * 1.6 - 0.8
    batch["task"] = ["pick up the red cube", "open the drawer"][:batch_size]
    if training:
        total_steps = (history_k if history_k > 1 else 1) * chunk_size
        batch[ACTION] = torch.rand(batch_size, total_steps, action_dim, generator=gen) * 1.6 - 0.8
    return batch


def test_factory_registration_and_config_validation(tiny_vlm_bundle: tuple[Path, dict[str, Any]]) -> None:
    assert get_policy_class("reki") is RekiPolicy
    with pytest.raises(ValueError, match="requires `fps`"):
        make_policy_config("reki", device="cpu")
    cfg = make_policy_config("reki", device="cpu", fps=50.0)
    assert isinstance(cfg, RekiConfig)
    assert cfg.dtype is torch.bfloat16
    assert cfg.n_action_steps == 50

    # Delta indices with history_k=3 (chunk_size=25 > stride=20 defaults n_action_steps to stride=20) vs history_k=1.
    cfg_k3 = _make_tiny_reki_config(
        tiny_vlm_bundle, history_k=3, fps=20.0, history_stride_s=1.0, chunk_size=25
    )
    assert cfg_k3.n_action_steps == 20
    assert cfg_k3.observation_delta_indices == [-40, -20, 0]
    assert cfg_k3.action_delta_indices == [
        *range(-40, -15),
        *range(-20, 5),
        *range(0, 25),
    ]
    assert cfg_k3.reward_delta_indices is None

    cfg_k1 = _make_tiny_reki_config(tiny_vlm_bundle, history_k=1, fps=None, chunk_size=6, n_action_steps=4)
    assert cfg_k1.n_action_steps == 4
    assert cfg_k1.observation_delta_indices is None
    assert cfg_k1.action_delta_indices == [0, 1, 2, 3, 4, 5]

    with pytest.raises(ValueError, match="requires `fps`"):
        _make_tiny_reki_config(tiny_vlm_bundle, history_k=3, fps=None)
    with pytest.raises(ValueError, match="exceeds chunk_size"):
        _make_tiny_reki_config(tiny_vlm_bundle, history_k=3, fps=20.0, history_stride_s=1.0, chunk_size=10)
    with pytest.raises(ValueError, match="n_action_steps"):
        _make_tiny_reki_config(
            tiny_vlm_bundle, history_k=3, fps=10.0, history_stride_s=1.0, chunk_size=50, n_action_steps=50
        )
    with pytest.raises(ValueError, match="n_obs_steps=1"):
        _make_tiny_reki_config(tiny_vlm_bundle, n_obs_steps=2)
    with pytest.raises(ValueError, match="n_action_steps"):
        _make_tiny_reki_config(tiny_vlm_bundle, history_k=1, chunk_size=6, n_action_steps=8)
    with pytest.raises(ValueError, match="divisible"):
        _make_tiny_reki_config(tiny_vlm_bundle, action_expert_hidden_size=30, action_expert_num_heads=4)
    with pytest.raises(ValueError, match="state_encoding"):
        _make_tiny_reki_config(tiny_vlm_bundle, state_encoding="concat")
    with pytest.raises(ValueError, match="visual input feature"):
        bad_vis = _make_tiny_reki_config(tiny_vlm_bundle, cameras=())
        bad_vis.validate_features()
    with pytest.raises(ValueError, match="exceeds max_action_dim"):
        bad_act = _make_tiny_reki_config(tiny_vlm_bundle, action_dim=20, max_action_dim=16)
        bad_act.validate_features()
    with pytest.raises(ValueError, match="observation.state"):
        bad_state = _make_tiny_reki_config(tiny_vlm_bundle, state_dim=0, state_encoding="adaln")
        bad_state.validate_features()


def test_embodiment_resolution(tiny_vlm_bundle: tuple[Path, dict[str, Any]]) -> None:
    cfg_franka = _make_tiny_reki_config(tiny_vlm_bundle, robot_type="franka", state_dim=8)
    emb, banks = cfg_franka.resolve_active_embodiment()
    assert emb == "franka" and banks == {"franka": 8}

    cfg_so101 = _make_tiny_reki_config(tiny_vlm_bundle, robot_type="so101", state_dim=6)
    emb_so, banks_so = cfg_so101.resolve_active_embodiment()
    assert emb_so == "so101_6d" and banks_so == {"so101_6d": 6}

    cfg_mismatch = _make_tiny_reki_config(tiny_vlm_bundle, embodiment="franka", state_dim=6)
    with pytest.raises(ValueError, match="expects state dim 8"):
        cfg_mismatch.resolve_active_embodiment()


def test_rotation_helpers_and_pre_post_processor_transforms(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    rng = np.random.default_rng(42)
    rotvecs = rng.uniform(-0.8, 0.8, size=(12, 3))
    rotvecs[0] = np.array([0.0, 0.0, 0.0])
    rotvecs[1] = np.array([1e-10, -2e-10, 1.5e-10])
    eulers = rotvec_to_euler_xyz_np(rotvecs)
    recovered = euler_xyz_to_rotvec_np(eulers)
    np.testing.assert_allclose(recovered, rotvecs, atol=1e-6)

    roll_sample = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]], dtype=np.float64)
    recenter_euler_roll_inplace(roll_sample, [[0, 3]])
    assert np.all((roll_sample[:, 0] >= -math.pi) & (roll_sample[:, 0] <= math.pi))

    # LIBERO-style 9D raw state sliced/padded to 8D + Euler blocks + gripper flip + qk01/qk99 stats.
    cfg = _make_tiny_reki_config(
        tiny_vlm_bundle,
        state_dim=9,
        action_dim=7,
        embodiment="franka",
        state_slice=[0, 1, 2, 3, 4, 5, 6, None],
        state_euler_blocks=[[3, 6]],
        state_recenter_roll=True,
        action_euler_blocks=[[3, 6]],
        gripper_flip_action=[6],
    )
    stats = {
        OBS_STATE: {
            "qk01": torch.full((8,), -3.5, dtype=torch.float32),
            "qk99": torch.full((8,), 3.5, dtype=torch.float32),
        },
        ACTION: {
            "qk01": torch.full((7,), -1.5, dtype=torch.float32),
            "qk99": torch.full((7,), 1.5, dtype=torch.float32),
        },
    }
    pre, post = make_reki_pre_post_processors(cfg, dataset_stats=stats, stats_already_transformed=True)

    raw_act = torch.tensor([[[0.2, -0.3, 0.1, 0.25, -0.15, 0.35, 0.75]]] * 1, dtype=torch.float32).repeat(
        1, TINY_CHUNK_SIZE * 3, 1
    )
    raw_batch = _sample_raw_batch(
        batch_size=1,
        history_k=3,
        state_dim=9,
        action_dim=7,
        training=True,
    )
    raw_batch[ACTION] = raw_act.clone()
    processed = pre(raw_batch)

    assert processed[OBS_STATE].shape == (1, 3, 8)
    # 8th slot was `None` (zero before normalization -> 0.0 under symmetric [-3.5, 3.5] quantiles).
    torch.testing.assert_close(processed[OBS_STATE][..., 7], torch.zeros(1, 3), atol=1e-6, rtol=0)
    # Action gripper dim (6) was 0.75 -> normalized +0.5 -> negated to -0.5.
    torch.testing.assert_close(
        processed[ACTION][..., 6], torch.full((1, TINY_CHUNK_SIZE * 3), -0.5), atol=1e-5, rtol=0
    )

    unnorm_act = post(processed[ACTION])
    assert unnorm_act.device.type == "cpu" and unnorm_act.dtype == torch.float32
    torch.testing.assert_close(unnorm_act, raw_act, atol=1e-5, rtol=1e-5)

    # Raw 9D trainer dataset_stats are sliced in memory to 8D without overwriting sentinel quantiles.
    raw_trainer_stats = {
        OBS_STATE: {
            "q01": torch.full((9,), -123.0, dtype=torch.float32),
            "q99": torch.full((9,), 123.0, dtype=torch.float32),
        },
        ACTION: {
            "q01": torch.full((7,), -45.0, dtype=torch.float32),
            "q99": torch.full((7,), 45.0, dtype=torch.float32),
        },
    }
    pre_raw, post_raw = make_reki_pre_post_processors(cfg, dataset_stats=raw_trainer_stats)
    norm_step = next(s for s in pre_raw.steps if hasattr(s, "_tensor_stats"))
    assert norm_step._tensor_stats[OBS_STATE]["q01"].shape == (8,)
    torch.testing.assert_close(
        norm_step._tensor_stats[OBS_STATE]["q01"],
        torch.tensor([-123.0] * 7 + [0.0], dtype=torch.float32),
    )
    torch.testing.assert_close(
        norm_step._tensor_stats[ACTION]["q01"],
        torch.full((7,), -45.0, dtype=torch.float32),
    )
    inf_out = pre_raw(_sample_raw_batch(batch_size=1, state_dim=9, action_dim=7, training=False))
    assert inf_out[OBS_STATE].shape == (1, 8)
    decoded = post_raw(torch.zeros(1, TINY_CHUNK_SIZE, 7))
    assert decoded.shape == (1, TINY_CHUNK_SIZE, 7)


def test_camera_role_tokens_and_structured_prompt(tmp_path: Path) -> None:
    prompt = structured_prompt("pick_up_cube", "franka", 20.0, "delta end-effector")
    assert prompt == (
        "embodiment: franka\ninstruction: pick up cube\nfps: 20\ncontrol mode: delta end-effector\n"
    )

    cam_map = {
        "observation.images.wrist": "camera_wrist_left",
        "observation.images.main": "camera_top",
    }
    ordered, roles = resolve_camera_keys_and_roles(
        ["observation.images.wrist", "observation.images.main"], camera_map=cam_map
    )
    assert ordered == ["observation.images.main", "observation.images.wrist"]
    assert roles == ["overhead", "wrist_left"]

    # Build a processor dir whose config.json declares Qwen3.5's 248320-row embedding table
    # so spare camera-role tokens (248080, 248082) are inserted before `<|vision_start|>`.
    full_vocab_dir, _ = _build_tiny_qwen3_5_dir(tmp_path / "role_tok_vlm", vocab_size=248320)
    step = RekiPreprocessorStep(
        processor_dir=str(full_vocab_dir),
        camera_keys=ordered,
        camera_roles=roles,
        image_size=TINY_IMAGE_SIZE,
        use_camera_role_tokens=True,
        prompt_verbosity=1,
        robot_type="franka",
        fps=20.0,
    )
    raw = {
        "observation.images.main": torch.rand(1, 3, 48, 48),
        "observation.images.wrist": torch.rand(1, 3, 48, 48),
        "task": ["pick up cube"],
    }
    from lerobot.lerobot_types import TransitionKey

    out_tr = step(
        {TransitionKey.OBSERVATION: raw, TransitionKey.COMPLEMENTARY_DATA: {"task": ["pick up cube"]}}
    )
    toks = out_tr[TransitionKey.COMPLEMENTARY_DATA][OBS_LANGUAGE_TOKENS].tolist()
    assert CAMERA_ROLE_TOKEN_IDS["overhead"] in toks
    assert CAMERA_ROLE_TOKEN_IDS["wrist_left"] in toks
    ov_pos = toks.index(CAMERA_ROLE_TOKEN_IDS["overhead"])
    wl_pos = toks.index(CAMERA_ROLE_TOKEN_IDS["wrist_left"])
    assert toks[ov_pos + 1] == step._vision_start_id
    assert toks[wl_pos + 1] == step._vision_start_id


def test_training_forward_padding_invariance_gradients_and_optimizer(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    cfg = _make_tiny_reki_config(tiny_vlm_bundle, train_vision_blocks=1, flow_draws=2)
    policy = RekiPolicy(cfg)
    pre, _ = make_pre_post_processors(policy.config, dataset_stats=_identity_stats())

    # 1. Episode-start observation padding + episode-end action suffix padding invariance.
    raw_a = _sample_raw_batch(batch_size=2, history_k=3, seed=11)
    # Sample 0 has frame 0 padded (k_eff=2); sample 1 has frames 0 & 1 padded (k_eff=1).
    obs_pad = torch.tensor([[True, False, False], [True, True, False]])
    raw_a["observation.images.top_is_pad"] = obs_pad
    raw_a["observation.images.wrist_is_pad"] = obs_pad
    raw_a[f"{OBS_STATE}_is_pad"] = obs_pad

    # Mark last 2 steps of sample 0's final chunk as episode-end padded.
    act_pad = torch.zeros((2, 3 * TINY_CHUNK_SIZE), dtype=torch.bool)
    act_pad[0, -2:] = True
    raw_a["action_is_pad"] = act_pad

    raw_b = {k: (v.clone() if isinstance(v, torch.Tensor) else list(v)) for k, v in raw_a.items()}
    # Mutate all padded observation frames and padded action targets to wild sentinel values.
    raw_b["observation.images.top"][0, 0] = 1.0
    raw_b["observation.images.top"][1, :2] = 0.0
    raw_b["observation.images.wrist"][0, 0] = 0.0
    raw_b["observation.images.wrist"][1, :2] = 1.0
    raw_b[OBS_STATE][0, 0] = 999.0
    raw_b[OBS_STATE][1, :2] = -999.0
    raw_b[ACTION][0, :TINY_CHUNK_SIZE] = 555.0
    raw_b[ACTION][1, : 2 * TINY_CHUNK_SIZE] = -555.0
    raw_b[ACTION][0, -2:] = -777.0

    batch_a = pre(raw_a)
    batch_b = pre(raw_b)
    assert batch_a[REKI_K_EFF].tolist() == [2, 1]
    assert batch_b[REKI_K_EFF].tolist() == [2, 1]

    # Total valid action rows: sample 0 has 6 + 4 = 10 rows, sample 1 has 6 rows -> 16 rows across 3 blocks.
    fixed_noise = torch.randn(16, TINY_MAX_ACTION_DIM, generator=torch.Generator().manual_seed(3))
    fixed_time = torch.tensor([0.25, 0.6, 0.85], dtype=torch.float32)

    policy.eval()
    with torch.no_grad():
        loss_a, dict_a = policy.forward(batch_a, noise=fixed_noise, time=fixed_time)
        loss_b, dict_b = policy.forward(batch_b, noise=fixed_noise, time=fixed_time)
    torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)
    assert dict_a["flow_loss"] == dict_b["flow_loss"]

    # 2. Backward pass, frozen early vision block vs trainable trailing vision block, and optimizer step.
    policy.train()
    policy.zero_grad()
    train_batch = pre(_sample_raw_batch(batch_size=2, history_k=3, seed=19))
    loss, loss_dict = policy.forward(train_batch)
    assert torch.isfinite(loss) and loss_dict["flow_loss"] > 0.0
    loss.backward()

    visual_blocks = policy.model.vlm_with_expert.image_encoder.blocks
    assert all(p.grad is None for p in visual_blocks[0].parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in visual_blocks[-1].parameters())
    assert policy.model.action_out_proj.weight.grad is not None
    assert torch.isfinite(policy.model.action_out_proj.weight.grad).all()

    # Differential LR parameter groups + PraxisAdamW + WarmupStableDecay scheduler step.
    param_groups = policy.get_optim_params()
    assert isinstance(param_groups, list) and len(param_groups) >= 4
    lrs = {round(g["lr"], 10) for g in param_groups}
    assert round(cfg.optimizer_lr, 10) in lrs
    assert round(cfg.optimizer_lr * cfg.backbone_lr_scale, 10) in lrs

    opt_cfg = cfg.get_optimizer_preset()
    sched_cfg = cfg.get_scheduler_preset()
    train_stub = SimpleNamespace(
        optimizer=opt_cfg,
        scheduler=sched_cfg,
        steps=20,
        use_policy_training_preset=True,
    )
    optimizer, scheduler = make_optimizer_and_scheduler(train_stub, policy)
    optimizer.step()
    assert scheduler is not None
    scheduler.step()
    optimizer.zero_grad()

    # Verify train_expert_only freezes the entire VLM.
    expert_only_policy = RekiPolicy(_make_tiny_reki_config(tiny_vlm_bundle, train_expert_only=True))
    assert not any(p.requires_grad for p in expert_only_policy.model.vlm_with_expert.vlm.parameters())
    assert all(p.requires_grad for p in expert_only_policy.model.vlm_with_expert.action_expert.parameters())


def test_register_memory_causality_and_streaming_cache_equivalence(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    torch.manual_seed(123)
    cfg = _make_tiny_reki_config(tiny_vlm_bundle, history_k=3, flow_draws=1, num_inference_steps=2)
    policy = RekiPolicy(cfg)
    # Give AdaRMS modulation layers non-zero weights so self-attention residuals actively propagate register memory.
    with torch.no_grad():
        for mod in policy.model.vlm_with_expert.action_expert.modules():
            if isinstance(mod, RegisterAdaRMSNorm) and mod.dense is not None:
                torch.nn.init.normal_(mod.dense.weight, std=0.15)
    policy.eval()
    pre, _ = make_pre_post_processors(policy.config, dataset_stats=_identity_stats())

    raw_orig = _sample_raw_batch(batch_size=1, history_k=3, seed=31)
    raw_future_mut = {k: (v.clone() if isinstance(v, torch.Tensor) else list(v)) for k, v in raw_orig.items()}
    # Mutate ONLY future frame 2.
    raw_future_mut["observation.images.top"][0, 2] = 1.0 - raw_future_mut["observation.images.top"][0, 2]
    raw_future_mut[OBS_STATE][0, 2] = -raw_future_mut[OBS_STATE][0, 2]

    raw_past_mut = {k: (v.clone() if isinstance(v, torch.Tensor) else list(v)) for k, v in raw_orig.items()}
    # Mutate frame 0 (past).
    raw_past_mut["observation.images.top"][0, 0] = 1.0 - raw_past_mut["observation.images.top"][0, 0]
    raw_past_mut[ACTION][0, :TINY_CHUNK_SIZE] = -raw_past_mut[ACTION][0, :TINY_CHUNK_SIZE]

    noise_3 = torch.randn(
        3 * TINY_CHUNK_SIZE, TINY_MAX_ACTION_DIM, generator=torch.Generator().manual_seed(5)
    )
    ones_time = torch.ones(3, dtype=torch.float32)

    def _batched_mse_per_frame(raw: dict[str, Any]) -> torch.Tensor:
        b = pre(raw)
        vis, seq_lens = policy._unpack_vision_inputs(b)
        actions, pad_mask, _, robot_idx, cs_per_sample, expert_state = (
            policy._prepare_training_actions_and_states(b, [3], torch.device("cpu"))
        )
        prefix = policy.model.vlm_with_expert.embed_vlm_inputs(
            input_ids=b[OBS_LANGUAGE_TOKENS], vision_inputs=vis, seq_lens=seq_lens
        )
        policy.model.vlm_with_expert.fwd.flow_draws = 1
        mse = policy.model.forward(
            prefix,
            seq_lens,
            actions=actions,
            robot_indices=robot_idx,
            cs_per_sample=cs_per_sample,
            expert_state=expert_state,
            group_index=b["reki_group_index"],
            frame_pos=b["reki_frame_pos"],
            action_dim_mask=pad_mask,
            noise=noise_3,
            time=ones_time,
        )
        return mse[:, :ACTION_DIM].reshape(3, TINY_CHUNK_SIZE, ACTION_DIM)

    with torch.no_grad():
        mse_orig = _batched_mse_per_frame(raw_orig)
        mse_future = _batched_mse_per_frame(raw_future_mut)
        mse_past = _batched_mse_per_frame(raw_past_mut)

    # Causality: mutating frame 2 must NOT alter frame 0 or frame 1 predictions.
    torch.testing.assert_close(mse_orig[:2], mse_future[:2], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(mse_orig[2], mse_future[2], atol=1e-5)
    # Memory propagation: mutating frame 0's image changes frame 0's registers, which alters frames 1 & 2.
    assert not torch.allclose(mse_orig[1], mse_past[1], atol=1e-6)

    # Streaming RegisterCache step-1 velocity at tau=1.0 across frames 0, 1, 2 must match batched forward at tau=1.0!
    b_full = pre(raw_orig)
    vis_all, seq_lens_all = policy._unpack_vision_inputs(b_full)
    tok_segs = b_full[OBS_LANGUAGE_TOKENS].split(seq_lens_all.tolist(), dim=0)
    actions_all, pad_mask_all, _, _, _, expert_state_all = policy._prepare_training_actions_and_states(
        b_full, [3], torch.device("cpu")
    )
    assert expert_state_all is not None
    reg_cache = RegisterCache(
        num_layers=TINY_EXPERT_LAYERS,
        n_reg=TINY_EXPERT_REGISTERS,
        capacity=2,
        n_heads=TINY_EXPERT_HEADS,
        head_dim=TINY_EXPERT_HIDDEN // TINY_EXPERT_HEADS,
        dtype=torch.float32,
        device="cpu",
    )
    masked_noise = (noise_3 * pad_mask_all.float()).reshape(3, TINY_CHUNK_SIZE, TINY_MAX_ACTION_DIM)
    clean_actions = actions_all.reshape(3, TINY_CHUNK_SIZE, TINY_MAX_ACTION_DIM)

    with torch.no_grad():
        for f_idx in range(3):
            ca_cache = policy.model._prefill_single([vis_all[f_idx]], tok_segs[f_idx].unsqueeze(0))
            policy.model.vlm_with_expert.gather_cross_attn_source(ca_cache, policy.model.ca_source_bucket)
            st_cond = policy.model._state_adaln_cond(
                [expert_state_all[0][f_idx]], [expert_state_all[1][f_idx]]
            )
            mods, dt = policy.model._step_modulations(cfg.num_inference_steps, st_cond)
            x_next, cur_k, cur_v = policy.model._expert_first_step(
                masked_noise[f_idx : f_idx + 1],
                ca_cache,
                reg_cache,
                mods[:1],
                dt,
                ACTION_DIM,
            )
            reg_cache.append_frame(cur_k, cur_v)
            vel_stream = (x_next[0] - masked_noise[f_idx]) / dt
            u_target = masked_noise[f_idx] - clean_actions[f_idx]
            mse_stream = (u_target[:, :ACTION_DIM] - vel_stream[:, :ACTION_DIM]).pow(2)
            torch.testing.assert_close(mse_stream, mse_orig[f_idx], atol=1e-5, rtol=1e-5)


def test_inference_queue_reset_drop_and_chunk_contracts(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    cfg = _make_tiny_reki_config(
        tiny_vlm_bundle, chunk_size=6, n_action_steps=4, history_k=3, fps=20.0, history_stride_s=0.2
    )
    policy = RekiPolicy(cfg)
    with torch.no_grad():
        for mod in policy.model.vlm_with_expert.action_expert.modules():
            if isinstance(mod, RegisterAdaRMSNorm) and mod.dense is not None:
                torch.nn.init.normal_(mod.dense.weight, std=0.1)

    spec = validate_local_chunk_policy(policy)
    assert spec.prediction_steps == 6 and spec.execution_steps == 4
    assert spec.current_observation_only is True and spec.retains_session_state is True

    # Dynamic RGB spatial resolution is accepted while mismatched state width is rejected.
    policy.validate_chunk_input_features(
        (
            FeatureSpec("observation.images.top", (128, 160, 3), "uint8", kind="rgb", semantics="rgb"),
            FeatureSpec("observation.images.wrist", (96, 96, 3), "uint8", kind="rgb", semantics="rgb"),
            FeatureSpec(OBS_STATE, (STATE_DIM,), "float32", kind="tensor", semantics="state"),
        )
    )
    with pytest.raises(ValueError, match="Tensor feature shape differs"):
        policy.validate_chunk_input_features(
            (
                FeatureSpec("observation.images.top", (128, 160, 3), "uint8", kind="rgb", semantics="rgb"),
                FeatureSpec("observation.images.wrist", (96, 96, 3), "uint8", kind="rgb", semantics="rgb"),
                FeatureSpec(OBS_STATE, (STATE_DIM + 1,), "float32", kind="tensor", semantics="state"),
            )
        )

    pre, post = make_pre_post_processors(policy.config, dataset_stats=_identity_stats())
    obs_batch = pre(_sample_raw_batch(batch_size=2, training=False, seed=41))
    noise = torch.randn(2, 6, TINY_MAX_ACTION_DIM, generator=torch.Generator().manual_seed(9))

    # Preserves training mode when predict_action_chunk is called mid-training.
    policy.train()
    chunk_0 = policy.predict_action_chunk(obs_batch, noise=noise)
    assert policy.training
    assert chunk_0.shape == (2, 6, ACTION_DIM)
    assert [c.n_frames for c in policy._register_caches] == [1, 1]

    chunk_1 = policy.predict_action_chunk(obs_batch, noise=noise)
    assert [c.n_frames for c in policy._register_caches] == [2, 2]
    assert not torch.allclose(chunk_0, chunk_1, atol=1e-6)

    # Reset restores episode depth 0 and reproduces chunk_0 bit-for-bit.
    policy.reset()
    assert [c.n_frames for c in policy._register_caches] == [0, 0]
    chunk_after_reset = policy.predict_action_chunk(obs_batch, noise=noise)
    torch.testing.assert_close(chunk_after_reset, chunk_0, rtol=0, atol=0)

    # select_action queue draining + drop_queued_actions contract.
    policy.reset()
    assert policy.count_queued_actions() == 0
    a0 = policy.select_action(obs_batch, noise=noise)
    assert a0.shape == (2, ACTION_DIM)
    assert policy.count_queued_actions() == 3
    torch.testing.assert_close(a0, chunk_0[:, 0], rtol=0, atol=0)

    policy.drop_queued_actions()
    assert policy.count_queued_actions() == 0
    assert [c.n_frames for c in policy._register_caches] == [0, 0]
    a_fresh = policy.select_action(obs_batch, noise=noise)
    torch.testing.assert_close(a_fresh, chunk_0[:, 0], rtol=0, atol=0)
    assert post(a_fresh).shape == (2, ACTION_DIM)


def test_dtype_separation_and_optional_cuda_bfloat16(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    bf16_policy = RekiPolicy(_make_tiny_reki_config(tiny_vlm_bundle, dtype=torch.bfloat16))
    assert bf16_policy.model.vlm_with_expert.vlm.dtype == torch.bfloat16
    assert next(bf16_policy.model.vlm_with_expert.action_expert.parameters()).dtype == torch.bfloat16
    for head in (
        bf16_policy.model.action_in_proj,
        bf16_policy.model.action_out_proj,
        bf16_policy.model.time_mlp_in,
        bf16_policy.model.time_mlp_out,
        bf16_policy.model.state_adaln_proj,
    ):
        assert head is not None
        assert all(p.dtype == torch.float32 for p in head.parameters())

    if torch.cuda.is_available():
        cuda_cfg = _make_tiny_reki_config(tiny_vlm_bundle, device="cuda", dtype=torch.bfloat16)
        cuda_policy = RekiPolicy(cuda_cfg)
        pre_cuda, _ = make_pre_post_processors(cuda_policy.config, dataset_stats=_identity_stats())
        train_b = pre_cuda(_sample_raw_batch(batch_size=2, history_k=2, seed=51))
        assert train_b[OBS_LANGUAGE_TOKENS].is_cuda
        loss, _ = cuda_policy.forward(train_b)
        loss.backward()
        assert torch.isfinite(loss)
        inf_b = pre_cuda(_sample_raw_batch(batch_size=1, training=False, seed=52))
        pred = cuda_policy.predict_action_chunk(inf_b)
        assert pred.is_cuda and pred.shape == (1, TINY_CHUNK_SIZE, ACTION_DIM) and torch.isfinite(pred).all()


def test_offline_checkpoint_roundtrip_sharded_multi_embodiment_and_legacy_hub(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    cfg = _make_tiny_reki_config(tiny_vlm_bundle)
    policy = RekiPolicy(cfg)
    pre, post = make_pre_post_processors(policy.config, dataset_stats=_identity_stats())

    raw_obs = _sample_raw_batch(batch_size=1, training=False, seed=61)
    noise = torch.randn(1, TINY_CHUNK_SIZE, TINY_MAX_ACTION_DIM, generator=torch.Generator().manual_seed(77))
    expected_chunk = policy.predict_action_chunk(pre(raw_obs), noise=noise)
    policy.reset()

    # 1. Standard save_pretrained -> offline reload with unreachable vlm_model_id.
    ckpt_dir = tmp_path / "saved_single"
    policy.save_pretrained(ckpt_dir)
    pre.save_pretrained(ckpt_dir)
    post.save_pretrained(ckpt_dir)

    saved_json = json.loads((ckpt_dir / "config.json").read_text())
    saved_json["vlm_model_id"] = "unreachable/qwen3_5"
    (ckpt_dir / "config.json").write_text(json.dumps(saved_json))

    reloaded = RekiPolicy.from_pretrained(ckpt_dir, strict=True)
    reloaded_pre, reloaded_post = make_pre_post_processors(reloaded.config, pretrained_path=ckpt_dir)
    vlm_reloaded = reloaded.model.vlm_with_expert.vlm
    assert (
        vlm_reloaded.model.language_model.embed_tokens.weight.data_ptr()
        == vlm_reloaded.lm_head.weight.data_ptr()
    )
    for key, val in policy.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], val, rtol=0, atol=0)
    actual_chunk = reloaded.predict_action_chunk(reloaded_pre(raw_obs), noise=noise)
    torch.testing.assert_close(actual_chunk, expected_chunk, rtol=0, atol=0)
    assert reloaded_post(actual_chunk).shape == (1, TINY_CHUNK_SIZE, ACTION_DIM)

    # 2. Sharded checkpoint + multi-embodiment base checkpoint skipping unused banks & adding a new 6D bank.
    sharded_dir = tmp_path / "saved_sharded"
    policy.save_pretrained(sharded_dir)
    (sharded_dir / "model.safetensors").unlink()
    multi_state = dict(policy.state_dict())
    # Omit tied embed_tokens.weight just like `kyutai/reki-2b` and add an unused `aloha` (14D) bank.
    multi_state.pop("model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight", None)
    multi_state["model.vlm_with_expert.state_mlps.aloha.0.weight"] = torch.randn(TINY_EXPERT_HIDDEN, 14)
    multi_state["model.vlm_with_expert.state_mlps.aloha.0.bias"] = torch.zeros(TINY_EXPERT_HIDDEN)
    save_torch_state_dict(multi_state, sharded_dir, max_shard_size="128KB")
    assert (sharded_dir / "model.safetensors.index.json").is_file()

    sharded_franka = RekiPolicy.from_pretrained(sharded_dir)
    assert list(sharded_franka.model.vlm_with_expert.state_mlps.keys()) == ["franka"]
    sharded_franka.reset()
    torch.testing.assert_close(
        sharded_franka.predict_action_chunk(reloaded_pre(raw_obs), noise=noise),
        expected_chunk,
        rtol=0,
        atol=0,
    )

    # Fine-tuning base checkpoint on a brand-new 6D robot (`so101_6d`) initializes a fresh state MLP cleanly.
    so101_cfg = _make_tiny_reki_config(tiny_vlm_bundle, robot_type="so101", state_dim=6, action_dim=6)
    so101_policy = RekiPolicy.from_pretrained(sharded_dir, config=so101_cfg, strict=False)
    assert list(so101_policy.model.vlm_with_expert.state_mlps.keys()) == ["so101_6d"]
    assert so101_policy.model.vlm_with_expert.state_mlps["so101_6d"][0].in_features == 6

    # 3. Base checkpoint fine-tuning (no `policy_preprocessor.json`) & strict missing-stats validation.
    with pytest.raises(ValueError, match="has no saved `policy_preprocessor.json`"):
        make_pre_post_processors(so101_policy.config, pretrained_path=sharded_dir)

    ft_pre, ft_post = make_pre_post_processors(
        so101_policy.config,
        pretrained_path=sharded_dir,
        dataset_stats=_identity_stats(state_dim=6, action_dim=6),
    )
    raw_so101_obs = _sample_raw_batch(batch_size=1, state_dim=6, action_dim=6, training=False, seed=88)
    act_step = ft_post(so101_policy.select_action(ft_pre(raw_so101_obs), noise=noise))
    assert act_step.shape == (1, 6) and torch.isfinite(act_step).all()

    # Missing quantile keys (`q01` / `q99`) must fail loudly rather than silently skipping normalization.
    bad_stats = {
        OBS_STATE: {"mean": torch.zeros(6), "std": torch.ones(6)},
        ACTION: {"q01": -torch.ones(6), "q99": torch.ones(6)},
    }
    with pytest.raises(ValueError, match="QUANTILES normalization requires"):
        make_pre_post_processors(so101_policy.config, dataset_stats=bad_stats)


@pytest.mark.skipif(not _peft_available, reason="peft is not installed")
def test_default_peft_lora_targets(tiny_vlm_bundle: tuple[Path, dict[str, Any]]) -> None:
    from peft import LoraConfig, get_peft_model

    policy = RekiPolicy(_make_tiny_reki_config(tiny_vlm_bundle))
    targets = policy._get_default_peft_targets()
    assert "state_mlps" not in targets["modules_to_save"]
    assert "state_mlps.franka" in targets["modules_to_save"]
    peft_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=targets["target_modules"],
        modules_to_save=targets["modules_to_save"],
    )
    wrapped = get_peft_model(policy, peft_cfg)
    trainable_names = [n for n, p in wrapped.named_parameters() if p.requires_grad]
    assert any("lora_" in n for n in trainable_names)
    assert any("action_expert" in n for n in trainable_names)
    assert any("state_mlps.franka" in n for n in trainable_names)
    assert any("action_out_proj" in n for n in trainable_names)

    # Verify forward + backward + inference actually execute through PEFT wrappers.
    pre, _ = make_pre_post_processors(policy.config, dataset_stats=_identity_stats())
    train_batch = pre(_sample_raw_batch(batch_size=2, history_k=2, seed=71))
    loss, _ = wrapped.forward(train_batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in wrapped.named_parameters()
        if p.requires_grad and ("lora_" in n or "action_expert" in n)
    )

    # Also verify `state_encoding='none'` omits `state_mlps.*` and `state_adaln_proj`.
    no_state_policy = RekiPolicy(_make_tiny_reki_config(tiny_vlm_bundle, state_encoding="none"))
    no_state_targets = no_state_policy._get_default_peft_targets()
    assert not any(m.startswith("state_mlps") for m in no_state_targets["modules_to_save"])
    assert "state_adaln_proj" not in no_state_targets["modules_to_save"]
    get_peft_model(
        no_state_policy,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=no_state_targets["target_modules"],
            modules_to_save=no_state_targets["modules_to_save"],
        ),
    )


def test_fsdp2_fully_shard_forward_backward_and_inference(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    """FSDP2 `fully_shard` over `RekiPolicy._fsdp_wrap_modules` runs train (with checkpointing) and inference."""
    import socket

    import torch.distributed as dist
    from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method
    from torch.distributed.tensor import DTensor

    if dist.is_initialized():
        pytest.skip("torch.distributed already initialized")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
    )
    try:
        cfg = _make_tiny_reki_config(tiny_vlm_bundle, gradient_checkpointing=True)
        policy = RekiPolicy(cfg)
        pre, _ = make_pre_post_processors(policy.config, dataset_stats=_identity_stats())

        wrap_names = set(policy._fsdp_wrap_modules)
        wrapped_counts = dict.fromkeys(wrap_names, 0)
        for module in list(policy.modules()):
            cls_name = type(module).__name__
            if module is not policy and cls_name in wrap_names:
                fully_shard(module)
                wrapped_counts[cls_name] += 1
        fully_shard(policy)
        for method_name in policy._fsdp_forward_methods:
            register_fsdp_forward_method(policy, method_name)

        assert all(count > 0 for count in wrapped_counts.values()), wrapped_counts
        assert wrapped_counts["ActionExpertLayer"] == TINY_EXPERT_LAYERS
        assert isinstance(policy.model.vlm_with_expert.expert_layer(0).self_attn.q_proj.weight, DTensor)

        train_batch = pre(_sample_raw_batch(batch_size=2, history_k=2, seed=91))
        loss, _ = policy(train_batch)
        loss.backward()
        assert torch.isfinite(loss)
        assert policy.model.vlm_with_expert.expert_layer(0).self_attn.q_proj.weight.grad is not None

        obs_batch = pre(_sample_raw_batch(batch_size=1, training=False, seed=92))
        chunk = policy.predict_action_chunk(obs_batch)
        assert chunk.shape == (1, TINY_CHUNK_SIZE, ACTION_DIM) and torch.isfinite(chunk).all()
    finally:
        dist.destroy_process_group()


def test_runtime_dataset_meta_and_policy_init_resolution(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    """`RekiPolicy` and `make_reki_pre_post_processors` resolve fps (`history_k=1`) & `robot_type`, and reject fps mismatch (`history_k>1`)."""
    from types import SimpleNamespace

    cfg = _make_tiny_reki_config(
        tiny_vlm_bundle,
        history_k=1,
        fps=None,
        robot_type="unknown",
        embodiment=None,
        state_mlp_embodiments={"franka": 8, "ur5e": 7},
    )
    fake_meta = SimpleNamespace(fps=15.0, robot_type="franka", root=None, episodes=None)
    cfg._runtime_dataset_meta = fake_meta  # type: ignore[attr-defined]

    policy = RekiPolicy(cfg)
    assert policy.config.fps == 15.0
    assert policy.config.robot_type == "franka"
    assert policy._active_embodiment == "franka"

    pre, _ = make_reki_pre_post_processors(cfg, dataset_stats=_identity_stats())
    reki_steps = [s for s in pre.steps if isinstance(s, RekiPreprocessorStep)]
    assert len(reki_steps) == 1 and reki_steps[0].fps == 15.0 and reki_steps[0].robot_type == "franka"

    cfg_mismatch = _make_tiny_reki_config(tiny_vlm_bundle, history_k=3, fps=20.0)
    with pytest.raises(ValueError, match="does not match dataset fps"):
        RekiPolicy(cfg_mismatch, dataset_meta=fake_meta)


def test_relative_actions_incompatible_config_rejected(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    """`use_relative_actions=True` raises cleanly with `history_k > 1`, `state_slice`, or Euler blocks."""
    with pytest.raises(ValueError, match="use_relative_actions=True"):
        _make_tiny_reki_config(tiny_vlm_bundle, history_k=3, use_relative_actions=True)
    with pytest.raises(ValueError, match="use_relative_actions=True"):
        _make_tiny_reki_config(tiny_vlm_bundle, history_k=1, state_slice=[0, 1, 2], use_relative_actions=True)


def test_all_padded_chunk_in_window_and_dtype_cast_and_unpack(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    """All-padded chunks inside `k_eff > 1`, `.to(float32)`, and Tensor `reki_seq_lens` unpacking work."""
    cfg = _make_tiny_reki_config(
        tiny_vlm_bundle, history_k=3, chunk_size=4, n_action_steps=4, fps=20.0, history_stride_s=0.2
    )
    policy = RekiPolicy(cfg)
    policy.to(torch.float32)
    pre, _ = make_reki_pre_post_processors(cfg, dataset_stats=_identity_stats())

    raw = _sample_raw_batch(batch_size=1, state_dim=8, action_dim=7, training=True, history_k=3, chunk_size=4)
    # Mark the middle chunk completely padded while keeping surrounding chunks valid.
    pad = torch.zeros((1, 12), dtype=torch.bool)
    pad[0, 4:8] = True
    raw["action_is_pad"] = pad
    batch = pre(raw)
    loss, loss_dict = policy.forward(batch)
    assert torch.isfinite(loss) and loss_dict["flow_loss"] >= 0.0

    # `_unpack_vision_inputs` with pre-built `vision_inputs` + multi-element Tensor `reki_seq_lens`.
    vis_in, seq_lens = RekiPolicy._unpack_vision_inputs(
        {"vision_inputs": [{}], "reki_seq_lens": torch.tensor([5, 6], dtype=torch.int32)}
    )
    assert vis_in == [{}] and seq_lens.tolist() == [5, 6]


def test_batch_size_gt1_register_cache_isolation(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]],
) -> None:
    """`predict_action_chunk` with `batch_size=2` maintains independent `RegisterCache` entries."""
    cfg = _make_tiny_reki_config(
        tiny_vlm_bundle, history_k=3, chunk_size=4, n_action_steps=4, fps=20.0, history_stride_s=0.2
    )
    policy = RekiPolicy(cfg)
    policy.eval()
    pre, _ = make_reki_pre_post_processors(cfg, dataset_stats=_identity_stats())

    raw_b2 = _sample_raw_batch(batch_size=2, state_dim=8, action_dim=7, training=False, seed=11)
    noise = torch.zeros((2, 4, cfg.max_action_dim), dtype=torch.float32)
    out0 = policy.predict_action_chunk(pre(raw_b2), noise=noise)
    out1 = policy.predict_action_chunk(pre(raw_b2), noise=noise)
    assert out0.shape == (2, 4, 7) and out1.shape == (2, 4, 7)
    assert len(policy._register_caches) == 2
    assert all(c.n_frames == 2 for c in policy._register_caches)
    assert torch.isfinite(out1).all()


def test_fresh_policy_from_saved_config_loads_pretrained_vlm_not_random(
    tiny_vlm_bundle: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    """`RekiPolicy` neither leaks `vlm_config` onto `self.config` nor falls back to random VLM init when `vlm_config` is set."""
    from transformers import AutoModelForImageTextToText

    from lerobot.configs.policies import PreTrainedConfig

    vlm_dir, vlm_cfg_dict = tiny_vlm_bundle
    pretrained_vlm_dir = tmp_path / "pretrained_tiny_qwen"
    torch.manual_seed(999)
    base_vlm = AutoModelForImageTextToText.from_config(Qwen3_5Config.from_dict(vlm_cfg_dict))
    with torch.no_grad():
        base_vlm.get_input_embeddings().weight.fill_(0.42)
    base_vlm.save_pretrained(pretrained_vlm_dir)

    cfg1 = _make_tiny_reki_config(
        tiny_vlm_bundle,
        vlm_model_id=str(pretrained_vlm_dir),
        vlm_config=None,
        load_vlm_weights=True,
    )
    policy1 = RekiPolicy(cfg1)
    assert policy1.config.vlm_config is None
    torch.testing.assert_close(
        policy1.model.vlm_with_expert.vlm.get_input_embeddings().weight,
        torch.full_like(policy1.model.vlm_with_expert.vlm.get_input_embeddings().weight, 0.42),
    )

    # Saving embeds `vlm_config` into the checkpoint's `config.json` without mutating `policy1.config` (`train_config.json`).
    ckpt_dir = tmp_path / "saved_ckpt"
    policy1.save_pretrained(ckpt_dir)
    assert policy1.config.vlm_config is None
    assert json.loads((ckpt_dir / "config.json").read_text())["vlm_config"] is not None

    # Starting a brand-new `RekiPolicy` from a saved config that already has `vlm_config` populated
    # still loads the pretrained VLM weights rather than falling into random `from_config` init.
    torch.manual_seed(12345)
    saved_cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
    assert isinstance(saved_cfg, RekiConfig)
    assert saved_cfg.vlm_config is not None
    assert saved_cfg.load_vlm_weights is True
    policy2 = RekiPolicy(saved_cfg)
    for k, v1 in policy1.model.vlm_with_expert.vlm.state_dict().items():
        torch.testing.assert_close(policy2.model.vlm_with_expert.vlm.state_dict()[k], v1, rtol=0, atol=0)


def test_pin_overhead_camera_defaults_to_true(tiny_vlm_bundle: tuple[Path, dict[str, Any]]) -> None:
    assert RekiConfig(fps=10.0).pin_overhead_camera is True

    cfg = _make_tiny_reki_config(
        tiny_vlm_bundle,
        camera_dropout_prob=1.0,
        shuffle_cameras=False,
    )
    assert cfg.pin_overhead_camera is True
    pre, _ = make_reki_pre_post_processors(cfg, dataset_stats=_identity_stats())
    reki_step = next(s for s in pre.steps if isinstance(s, RekiPreprocessorStep))
    assert reki_step.pin_overhead_camera is True

    # Even with `camera_dropout_prob=1.0`, the overhead camera is always kept while wrist is dropped.
    keys, roles, _ = reki_step._select_group_cameras(is_training=True)
    assert keys == ["observation.images.top"]
    assert roles == ["overhead"]

    # When `pin_overhead_camera=False` (LIBERO override), overhead is subject to dropout like other cameras.
    reki_step.pin_overhead_camera = False
    reki_step.camera_dropout_prob = 0.5
    seen_without_overhead = any(
        "observation.images.top" not in reki_step._select_group_cameras(is_training=True)[0]
        for _ in range(100)
    )
    assert seen_without_overhead
