# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from lerobot.policies.motubrain2.swiglu import inference_swiglu
from lerobot.policies.motubrain2.transformer import Motubrain2Transformer, _residual, _rope, _rotate


def architecture(**overrides):
    return {
        "hidden_size": 32,
        "num_attention_heads": 1,
        "hidden_size_per_attention_head": 32,
        "ffn_hidden_size": 48,
        "num_layers": 2,
        "v_in_channels": 4,
        "text_dim": 8,
        "caption_length": 8,
        "action_dim": 7,
        "action_mask_concat": True,
        "view_embed_names": ["fixed", "wrist"],
        "action_conditions": {"geometry": {"feature_dim": 6, "layers": [1, 2]}},
        "bridge_layer_range": [1, 2],
        "v2a": True,
        **overrides,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Deployment uses CUDA BF16 autocast")
def test_embedding_residual_matches_deployment_rmsnorm():
    norm = Motubrain2Transformer(architecture()).action_input[1].to(device="cuda", dtype=torch.bfloat16)
    values = torch.arange(64, device="cuda", dtype=torch.bfloat16).reshape(2, 32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = torch.nn.RMSNorm.forward(norm, values)
        torch.testing.assert_close(norm.eval()(values), expected)
        torch.testing.assert_close(norm.train()(values), expected.to(values.dtype))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))],
)
def test_inference_swiglu_rounds_after_multiplication(device):
    # Rounding SiLU(1) first would give 188/256 after multiplying by 129/128.
    packed = torch.tensor([[1, 129 / 128]], dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        result = inference_swiglu(packed)
    torch.testing.assert_close(result, torch.full_like(result, 189 / 256), rtol=0, atol=0)


def test_rotary_split_halves_interpolation_and_unrotated_channels():
    angles = _rope((torch.tensor([[0, 1]]),), [{"dim_range": [2, 6], "base": 16, "interpolate_factor": 2}], 8)
    y = _rotate(torch.arange(8, dtype=torch.float32).expand(1, 1, 2, 8), angles)
    expected = torch.arange(8, dtype=torch.float32)
    for left, right, angle in ((2, 4, 0.5), (3, 5, 0.125)):
        expected[left] = left * math.cos(angle) - right * math.sin(angle)
        expected[right] = left * math.sin(angle) + right * math.cos(angle)
    torch.testing.assert_close(y[0, 0, 0], torch.arange(8, dtype=torch.float32))
    torch.testing.assert_close(y[0, 0, 1], expected)


def test_motubrain2_checkpoint_keys_load_on_meta():
    config = architecture()
    state = Motubrain2Transformer(config).state_dict()
    assert state["video_input.0.weight"].shape == (32, 4)
    assert state["action_input.0.weight"].shape == (32, 14)
    assert state["null_text"].shape == (8, 8)
    assert state["blocks.0.streams.1.modulation.1.weight"].shape == (128, 32)
    assert state["blocks.0.features.kv.weight"].shape == (64, 32)
    assert state["blocks.0.streams.2.up.weight"].shape == (96, 32)
    assert "blocks.1.streams.2.up.weight" not in state
    assert "blocks.1.streams.2.projection.weight" not in state
    assert state["action_output.output.weight"].shape == (7, 32)
    with torch.device("meta"):
        restored = Motubrain2Transformer(config)
    restored.load_state_dict(state, strict=True, assign=True)
    assert all(v.device.type == "cpu" for v in restored.state_dict().values())


def test_residual_gates_normalize_attention_and_mlp_outputs():
    x = torch.tensor([[[2.0, -1.0]]])
    delta = torch.tensor([[[0.75, 3.0]]])
    zero = torch.zeros_like(x)
    gate = torch.tensor([[[0.8, -0.4]]])
    unit = delta / (delta.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    result = _residual(x, delta, (zero, gate, zero, -gate / 2), lambda _: 2 * delta)
    # The MLP output has a different scale; its own RMS denominator matters.
    mlp_out = 2 * delta
    mlp_unit = mlp_out / (mlp_out.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    expected = x + unit * gate.tanh() - mlp_unit * (gate / 2).tanh()
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("v2a,with_geometry", [(True, True), (False, False)])
def test_caption_padding_and_dense_batch_match_trimmed_examples(v2a, with_geometry):
    torch.manual_seed(7)
    config = architecture(v2a=v2a)
    if not with_geometry:
        config["action_conditions"] = {}
    model = Motubrain2Transformer(config).eval()
    # The AdaLN gates and output head are zero-initialized. Nonzero weights exercise all streams.
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.14)
    video = torch.randn(2, 2, 3, 1, 2, 4)
    action = torch.randn(2, 4, 14)
    caption = torch.randn(2, 4, 8)
    caption_mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    tv = torch.tensor([0.3, 0.7])
    ta = torch.tensor([[0.1] * 4, [0.0, 0.0, 0.8, 0.8]])
    geometry = {layer: torch.randn(2, 3, 6) for layer in (1, 2)}
    conditions = {"geometry": geometry} if with_geometry else {}
    ids = torch.tensor([[0, 1], [1, 0]])
    pv, pa = model(
        video, action, caption, tv, ta, caption_mask=caption_mask, view_ids=ids, action_conditions=conditions
    )
    for i, length in enumerate((4, 2)):
        subset = (
            {"geometry": {layer: features[i : i + 1] for layer, features in geometry.items()}}
            if with_geometry
            else {}
        )
        v, a = model(
            video[i : i + 1],
            action[i : i + 1],
            caption[i : i + 1, :length],
            tv[i : i + 1],
            ta[i : i + 1],
            view_ids=ids[i],
            action_conditions=subset,
        )
        torch.testing.assert_close(pv[i : i + 1], v)
        torch.testing.assert_close(pa[i : i + 1], a)
    (pv.square().mean() + pa.square().mean()).backward()
    assert model.blocks[0].streams[1].qkv.weight.grad.abs().sum() > 0
    if with_geometry:
        assert model.blocks[1].features.input.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["per_view", "hw_offset"])
def test_camera_rotary_coordinates(mode):
    model = Motubrain2Transformer(architecture(multiview_rope_mode=mode))
    video = torch.empty(1, 2, 1, 2, 2, 4)
    cos, sin, _ = model._video_rope(video, None)
    assert torch.allclose(cos[0, 0, 0], cos[0, 0, 4]) == (mode == "per_view")
    assert torch.allclose(sin[0, 0, 0], sin[0, 0, 4]) == (mode == "per_view")


def test_reject_unknown_model_or_rope_options():
    with pytest.raises(ValueError, match="Unsupported Motubrain 2.0 architecture"):
        Motubrain2Transformer(architecture(type="different_model"))
    with pytest.raises(ValueError, match="Unsupported rotary axis"):
        Motubrain2Transformer(
            architecture(audio_rope_axes=[{"dim_range": [0, 16], "base": 256, "pairs": [0, 4]}])
        )


def test_frame_conditioning_uses_camera_frames_and_zero_text_time():
    from lerobot.policies.motubrain2.training import _frame_layout

    clips = [torch.empty(2, 1, 1, 2, 4), torch.empty(2, 1, 1, 1, 4)]
    ids, observed = _frame_layout(clips, 1)
    assert ids.tolist() == [0, 0, 1, 1, 2, 3]
    assert observed.tolist() == [True, False, True, False]
    model = Motubrain2Transformer(architecture(zero_condition_time=True, action_conditions={})).eval()
    times = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 0.5, 0.0, 0.5]])
    actions = torch.tensor([0.25, 0.75])
    embeddings = []
    for stream in model.blocks[0].streams:
        stream.modulation.register_forward_pre_hook(lambda _, args: embeddings.append(args[0]))
    with torch.no_grad():
        model(
            torch.randn(2, 6, 4),
            torch.randn(2, 3, 14),
            torch.randn(2, 4, 8),
            times,
            actions,
            video_positions=torch.zeros(6, 3, dtype=torch.long),
            video_frame_ids=ids,
            view_ids=torch.tensor([0, 0, 0, 0, 1, 1]),
        )
        tv, ta, tc = embeddings
        torch.testing.assert_close(tv, model._embed_time(times.flatten()).reshape(2, 4, -1))
        torch.testing.assert_close(ta, model._embed_time(actions.repeat_interleave(3)).reshape(2, 3, -1))
        torch.testing.assert_close(tc, model._embed_time(torch.zeros(2))[:, None])


def test_reglu_preserves_checkpoint_gates():
    stream = Motubrain2Transformer(architecture(ffn_activation="reglu")).blocks[0].streams[0]
    stream.up = stream.down = torch.nn.Identity()
    packed = torch.tensor([[-1.0, 0.0, 0.5, -3.0, -4.0, -2.0]])
    expected = torch.tensor([[0.0, 0.0, -1.0]])
    assert torch.equal(stream.mlp(packed).view(torch.uint8), expected.view(torch.uint8))
