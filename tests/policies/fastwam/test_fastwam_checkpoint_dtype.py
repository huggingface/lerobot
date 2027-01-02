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

"""Public checkpoint and dtype regression tests with small offline components."""

import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.factory import make_policy
from lerobot.policies.fastwam import modeling_fastwam
from lerobot.policies.fastwam.configuration_fastwam import FastWAMConfig
from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy
from lerobot.policies.fastwam.wan import LiteKVFusion

DOT_FLAGS = {
    "action_expert_layers": 1,
    "lite_kv_fusion": True,
    "retracted_1d_rope": True,
    "world_model_only_conditioning": True,
}


class ShapeVAE(nn.Module):
    z_dim = 4
    upsampling_factor = 2
    temporal_downsample_factor = 4

    def encode(self, video, **kwargs):
        if isinstance(video, list):
            return [item.new_zeros(4, 1, item.shape[-2] // 2, item.shape[-1] // 2) for item in video]
        b, _, t, h, w = video.shape
        return video.new_zeros(b, 4, (t - 1) // 4 + 1, h // 2, w // 2)

    def decode(self, latents, **kwargs):
        pixels = latents[:, :3].float().tanh()
        pixels = torch.cat([pixels[:, :, :1], pixels[:, :, 1:].repeat_interleave(4, dim=2)], dim=2)
        return pixels.repeat_interleave(2, dim=3).repeat_interleave(2, dim=4)


def tiny_config(**overrides) -> FastWAMConfig:
    common = {
        "hidden_dim": 12,
        "ffn_dim": 16,
        "freq_dim": 8,
        "text_dim": 8,
        "num_heads": 2,
        "attn_head_dim": 6,
        "num_layers": 3,
        "eps": 1e-6,
    }
    fields = {
        "action_dim": 3,
        "proprio_dim": 2,
        "action_horizon": 8,
        "n_action_steps": 8,
        "num_video_frames": 5,
        "action_video_freq_ratio": 1,
        "image_size": (16, 32),
        "context_len": 4,
        "base_model_id": None,
        "load_text_encoder": False,
        "device": "cpu",
        "fp32_attention": False,
        "num_inference_steps": 2,
        "video_dit_config": dict(
            common,
            patch_size=[1, 2, 2],
            in_dim=4,
            out_dim=4,
            seperated_timestep=True,
            action_conditioned=False,
            video_attention_mask_mode="first_frame_causal",
        ),
        "action_dit_config": dict(common, action_dim=3),
    }
    fields.update(overrides)
    fields["action_dit_config"]["action_dim"] = fields["action_dim"]
    return FastWAMConfig(**fields)


@pytest.fixture
def offline_components(monkeypatch):
    monkeypatch.setattr(modeling_fastwam, "load_pretrained_wan_vae", lambda **kw: ShapeVAE())
    monkeypatch.setattr(modeling_fastwam, "build_wan_tokenizer", lambda **kw: None)


def training_batch():
    return {
        "observation.images.image": torch.rand(1, 3, 16, 32),
        "observation.state": torch.rand(1, 2),
        "context": torch.randn(1, 4, 8),
        "context_mask": torch.ones(1, 4, dtype=torch.bool),
        "action": torch.randn(1, 32, 3),
    }


@pytest.mark.parametrize("flags", [{}, DOT_FLAGS], ids=["default", "fasterwam"])
def test_compiled_action_inference_matches_eager(offline_components, monkeypatch, flags):
    compile_fn, full_graph = torch.compile, {}

    def run_eagerly(module, example_inputs):
        # compile_action_infer uses fullgraph=True, which PyTorch 2.11 refuses when a size comes from a tensor.
        assert not module.graph.find_nodes(op="call_method", target="item")
        return module.forward

    def compile_eagerly(fn, *, fullgraph, **kwargs):
        full_graph[fn.__name__] = fullgraph
        return compile_fn(fn, backend=run_eagerly, fullgraph=fullgraph)

    monkeypatch.setattr(torch, "compile", compile_eagerly)
    torch.manual_seed(1234)
    policy = FastWAMPolicy(tiny_config(dtype=torch.float32, compile_action_infer=True, **flags)).eval()
    batch, noise = training_batch(), torch.randn(1, 8, 3)
    with torch.no_grad():
        compiled = policy.predict_action_chunk(batch, noise=noise)
        policy.config.compile_action_infer = False
        eager = policy.predict_action_chunk(batch, noise=noise)
    assert full_graph == {"prefill_video_cache": True, "_predict_action_noise_with_cache": True}
    torch.testing.assert_close(compiled, eager)


def test_compiled_policy_does_not_compile_its_action_inference(offline_components):
    policy = FastWAMPolicy(tiny_config(dtype=torch.float32, compile_action_infer=True)).eval()
    # As `lerobot-rollout --use_torch_compile=true`: with compiled functions set, the next call would compile again.
    torch.compile(policy.predict_action_chunk, backend="eager")(training_batch(), noise=torch.randn(1, 8, 3))
    assert not hasattr(policy.model, "_compiled_action_denoiser")


@pytest.mark.filterwarnings("error:.*assigned during export")  # an export leaves the text cache alone
@pytest.mark.parametrize(
    "flags,text", [({}, "task"), (DOT_FLAGS, "context")], ids=["default-task", "fasterwam-context"]
)
def test_exported_policy_takes_noise_as_an_input_and_matches_eager(offline_components, flags, text):
    torch.manual_seed(1234)
    policy = FastWAMPolicy(tiny_config(dtype=torch.float32, **flags)).eval()
    batch = training_batch()
    del batch["action"]
    # The task has one token. The encoder also returns values for the padding, which the context has as zeros.
    encoded, mask = batch["context"].clone(), torch.tensor([[1, 0, 0, 0]])
    batch["context"][:, 1:] = 0
    policy.model.tokenizer = lambda prompt, **kwargs: (mask, mask)
    policy.model.text_encoder = lambda ids, mask: encoded

    class Predict(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = policy

        def forward(self, batch, noise):
            return self.policy.predict_action_chunk(batch, noise=noise)

    noise = torch.randn(1, 8, 3)
    expected = policy.predict_action_chunk(batch, noise=noise)
    if text == "task":
        del batch["context"], batch["context_mask"]
        batch["task"] = "pick up the cube"
    model = Predict()
    program = torch.export.export(model, (batch, noise), strict=False)
    assert not program.range_constraints  # no size depends on a tensor
    torch.testing.assert_close(program.module()(batch, noise), expected)
    other = torch.randn(1, 8, 3)
    eager_other = model(batch, other)
    assert not torch.equal(eager_other, expected)
    torch.testing.assert_close(program.module()(batch, other), eager_other)


def test_an_export_gets_no_inference_tensor_from_the_text_cache(offline_components, monkeypatch):
    policy = FastWAMPolicy(tiny_config(dtype=torch.float32))
    policy.model.tokenizer = lambda prompt, **kwargs: (torch.ones(1, 4, dtype=torch.long),) * 2
    policy.model.text_encoder = lambda ids, mask: torch.randn(1, 4, 8)
    with torch.inference_mode():  # as in lerobot-eval, which fills the text cache
        policy._encode_prompt_cached("pick up the cube")
    monkeypatch.setattr(torch.compiler, "is_exporting", lambda: True)
    context, _ = policy._encode_prompt_cached("pick up the cube")
    assert not context.is_inference()


@pytest.mark.parametrize("flags", [{}, DOT_FLAGS], ids=["default", "fasterwam"])
@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.float32),
        ("cpu", torch.bfloat16),
        pytest.param(
            "cuda",
            torch.bfloat16,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA dtype coverage requires CUDA"
            ),
        ),
    ],
)
def test_public_dtype_train_infer_and_checkpoint(offline_components, tmp_path, flags, device, dtype):
    torch.manual_seed(1234)
    policy = FastWAMPolicy(tiny_config(dtype=dtype, device=device, **flags))
    batch = training_batch()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        # Two samples, because the grid sizes need one entry per sample.
        loss, _ = policy({key: torch.cat([value, value]) for key, value in batch.items()})
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert any(grad.abs().sum() > 0 for grad in grads)
    assert {p.dtype for p in policy.model.mot.parameters()} == {dtype}
    if flags:
        assert policy.model.mot.lite_kv_fusion.logits.grad.abs().sum() > 0
        for projection in ("k", "v"):
            weight = getattr(policy.model.mot.layers[0].blocks["video"].self_attn, projection).weight
            assert weight.grad.abs().sum() > 0
        assert policy.model.action_expert.text_embedding is None
        assert not any(
            "cross_attn" in key for key in policy.model.mot.layers[0].blocks["action"].state_dict()
        )
    else:
        assert policy.model.mot.lite_kv_fusion is None
        assert policy.model.action_expert.text_embedding is not None
    noise = torch.randn(1, 8, 3)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        policy.eval()
        action = policy.predict_action_chunk(batch, noise=noise)
        policy.save_pretrained(tmp_path)
        loaded = FastWAMPolicy.from_pretrained(tmp_path, strict=True)
        reloaded_action = loaded.predict_action_chunk(batch, noise=noise)
    assert action.shape == (1, 8, 3)
    assert torch.isfinite(action).all()
    torch.testing.assert_close(reloaded_action, action, rtol=0, atol=0)
    assert loaded.config.dtype == dtype


def test_cli_backbone_conversion_loads_weights_and_trains(offline_components, tmp_path, monkeypatch):
    torch.manual_seed(7)
    original = FastWAMPolicy(tiny_config(dtype=torch.float32))
    original.save_pretrained(tmp_path / "backbone")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-train",
            f"--policy.path={tmp_path / 'backbone'}",
            "--policy.action_expert_layers=1",
            "--policy.lite_kv_fusion=true",
            "--policy.retracted_1d_rope=true",
            "--policy.world_model_only_conditioning=true",
            "--policy.push_to_hub=false",
            "--dataset.repo_id=local/fixture",
        ],
    )

    @parser.wrap()
    def parse_config(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
        cfg.validate()
        return cfg

    cfg = parse_config()
    with pytest.raises(ValueError, match="checkpoint.*architecture"):
        FastWAMPolicy.from_pretrained(tmp_path / "backbone", config=cfg.policy, strict=True)
    changed_backbone = deepcopy(cfg.policy)
    changed_backbone.video_dit_config["num_layers"] = 2
    with pytest.raises(ValueError, match="checkpoint.*architecture"):
        FastWAMPolicy.from_pretrained(tmp_path / "backbone", config=changed_backbone)
    meta = SimpleNamespace(
        features={
            "observation.images.image": {
                "dtype": "image",
                "shape": (3, 16, 32),
                "names": ["channels", "height", "width"],
            },
            "observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
            "action": {"dtype": "float32", "shape": (3,), "names": ["a", "b", "c"]},
        },
        stats={},
    )
    policy = make_policy(cfg.policy, ds_meta=meta)
    original_state = original.state_dict()
    for key, value in policy.state_dict().items():
        if key != "model.mot.lite_kv_fusion.logits":
            torch.testing.assert_close(value, original_state[key], rtol=0, atol=0)
    fusion = policy.model.mot.lite_kv_fusion
    assert torch.count_nonzero(fusion.logits) == 0
    policy.train()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=0.01)
    loss, _ = policy(training_batch())
    loss.backward()
    assert torch.isfinite(loss)
    assert fusion.logits.grad is not None and fusion.logits.grad.abs().sum() > 0
    optimizer.step()
    assert torch.count_nonzero(fusion.logits) > 0
    policy.save_pretrained(tmp_path / "converted")
    loaded = FastWAMPolicy.from_pretrained(tmp_path / "converted", strict=True)
    torch.testing.assert_close(loaded.state_dict(), policy.state_dict(), rtol=0, atol=0)
    incompatible = deepcopy(policy.config)
    incompatible.retracted_1d_rope = False
    with pytest.raises(ValueError, match="checkpoint.*architecture"):
        FastWAMPolicy.from_pretrained(tmp_path / "converted", config=incompatible)
    # An embodiment change must still keep the compatible backbone weights.
    embodiment = tiny_config(dtype=policy.config.dtype, action_dim=2, proprio_dim=3, **DOT_FLAGS)
    adapted = FastWAMPolicy.from_pretrained(tmp_path / "converted", config=embodiment)
    assert adapted.config.action_dim == 2 and adapted.config.proprio_dim == 3
    torch.testing.assert_close(
        adapted.model.video_expert.time_embedding[0].weight,
        policy.model.video_expert.time_embedding[0].weight,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fusion_uses_float32_softmax_with_policy_dtype_storage(dtype):
    fusion = LiteKVFusion(1, 2, 3).to(dtype=dtype)
    with torch.no_grad():
        fusion.logits.copy_(torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]]))
    expected = torch.softmax(fusion.logits[0].float(), dim=-1)
    assert fusion.logits.dtype == dtype
    assert fusion.mixing_weights(0).dtype == torch.float32
    torch.testing.assert_close(fusion.mixing_weights(0), expected, rtol=0, atol=0)
    cache = [
        {key: torch.randn(1, 2, 12, dtype=dtype, requires_grad=True) for key in ("k", "v")} for _ in range(3)
    ]
    k, v = fusion(cache, 0)
    assert k.dtype == v.dtype == dtype
    (k.float().square().mean() + v.float().square().mean()).backward()
    assert torch.isfinite(fusion.logits.grad).all() and fusion.logits.grad.abs().sum() > 0
    assert all(torch.isfinite(entry[key].grad).all() for entry in cache for key in ("k", "v"))


@pytest.mark.parametrize("variant", ["default", "fasterwam", "action_conditioned"])
def test_predicted_video_pairs_frames_with_unchanged_actions(offline_components, variant):
    flags = DOT_FLAGS if variant == "fasterwam" else {}
    config = tiny_config(dtype=torch.float32, n_action_steps=4, inference_seed=None, **flags)
    if variant == "action_conditioned":
        config.video_dit_config.update(action_conditioned=True, action_dim=3)
    torch.manual_seed(0)
    policy = FastWAMPolicy(config)
    batch = training_batch()

    def rollout(return_predicted_video):
        policy.config.return_predicted_video = return_predicted_video
        policy.reset()
        torch.manual_seed(1)
        return [policy.select_action(batch) for _ in range(8)]  # two chunks

    expected = torch.stack(rollout(False), 1)
    outputs = rollout(True)

    assert [isinstance(output, dict) for output in outputs] == [True, False, True, False] * 2
    actions = torch.stack([output["action"] if isinstance(output, dict) else output for output in outputs], 1)
    torch.testing.assert_close(actions, expected, rtol=0, atol=0)
    frame = outputs[0]["prediction"]["observation"]["observation.images.image"]
    assert frame.shape == (1, 3, 16, 32)
    assert frame.dtype == torch.uint8
    assert frame.unique().numel() > 1


def test_infer_video_matches_the_joint_clip(offline_components):
    torch.manual_seed(0)
    model = FastWAMPolicy(tiny_config(dtype=torch.float32)).model
    kwargs = {
        "prompt": None,
        "input_image": torch.rand(1, 3, 16, 32),
        "context": torch.randn(1, 4, 8),
        "context_mask": torch.ones(1, 4, dtype=torch.bool),
        "proprio": torch.rand(1, 2),
        "num_inference_steps": 3,
        "seed": 5,
        "num_video_frames": 5,
    }

    joint = model.infer_joint(action_horizon=8, test_action_with_infer_action=False, **kwargs)
    video = model.infer_video(**kwargs)

    assert video.shape == (5, 16, 32, 3)
    torch.testing.assert_close(video, torch.stack([torch.from_numpy(np.asarray(f)) for f in joint["video"]]))
