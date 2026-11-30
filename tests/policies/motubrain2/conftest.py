# Copyright 2026 The LeRobot Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import save_file

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.factory import make_policy_config, make_pre_post_processors
from lerobot.policies.motubrain2.encoders import Motubrain2Encoders
from lerobot.policies.motubrain2.transformer import Motubrain2Transformer


@pytest.fixture
def tiny_bundle(tmp_path):
    cameras = {"front": "observation.images.front", "wrist": "observation.images.wrist"}
    cfg = make_policy_config(
        "motubrain2",
        device="cpu",
        architecture={
            "patch_size": 1,
            "v_in_channels": 3,
            "hidden_size": 32,
            "ffn_hidden_size": 48,
            "num_layers": 2,
            "num_attention_heads": 1,
            "hidden_size_per_attention_head": 32,
            "caption_length": 8,
            "text_dim": 4,
            "action_dim": 4,
            "action_mask_concat": True,
            "p_uncond": 0.0,
            "v2a": True,
            "bridge_layer_range": [1, 2],
            "multiview_rope_mode": "per_view",
            "view_embed_names": list(cameras),
        },
        camera_keys=cameras,
        input_features={key: PolicyFeature(FeatureType.VISUAL, (3, 4, 4)) for key in cameras.values()},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (4,))},
        image_size=(4, 4),
        video_action_freq=1,
        chunk_size=4,
        n_action_steps=2,
        memory_frames=4,
        memory_stride=1,
        inference_steps=2,
        seed=1234,
        optimizer_lr=1e-3,
        push_to_hub=False,
    )
    bundle = tmp_path / "source"
    (bundle / "assets").mkdir(parents=True)
    (bundle / "assets" / "fixture.txt").write_text("frozen test encoder")
    cfg.save_pretrained(bundle)
    save_file(Motubrain2Transformer(cfg.architecture).state_dict(), bundle / "model.safetensors")
    for processor in make_pre_post_processors(cfg):
        processor.save_pretrained(bundle)
    return bundle


@pytest.fixture
def encoders(monkeypatch):
    """Freeze only the RGB/text frontends; the trunk, loss, solver and action queue run normally."""

    class Encoders:
        def __init__(self):
            self.device = torch.device("cpu")
            self.videos = []
            self.tasks = []

        def encode_video(self, video):
            self.videos.append(video.detach().cpu())
            return video[:, :, ::4].mean(dim=(-1, -2), keepdim=True)

        def encode_text(self, tasks):
            self.tasks.extend(tasks)
            return [torch.full((2, 4), len(task) / 100, device=self.device) for task in tasks]

    enc = Encoders()

    def load(assets, **kwargs):
        assert (assets / "fixture.txt").is_file()
        enc.device = kwargs["device"]
        return enc

    monkeypatch.setattr(Motubrain2Encoders, "from_assets", staticmethod(load))
    return enc
