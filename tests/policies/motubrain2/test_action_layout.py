import math

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.motubrain2.configuration_motubrain2 import Motubrain2Config
from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy


def test_three_camera_joint_controller_training_and_rtc(tiny_bundle, encoders):
    cfg = Motubrain2Config.from_pretrained(tiny_bundle)
    cameras = ("cam_left_wrist", "cam_high", "cam_right_wrist")
    cfg.camera_keys = {name: f"observation.images.{name}" for name in cameras}
    cfg.architecture.update(view_embed_names=list(cameras), action_dim=55)
    cfg.input_features = {
        key: PolicyFeature(FeatureType.VISUAL, (3, 4, 4)) for key in cfg.camera_keys.values()
    }
    cfg.action_mask_feature = "observation.action_mask"
    cfg.input_features[cfg.action_mask_feature] = PolicyFeature(FeatureType.STATE, (14,))
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (14,))}
    cfg.chunk_size, cfg.video_action_freq = 36, 3
    cfg.action_scale = ([math.pi] * 6 + [0.022]) * 2
    cfg.action_center = ([0.0] * 6 + [0.022]) * 2
    cfg.action_indices = [*range(6), 16, *range(17, 23), 33]
    cfg.rtc_training_max_delay = 2
    policy = Motubrain2Policy(cfg, bundle=tiny_bundle)
    controller = torch.tensor([cfg.action_center]).unsqueeze(1) + torch.rand(1, 36, 14) * torch.tensor(
        cfg.action_scale
    )
    encoded = policy._layout.encode(controller)
    assert encoded.shape == (1, 36, 55)
    torch.testing.assert_close(policy._layout.decode(encoded), controller)
    valid = torch.ones_like(controller, dtype=torch.bool)
    valid[..., -1] = False
    assert not policy._layout.mask(valid)[..., 33].any()
    assert policy._layout.mask(valid)[..., 16].all()

    batch = {"task": ["lift"], "action": controller, cfg.action_mask_feature: valid}
    for key in cfg.camera_keys.values():
        batch[key] = torch.rand(1, 18, 3, 4, 4)
    loss, _ = policy(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert policy.dit.action_output.output.weight.grad is not None

    policy.eval()
    batch = {key: batch[key][:, :5] for key in cfg.camera_keys.values()} | {
        "task": ["lift"],
        cfg.action_mask_feature: valid[:, 0],
    }
    chunk = policy.predict_action_chunk(batch, prev_chunk_left_over=controller[:, 2:], inference_delay=1)
    assert chunk.shape == (1, 36, 14)
    torch.testing.assert_close(chunk[:, 0, :-1], controller[:, 2, :-1])
    assert chunk[0, 0, -1].item() == pytest.approx(0.022)
