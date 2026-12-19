"""Regression test for G05NativeBackend._patchify preserving RGB channel order."""

import torch

from lerobot.policies.g05.modeling_g05 import G05NativeBackend


def test_g05_patchify_preserves_rgb_channels_and_temporal_order():
    """_patchify must expand temporal_patch_size on dim 1 (N, T, C, H, W), not dim 2 (N, C, T, H, W)."""
    images = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    images[:, 0] = 1.0
    images[:, 1] = 2.0
    images[:, 2] = 3.0

    patches = G05NativeBackend._patchify(images, patch_size=2, temporal_patch_size=2, merge_size=1)
    # Qwen3_5VisionPatchEmbed reshapes patches to (-1, in_channels=3, temporal_patch_size=2, patch_size, patch_size)
    conv_in = patches.view(-1, 3, 2, 2, 2)
    torch.testing.assert_close(conv_in[:, 0], torch.full_like(conv_in[:, 0], 1.0))
    torch.testing.assert_close(conv_in[:, 1], torch.full_like(conv_in[:, 1], 2.0))
    torch.testing.assert_close(conv_in[:, 2], torch.full_like(conv_in[:, 2], 3.0))
