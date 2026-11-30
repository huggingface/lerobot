"""Opt-in numerical parity against the native deployment runtime for each reference checkpoint."""

import os

import numpy as np
import pytest
import torch

from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy
from lerobot.utils.constants import OBS_STATE


def _observations(image_shapes, context_shapes, env_var):
    """Read one synchronized episode segment at the checkpoint's visual cadence."""
    path = os.environ.get(env_var)
    if not path:
        if context_shapes:
            raise ValueError(
                f"Set {env_var} to an NPZ with calibrated inputs for {', '.join(context_shapes)}"
            )
        rng = np.random.default_rng(42)
        images = {
            key: rng.integers(256, size=(4, h, w, c), dtype=np.uint8)
            for key, (c, h, w) in image_shapes.items()
        }
        return images, {}, "pick up the cup"

    with np.load(path, allow_pickle=False) as data:
        missing = ({"task"} | image_shapes.keys() | context_shapes.keys()) - set(data)
        if missing:
            raise ValueError(f"{env_var} is missing NPZ entries: {sorted(missing)}")
        task = data["task"]
        if task.shape != () or task.dtype.kind != "U" or not task.item().strip():
            raise ValueError(f"{env_var}: task must be a nonempty Unicode scalar")
        images = {key: data[key] for key in image_shapes}
        ticks = None
        for key, (c, h, w) in image_shapes.items():
            value = images[key]
            if value.dtype != np.uint8 or value.ndim != 4 or value.shape[1:] != (h, w, c):
                raise ValueError(f"{env_var}: {key} must be uint8 [T,{h},{w},{c}]")
            if len(value) < 2 or (ticks is not None and ticks != len(value)):
                raise ValueError(f"{env_var}: all cameras must have the same T >= 2")
            ticks = len(value)
        context = {key: data[key] for key in context_shapes}
        for key, shape in context_shapes.items():
            value = context[key]
            if value.shape != (ticks, *shape) or value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError(f"{env_var}: {key} must contain finite floats of shape {(ticks, *shape)}")
        return images, context, task.item()


@pytest.mark.parametrize("reference", ["AUG", "DISTILL"])
def test_reference_sync_and_rtc_parity(reference):
    """Compare against two full chunks captured independently with the matching released runtime."""
    prefix = f"MOTUBRAIN2_{reference}"
    bundle = os.environ.get(f"{prefix}_BUNDLE")
    if not bundle:
        pytest.skip(f"Set {prefix}_BUNDLE when the reference checkpoint is selected")
    assert torch.cuda.is_available(), "Run checkpoint parity on a CUDA compute node"
    policy = Motubrain2Policy.from_pretrained(bundle, device="cuda")
    cfg = policy.config
    keys = policy._camera_keys.values()
    images, _, task = _observations(
        {key: cfg.image_features[key].shape for key in keys}, {}, f"{prefix}_INPUTS"
    )
    with np.load(os.environ[f"{prefix}_REFERENCE"], allow_pickle=False) as oracle:
        expected = {key: torch.from_numpy(oracle[key]) for key in ("sync", "rtc")}

    def batch(selection):
        return {
            "task": [task],
            **{key: torch.from_numpy(images[key][selection]).permute(0, 3, 1, 2)[None] for key in keys},
        }

    first = policy.predict_action_chunk(batch(slice(0, 1)), seed=42)[0].cpu()
    torch.testing.assert_close(first, expected["sync"], atol=1e-5, rtol=1e-4)
    continued = policy.predict_action_chunk(
        batch(slice(1, None)), seed=42, inference_delay=1, prev_chunk_left_over=expected["sync"][1:]
    )[0].cpu()
    torch.testing.assert_close(continued, expected["rtc"], atol=1e-5, rtol=1e-4)


def test_checkpoint_input_contract(tmp_path, monkeypatch):
    inputs = "MOTUBRAIN2_TEST_INPUTS"
    monkeypatch.delenv(inputs, raising=False)
    cameras = {"observation.images.top": (3, 8, 16)}
    context = {OBS_STATE: (7,), "observation.camera_extrinsic": (4, 4)}
    images, _, _ = _observations(cameras, {}, inputs)
    assert images["observation.images.top"].shape == (4, 8, 16, 3)
    with pytest.raises(ValueError, match="MOTUBRAIN2_TEST_INPUTS.*observation.state"):
        _observations(cameras, context, inputs)
    path = tmp_path / "episode.npz"
    monkeypatch.setenv(inputs, str(path))
    entry = {"task": "reach", **images, OBS_STATE: np.ones((4, 7), np.float32)}
    np.savez(path, **entry)
    with pytest.raises(ValueError, match="missing NPZ entries.*observation.camera_extrinsic"):
        _observations(cameras, context, inputs)
    np.savez(path, **entry, **{"observation.camera_extrinsic": np.tile(np.eye(4), (4, 1, 1))})
    _, actual, task = _observations(cameras, context, inputs)
    assert task == "reach" and actual[OBS_STATE].shape == (4, 7)
