import numpy as np
import pytest
import torch

from lerobot.policies.motubrain2.observation import ObservationBuffer


def buffer(interval=1):
    return ObservationBuffer(
        {"front": "observation.images.front", "wrist": "observation.images.wrist"},
        num_frames=4,
        frame_stride=1,
        video_action_freq=interval,
    )


def batch(*values, temporal=False):
    pixels = torch.tensor(values, dtype=torch.uint8).reshape(1, -1, 1, 1, 1).expand(-1, -1, 3, 2, 2)
    if not temporal:
        pixels = pixels[:, 0]
    return {"observation.images.front": pixels, "observation.images.wrist": pixels + 1}


def test_capture_pairs_latest_image_and_owns_capture_time_history():
    history = buffer(interval=2)
    raw = {name: np.zeros((2, 2, 3), dtype=np.uint8) for name in history.camera_keys.values()}
    history.capture(raw)
    for tick in range(1, 9):
        for image in raw.values():
            image.fill(tick)
        captured = history.capture(raw)
    off_grid = history.capture(batch(9))
    history.reset()
    for snapshot, expected in [(captured, [0, 0, 2, 4, 6, 8]), (off_grid, [0, 1, 3, 5, 7, 9])]:
        video = history.images(snapshot, require_capture=True)["front"]
        assert video[:, 0, 0, 0].tolist() == expected
    assert history.images(batch(37))["front"][:, 0, 0, 0].tolist() == [37] * 6


def test_explicit_chunks_append_once_and_keep_episode_anchor():
    history = buffer(interval=3)
    history.images(batch(5, 6, 7, temporal=True), require_capture=True)
    snapshot = history.capture(batch(8, 9, 10, 11, 12, temporal=True))
    for _ in range(2):
        views = history.images(snapshot, require_capture=True)
        assert views["front"][:, 0, 0, 0].tolist() == [5, 8, 9, 10, 11, 12]
        assert views["wrist"][:, 0, 0, 0].tolist() == [6, 9, 10, 11, 12, 13]


def test_unbuffered_rtc_and_misaligned_clips_fail_before_mutating_history():
    history = buffer()
    with pytest.raises(ValueError, match="Chunk inference with visual Memory"):
        history.images(batch(1), require_capture=True)
    invalid = batch(1, 2, temporal=True)
    invalid["observation.images.wrist"] = invalid["observation.images.wrist"][:, :1]
    with pytest.raises(ValueError, match="aligned capture"):
        history.capture(invalid)
    assert history.images(batch(3))["wrist"][:, 0, 0, 0].tolist() == [4] * 6


def test_camera_resize_preserves_uint8_profile_preprocessing(tiny_bundle, encoders):
    from torch.nn import functional as F  # noqa: N812

    from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Policy

    policy = Motubrain2Policy.from_pretrained(tiny_bundle, device="cpu")
    rgb = torch.tensor([0, 24, 217, 254], dtype=torch.uint8).reshape(1, 1, 2, 2).expand(1, 3, 2, 2)
    batch = {"task": ["lift"], **dict.fromkeys(policy.config.camera_keys.values(), rgb)}
    policy.select_action(batch)
    expected = (
        F.interpolate(rgb.float(), size=(4, 4), mode="bicubic", align_corners=False).round().clamp(0, 255)
        / 127.5
        - 1
    )
    torch.testing.assert_close(encoders.videos[0][:, :, 0], expected)


@pytest.mark.parametrize("count", [4, 8])
def test_public_sparse_history_uses_episode_frame_indices(count):
    history = ObservationBuffer(
        {"front": "observation.images.front"},
        num_frames=count,
        frame_stride=1,
        video_action_freq=2,
        memory_frame_stride=3,
    )
    for tick in range(31):
        frames = history.images(history.capture(batch(tick)))["front"]
        expected = [0, *(max(0, tick - 3 * n) for n in range(count, 0, -1)), tick]
        assert frames[:, 0, 0, 0].tolist() == expected


def test_supplied_history_is_used_once_and_owned_at_capture_time():
    history = buffer()
    tick = batch(9)
    old = batch(0, 0, 2, 4, 6, temporal=True)
    tick["history_cameras"] = {name: old[key] for name, key in history.camera_keys.items()}
    captured = history.capture(tick)
    np.testing.assert_array_equal(
        history.images(tick, require_capture=True)["front"][:, 0, 0, 0], [0, 0, 2, 4, 6, 9]
    )
    tick["history_cameras"]["front"] = tick["history_cameras"]["front"][:, :-1]
    with pytest.raises(ValueError, match="5 aligned history"):
        history.capture(tick)
    history.reset()
    assert history.images(captured)["wrist"][:, 0, 0, 0].tolist() == [1, 1, 3, 5, 7, 10]


def test_chunk_accepts_episode_reader_history(tiny_bundle, encoders):
    from lerobot.policies.motubrain2.modeling_motubrain2 import Motubrain2Config, Motubrain2Policy

    cfg = Motubrain2Config.from_pretrained(tiny_bundle)
    cfg.reference_inference = True
    cfg.reference_rtc = True
    policy = Motubrain2Policy.from_pretrained(tiny_bundle, config=cfg)
    for i in range(7):
        current = {**batch(i), "task": ["lift"]}
        captured = policy.capture_observation(current)
    prefix = torch.full((1, 1, 4), 0.25)
    options = {"seed": 42, "prev_chunk_left_over": prefix, "inference_delay": 1}
    reference = policy.predict_chunk_outputs({**current, **captured}, **options)
    past = batch(0, 2, 3, 4, 5, temporal=True)
    policy.reset()
    current["history_cameras"] = {name: past[key] for name, key in cfg.camera_keys.items()}
    outputs = policy.predict_chunk_outputs(current, **options)
    assert outputs.keys() == reference.keys() == {"video", "action", "decoded_action", "decoded_valid"}
    for key, expected in reference.items():
        torch.testing.assert_close(outputs[key], expected, atol=0, rtol=0)
    chunk = policy.predict_action_chunk(current, **options)
    torch.testing.assert_close(chunk, outputs["decoded_action"], atol=0, rtol=0)
    torch.testing.assert_close(chunk[:, :1], prefix.to(chunk.device), atol=0, rtol=0)
