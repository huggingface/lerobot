from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.inference.rtc import RTCInferenceEngine
from lerobot.policies.motubrain2.observation import ObservationBuffer
from lerobot.policies.motubrain2.rtc import chunk_spec
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import RenameObservationsProcessorStep
from lerobot.processor.factory import make_policy_processor_pipelines


@pytest.mark.parametrize("warmup", [False, True])
def test_capture_follows_worker_generation_and_resets(warmup):
    captures = Queue()
    release = Event()

    def make_buffer():
        return ObservationBuffer(
            {"front": "observation.images.front"}, num_frames=4, frame_stride=1, video_action_freq=1
        )

    def predict(batch, *, inference_delay, prev_chunk_left_over):
        if engine.ready:
            captures.put(make_buffer().images(batch, require_capture=True)["front"][:, 0, 0, 0].tolist())
            if not release.wait(10):
                raise TimeoutError("Test did not release the prediction")
        return torch.zeros(1, 8, 1)

    config = RTCConfig(execution_horizon=2)
    policy = SimpleNamespace(
        config=SimpleNamespace(action_feature=SimpleNamespace(shape=(1,))),
        make_observation_buffer=make_buffer,
        predict_action_chunk=predict,
        chunk_inference_spec=lambda: chunk_spec(8, 8, config),
        reset=lambda: None,
    )
    rename = RenameObservationsProcessorStep(
        rename_map={"observation.images.sensor": "observation.images.front"}
    )
    pre, post = make_policy_processor_pipelines(input_steps=[rename], output_steps=[])
    engine = RTCInferenceEngine(
        policy,
        pre,
        post,
        SimpleNamespace(robot_type="test"),
        config,
        {"observation.images.sensor": {"dtype": "image", "shape": (2, 2, 3)}},
        task="test",
        fps=10,
        device="cpu",
        rtc_queue_threshold=1,
        use_torch_compile=warmup,
    )

    def capture(pixel):
        engine.notify_observation({"sensor": np.full((2, 2, 3), pixel, dtype=np.uint8)})

    capture(64)  # Captures before start cannot enter this episode.
    engine.start()
    try:
        if warmup:
            capture(72)
            engine.resume()
            assert engine._compile_warmup_done.wait(10) and not engine.failed, engine.failure_traceback
            engine.pause()
        for pixel in (1, 2, 3):
            capture(pixel)
        engine.resume()
        assert captures.get(timeout=10) == [1, 1, 1, 1, 2, 3]
        engine.reset()  # Revoke this blocked inference and start fresh.
        capture(9)
        release.set()
        assert captures.get(timeout=10) == [9] * 6
        assert not engine.failed, engine.failure_traceback
    finally:
        release.set()
        engine.stop()
