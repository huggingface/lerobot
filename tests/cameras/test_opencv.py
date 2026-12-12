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

# Example of running a specific test:
# ```bash
# pytest tests/cameras/test_opencv.py::test_connect
# ```

import time
from collections.abc import Iterator
from itertools import repeat
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from lerobot.cameras.configs import ColorMode, Cv2Rotation
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig, camera_opencv as opencv_module
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

RealVideoCapture = cv2.VideoCapture


class MockLoopingVideoCapture:
    """
    Wraps the real OpenCV VideoCapture.
    Motivation: cv2.VideoCapture(file.png) is only valid for one read.
    Strategy: Read the file once & return the cached frame for subsequent reads.
    Consequence: No recurrent I/O operations, but we keep the test artifacts simple.
    """

    def __init__(self, *args, **kwargs):
        args_clean = [str(a) if isinstance(a, Path) else a for a in args]
        self._real_vc = RealVideoCapture(*args_clean, **kwargs)
        self._cached_frame = None

    def read(self):
        ret, frame = self._real_vc.read()

        if ret:
            # Some OpenCV backends preserve the PNG alpha channel.
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            self._cached_frame = frame
            return ret, frame

        if not ret and self._cached_frame is not None:
            return True, self._cached_frame.copy()

        return ret, frame

    def __getattr__(self, name):
        return getattr(self._real_vc, name)


@pytest.fixture(autouse=True)
def patch_opencv_videocapture():
    """
    Automatically patches cv2.VideoCapture for all tests.
    """
    module_path = OpenCVCamera.__module__
    target = f"{module_path}.cv2.VideoCapture"

    with patch(target, new=MockLoopingVideoCapture):
        yield


# NOTE(Steven): more tests + assertions?
TEST_ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts" / "cameras"
DEFAULT_PNG_FILE_PATH = TEST_ARTIFACTS_DIR / "image_160x120.png"
TEST_IMAGE_SIZES = ["128x128", "160x120", "320x180", "480x270"]
TEST_IMAGE_PATHS = [TEST_ARTIFACTS_DIR / f"image_{size}.png" for size in TEST_IMAGE_SIZES]


def test_abc_implementation():
    """Instantiation should raise an error if the class doesn't implement abstract methods/properties."""
    config = OpenCVCameraConfig(index_or_path=0)

    _ = OpenCVCamera(config)


def test_connect():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera:
        assert camera.is_connected


def test_connect_already_connected():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera, pytest.raises(DeviceAlreadyConnectedError):
        camera.connect()


def test_connect_invalid_camera_path():
    config = OpenCVCameraConfig(index_or_path="nonexistent/camera.png")

    camera = OpenCVCamera(config)

    with pytest.raises(ConnectionError):
        camera.connect(warmup=False)


def test_invalid_width_connect():
    config = OpenCVCameraConfig(
        index_or_path=DEFAULT_PNG_FILE_PATH,
        width=99999,  # Invalid width to trigger error
        height=480,
    )

    camera = OpenCVCamera(config)
    with pytest.raises(RuntimeError):
        camera.connect(warmup=False)


def test_connect_cleans_up_after_settings_failure_and_allows_retry():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)
    camera = OpenCVCamera(config)
    opened_captures = []

    def fail_settings():
        opened_captures.append(camera.videocapture)
        raise RuntimeError("settings failed")

    with (
        patch.object(camera, "_configure_capture_settings", side_effect=fail_settings),
        pytest.raises(RuntimeError, match="settings failed"),
    ):
        camera.connect(warmup=False)

    assert camera.videocapture is None
    assert camera.thread is None
    assert not camera.is_connected
    assert opened_captures[0] is not None
    assert not opened_captures[0].isOpened()

    camera.connect(warmup=False)
    assert camera.is_connected
    camera.disconnect()


def test_connect_cleans_up_after_warmup_failure_and_allows_retry():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=1)
    camera = OpenCVCamera(config)
    read_threads = []

    def fail_warmup(*_args, **_kwargs):
        read_threads.append(camera.thread)
        raise TimeoutError("no frame")

    with (
        patch.object(camera, "async_read", side_effect=fail_warmup),
        pytest.raises(TimeoutError, match="no frame"),
    ):
        camera.connect()

    assert camera.videocapture is None
    assert camera.thread is None
    assert not camera.is_connected
    assert read_threads[0] is not None
    assert not read_threads[0].is_alive()

    camera.connect(warmup=False)
    assert camera.is_connected
    camera.disconnect()


def test_find_cameras_releases_unopened_handles():
    module_path = OpenCVCamera.__module__
    unopened_capture = MagicMock()
    unopened_capture.isOpened.return_value = False

    with (
        patch(f"{module_path}.platform.system", return_value="Darwin"),
        patch(f"{module_path}.MAX_OPENCV_INDEX", 1),
        patch(f"{module_path}.cv2.VideoCapture", return_value=unopened_capture),
    ):
        assert OpenCVCamera.find_cameras() == []

    unopened_capture.release.assert_called_once_with()


@pytest.mark.parametrize("index_or_path", TEST_IMAGE_PATHS, ids=TEST_IMAGE_SIZES)
def test_read(index_or_path):
    config = OpenCVCameraConfig(index_or_path=index_or_path, warmup_s=0)

    with OpenCVCamera(config) as camera:
        img = camera.read()
        assert isinstance(img, np.ndarray)


@pytest.mark.parametrize("index_or_path", TEST_IMAGE_PATHS, ids=TEST_IMAGE_SIZES)
def test_color_mode_conversion(index_or_path):
    """RGB and BGR reads of the same frame must differ only by a channel-axis reversal."""
    rgb_config = OpenCVCameraConfig(index_or_path=index_or_path, color_mode=ColorMode.RGB, warmup_s=0)
    bgr_config = OpenCVCameraConfig(index_or_path=index_or_path, color_mode=ColorMode.BGR, warmup_s=0)
    with OpenCVCamera(rgb_config) as rgb_cam:
        rgb = rgb_cam.read()
    with OpenCVCamera(bgr_config) as bgr_cam:
        bgr = bgr_cam.read()

    assert rgb.shape == bgr.shape
    np.testing.assert_array_equal(rgb, bgr[..., ::-1])


def test_postprocess_invalid_color_mode():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH)
    camera = OpenCVCamera(config)
    camera.color_mode = "invalid"
    with pytest.raises(ValueError):
        camera._postprocess_image(np.zeros((120, 160, 3), dtype=np.uint8))


def test_read_before_connect():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH)

    camera = OpenCVCamera(config)
    with pytest.raises(DeviceNotConnectedError):
        _ = camera.read()


def test_disconnect():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH)
    camera = OpenCVCamera(config)
    camera.connect(warmup=False)

    camera.disconnect()

    assert not camera.is_connected


def test_disconnect_before_connect():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH)
    camera = OpenCVCamera(config)

    with pytest.raises(DeviceNotConnectedError):
        _ = camera.disconnect()


@pytest.mark.parametrize("index_or_path", TEST_IMAGE_PATHS, ids=TEST_IMAGE_SIZES)
def test_async_read(index_or_path):
    config = OpenCVCameraConfig(index_or_path=index_or_path, warmup_s=0)

    with OpenCVCamera(config) as camera:
        img = camera.async_read()

        assert camera.thread is not None
        assert camera.thread.is_alive()
        assert isinstance(img, np.ndarray)


@pytest.mark.skip("Skipping test: async_read  0 timeout behavior may be flaky/non-deterministic.")
def test_async_read_timeout():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera, pytest.raises(TimeoutError):
        camera.async_read(timeout_ms=0)  # consumes any available frame by then
        camera.async_read(timeout_ms=0)  # request immediately another one


def test_async_read_before_connect():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH)
    camera = OpenCVCamera(config)

    with pytest.raises(DeviceNotConnectedError):
        _ = camera.async_read()


def test_read_latest():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera:
        # ensure at least one fresh frame is captured
        frame = camera.read()
        latest = camera.read_latest()

        assert isinstance(latest, np.ndarray)
        assert latest.shape == frame.shape


def test_read_latest_before_connect():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH)

    camera = OpenCVCamera(config)
    with pytest.raises(DeviceNotConnectedError):
        _ = camera.read_latest()


def test_read_latest_high_frequency():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera:
        # prime to ensure frames are available
        ref = camera.read()

        for _ in range(20):
            latest = camera.read_latest()
            assert isinstance(latest, np.ndarray)
            assert latest.shape == ref.shape


def test_read_latest_too_old():
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera:
        # prime to ensure frames are available
        _ = camera.read()

        with pytest.raises(TimeoutError):
            _ = camera.read_latest(max_age_ms=0)  # immediately too old


class FlakyHardwareRead:
    """Wraps `_read_from_hardware`; fails instantly, like a dropped USB camera, for the next
    `fail_next` calls, or for every call while `fail_forever` is set."""

    def __init__(self, camera):
        self._read = camera._read_from_hardware
        self.fail_next = 0
        self.fail_forever = False
        self.failures = 0
        self.first_failure_time = None

    def __call__(self):
        if self.fail_forever or self.fail_next > 0:
            self.fail_next = max(0, self.fail_next - 1)
            self.failures += 1
            if self.first_failure_time is None:
                self.first_failure_time = time.perf_counter()
            raise RuntimeError("read failed (status=False).")
        return self._read()


def _wait_for(condition, timeout_s=5.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def _wait_for_new_frame(camera, after_timestamp, timeout_s=5.0):
    return _wait_for(
        lambda: camera.latest_timestamp is not None and camera.latest_timestamp > after_timestamp, timeout_s
    )


@pytest.fixture
def read_failure_limits(monkeypatch):
    """Shrinks the read-failure grace period and retry delay so the tests run fast."""

    def set_limits(grace_period_s, retry_delay_s):
        monkeypatch.setattr(opencv_module, "READ_FAILURE_GRACE_PERIOD_S", grace_period_s)
        monkeypatch.setattr(opencv_module, "READ_FAILURE_RETRY_DELAY_S", retry_delay_s)

    return set_limits


def test_read_loop_survives_failure_bursts(read_failure_limits):
    read_failure_limits(grace_period_s=1.0, retry_delay_s=0.0)
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)
    burst_size = 3 * opencv_module.MAX_CONSECUTIVE_READ_FAILURES  # well past the old limit

    with OpenCVCamera(config) as camera:
        flaky = FlakyHardwareRead(camera)
        camera._read_from_hardware = flaky
        camera.async_read()

        flaky.fail_next = burst_size
        assert _wait_for(lambda: flaky.failures == burst_size)
        assert _wait_for_new_frame(camera, camera.latest_timestamp)
        assert camera.thread.is_alive()

        # Past the grace period since the first burst: had the good frames not reset the
        # failure count and start time, this second burst would stop the reader.
        time.sleep(1.2)
        flaky.fail_next = burst_size
        assert _wait_for(lambda: flaky.failures == 2 * burst_size)
        assert _wait_for_new_frame(camera, camera.latest_timestamp)
        assert camera.thread.is_alive()


def test_frame_contents_after_read_failures() -> None:
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)
    initial_frame = np.full((120, 160, 3), 10, dtype=np.uint8)
    recovered_frame = np.full_like(initial_frame, 73)
    start_failures = Event()

    def capture_reads() -> Iterator[tuple[bool, np.ndarray | None]]:
        yield True, initial_frame
        # Let the test consume the initial frame before the mock sends failures.
        start_failures.wait(timeout=5)
        yield from repeat((False, None), 12)  # Exceeds the old read-loop failure limit.
        yield from repeat((True, recovered_frame))

    with (
        patch.object(MockLoopingVideoCapture, "read", side_effect=capture_reads()),
        OpenCVCamera(config) as camera,
    ):
        try:
            np.testing.assert_array_equal(camera.async_read(timeout_ms=1000), initial_frame)
        finally:
            start_failures.set()

        np.testing.assert_array_equal(camera.async_read(timeout_ms=3000), recovered_frame)
        np.testing.assert_array_equal(camera.read_latest(), recovered_frame)


# The read loop raises by design once it gives up; pytest reports that as a thread warning.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_read_loop_stops_after_grace_period(read_failure_limits):
    read_failure_limits(grace_period_s=0.2, retry_delay_s=0.001)
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera:
        flaky = FlakyHardwareRead(camera)
        camera._read_from_hardware = flaky
        camera.async_read()
        thread = camera.thread

        flaky.fail_forever = True
        assert _wait_for(lambda: not thread.is_alive())
        stopped_after_s = time.perf_counter() - flaky.first_failure_time

        assert stopped_after_s >= 0.2
        assert flaky.failures > opencv_module.MAX_CONSECUTIVE_READ_FAILURES
        assert camera.is_connected  # unchanged: without auto_reconnect the camera still reports connected
        with pytest.raises(RuntimeError, match="read thread is not running"):
            camera.async_read()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_read_loop_keeps_failure_count_limit_for_slow_failures(read_failure_limits):
    # With no grace period left to wait for, only the consecutive-failure count applies,
    # as before: the 12th consecutive failure stops the loop.
    read_failure_limits(grace_period_s=0.0, retry_delay_s=0.0)
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera:
        flaky = FlakyHardwareRead(camera)
        camera._read_from_hardware = flaky
        camera.async_read()
        thread = camera.thread

        flaky.fail_forever = True
        assert _wait_for(lambda: not thread.is_alive())

        assert flaky.failures == opencv_module.MAX_CONSECUTIVE_READ_FAILURES + 1


def test_disconnect_is_not_delayed_by_read_retry(read_failure_limits):
    read_failure_limits(grace_period_s=60.0, retry_delay_s=30.0)
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)
    camera = OpenCVCamera(config)
    camera.connect(warmup=False)

    flaky = FlakyHardwareRead(camera)
    camera._read_from_hardware = flaky
    flaky.fail_forever = True
    assert _wait_for(lambda: flaky.failures >= 1)
    thread = camera.thread

    start = time.perf_counter()
    camera.disconnect()

    assert time.perf_counter() - start < 1.0
    assert not thread.is_alive()


def test_read_that_outlives_disconnect_publishes_nothing(monkeypatch, read_failure_limits):
    monkeypatch.setattr(opencv_module, "READ_THREAD_JOIN_TIMEOUT_S", 0.1)
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)
    camera = OpenCVCamera(config)
    camera.connect(warmup=False)
    frame = camera._read_from_hardware()

    read_entered, release_read = Event(), Event()

    def stuck_read():
        read_entered.set()
        release_read.wait(timeout=10)
        return frame

    camera._read_from_hardware = stuck_read
    thread = camera.thread
    try:
        assert read_entered.wait(timeout=5)
        camera.disconnect()  # gives up on the stuck read after the join timeouts
        assert thread.is_alive()
    finally:
        release_read.set()
    assert _wait_for(lambda: not thread.is_alive())

    assert camera.latest_frame is None
    assert camera.latest_timestamp is None
    assert not camera.new_frame_event.is_set()


class FakeUsbPort:
    """Simulates unplugging and re-plugging a USB camera behind `cv2.VideoCapture`.

    Like a real V4L2 device, a capture opened before an unplug never delivers frames again,
    and opens fail while the camera is unplugged. Options model backend differences:
    `closed_on_unplug` makes old captures report `isOpened() == False` after an unplug,
    `exclusive` refuses an open while another capture of the device is still held, and
    `frame_size` makes captures opened after a re-plug deliver frames of another size
    while still reporting the original size.
    """

    def __init__(self):
        self.plugged = True
        self.generation = 0
        self.captures = []
        self.frame_size = None
        self.closed_on_unplug = False
        self.exclusive = False
        self.open_gate = None  # an Event that new opens wait for, to hold a reopen mid-way
        self.read_gate = None  # same, for the first read of a capture opened after the first one
        self.gate_entered = Event()  # set when a call starts waiting at one of the gates
        self.first_reads_fail = 0  # reads that fail on each capture opened after the first one
        self.first_reads_grayscale = 0  # reads that deliver a single-channel frame, same captures
        self.grayscale = False  # captures opened after a re-plug deliver single-channel frames

    def unplug(self):
        self.plugged = False
        self.generation += 1

    def replug(self, frame_size=None):
        self.frame_size = frame_size
        self.plugged = True

    def held_captures(self):
        return [c for c in self.captures if c.opened and c.release_count == 0]

    def capture_class(self):
        port = self

        class FakeUsbCapture(MockLoopingVideoCapture):
            def __init__(self, *args, **kwargs):
                if port.open_gate is not None:
                    port.gate_entered.set()
                    port.open_gate.wait(timeout=10)
                super().__init__(*args, **kwargs)
                self.generation = port.generation
                self.opened = port.plugged and not (port.exclusive and port.held_captures())
                self.release_count = 0
                self.frames_read = 0
                self.reads_to_fail = port.first_reads_fail if port.captures else 0
                self.grayscale_reads = port.first_reads_grayscale if port.captures else 0
                self.calls = []  # backend calls other than release()
                self.grayscale = port.grayscale
                self.frame_size = port.frame_size
                port.captures.append(self)

            def isOpened(self):  # noqa: N802
                self.calls.append("isOpened")
                if not self.opened or self.release_count:
                    return False
                return not (port.closed_on_unplug and self.generation != port.generation)

            def read(self):
                if port.read_gate is not None and self is not port.captures[0] and not self.frames_read:
                    port.gate_entered.set()
                    port.read_gate.wait(timeout=10)
                self.frames_read += 1
                self.calls.append("read")
                if self.reads_to_fail > 0:
                    self.reads_to_fail -= 1
                    return False, None
                if not self.opened or self.release_count or not port.plugged:
                    return False, None
                if self.generation != port.generation:
                    return False, None
                ret, frame = super().read()
                if ret and self.frame_size is not None:
                    frame = cv2.resize(frame, self.frame_size)
                if ret and (self.grayscale or self.grayscale_reads > 0):
                    self.grayscale_reads = max(0, self.grayscale_reads - 1)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                return ret, frame

            def get(self, prop):
                self.calls.append("get")
                return self._real_vc.get(prop)

            def set(self, prop, value):
                self.calls.append("set")
                return self._real_vc.set(prop, value)

            def release(self):
                self.release_count += 1
                self._real_vc.release()

        return FakeUsbCapture


@pytest.fixture
def usb_port(monkeypatch, read_failure_limits):
    read_failure_limits(grace_period_s=0.05, retry_delay_s=0.001)
    monkeypatch.setattr(opencv_module, "RECONNECT_INTERVAL_S", 0.01)
    monkeypatch.setattr(opencv_module, "REOPEN_FIRST_FRAME_TIMEOUT_S", 0.1)
    monkeypatch.setattr(opencv_module, "READ_THREAD_JOIN_TIMEOUT_S", 0.2)
    port = FakeUsbPort()
    port.cameras = []
    monkeypatch.setattr(f"{OpenCVCamera.__module__}.cv2.VideoCapture", port.capture_class())
    yield port
    # Even when a test fails midway: unblock the fake backend and stop every camera, so no
    # read thread outlives the test and its patches.
    for gate in (port.open_gate, port.read_gate):
        if gate is not None:
            gate.set()
    for camera in port.cameras:
        thread = camera.thread
        if camera.is_connected or thread is not None:
            camera.disconnect()
        if thread is not None:
            thread.join(timeout=5)


def _connect(port, **config_kwargs):
    """Connects an auto_reconnect camera on the fake port; the fixture disconnects it at teardown."""
    config = OpenCVCameraConfig(
        index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0, auto_reconnect=True, **config_kwargs
    )
    camera = OpenCVCamera(config)
    camera.connect(warmup=False)
    port.cameras.append(camera)
    return camera


def _assert_every_capture_released_once(port):
    assert [c.release_count for c in port.captures] == [1] * len(port.captures)


@pytest.mark.parametrize(
    "backend",
    ["default", "closed_on_unplug", "exclusive"],
)
def test_auto_reconnect_reopens_camera_after_replug(usb_port, backend):
    usb_port.closed_on_unplug = backend == "closed_on_unplug"
    usb_port.exclusive = backend == "exclusive"
    camera = _connect(usb_port)
    first_frame = camera.async_read()
    thread = camera.thread
    width, height, fps = camera.width, camera.height, camera.fps

    usb_port.unplug()
    assert _wait_for(lambda: len(usb_port.captures) >= 3)  # reopen attempts while unplugged
    assert camera.is_connected  # robots keep accepting actions during the outage
    with pytest.raises(DeviceAlreadyConnectedError):
        camera.connect()
    assert (camera.width, camera.height, camera.fps) == (width, height, fps)
    stalled_at = camera.latest_timestamp

    usb_port.replug()
    assert _wait_for_new_frame(camera, stalled_at)

    assert camera.thread is thread and thread.is_alive()
    assert camera.videocapture is usb_port.captures[-1]
    assert camera.async_read(timeout_ms=1000).shape == first_frame.shape
    assert (camera.width, camera.height, camera.fps) == (width, height, fps)

    camera.disconnect()
    assert not camera.is_connected
    _assert_every_capture_released_once(usb_port)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_without_auto_reconnect_the_reader_still_stops(usb_port):
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, warmup_s=0)

    with OpenCVCamera(config) as camera:
        camera.async_read()
        thread = camera.thread

        usb_port.unplug()
        assert _wait_for(lambda: not thread.is_alive())
        usb_port.replug()

        assert len(usb_port.captures) == 1
        with pytest.raises(RuntimeError, match="read thread is not running"):
            camera.async_read()


def test_auto_reconnect_rejects_frames_of_another_size(usb_port):
    camera = _connect(usb_port)
    first_frame = camera.async_read()
    expected_size = (camera.capture_width, camera.capture_height)

    usb_port.unplug()
    # The backend still reports the old size, but the frames it delivers are larger.
    usb_port.replug(frame_size=(expected_size[0] * 2, expected_size[1] * 2))
    assert _wait_for(lambda: len(usb_port.captures) >= 4)
    stalled_at = camera.latest_timestamp

    assert camera.videocapture is None  # nothing was published
    assert camera.is_connected
    assert (camera.capture_width, camera.capture_height) == expected_size

    usb_port.replug()
    assert _wait_for_new_frame(camera, stalled_at)
    assert camera.async_read(timeout_ms=1000).shape == first_frame.shape

    camera.disconnect()
    _assert_every_capture_released_once(usb_port)


def test_disconnect_during_reconnect_releases_every_capture(usb_port):
    camera = _connect(usb_port)
    thread = camera.thread

    usb_port.unplug()
    assert _wait_for(lambda: len(usb_port.captures) >= 3)

    start = time.perf_counter()
    camera.disconnect()

    assert time.perf_counter() - start < 1.0
    assert not thread.is_alive()
    assert not camera.is_connected
    _assert_every_capture_released_once(usb_port)


@pytest.mark.parametrize("stuck_in", ["open", "first_frame_check"])
def test_disconnect_does_not_wait_for_a_stuck_reopen(usb_port, stuck_in):
    camera = _connect(usb_port)
    thread = camera.thread

    # Hold the reopen inside a backend call, as a stuck driver would.
    gate = Event()
    if stuck_in == "open":
        usb_port.open_gate = gate
    else:
        usb_port.read_gate = gate
    usb_port.unplug()
    usb_port.replug()
    assert usb_port.gate_entered.wait(timeout=5)

    start = time.perf_counter()
    camera.disconnect()
    elapsed = time.perf_counter() - start

    # Bounded by the join in _stop_read_thread plus the one after release.
    assert elapsed < 4 * opencv_module.READ_THREAD_JOIN_TIMEOUT_S + 1.0
    assert thread.is_alive()  # still stuck in the backend call
    assert not camera.is_connected
    assert camera.videocapture is None

    # Once the stuck call returns, the read thread drops its capture instead of publishing
    # it, without calling into the device again.
    gate.set()
    assert _wait_for(lambda: not thread.is_alive())
    assert camera.videocapture is None
    assert not camera.is_connected
    # The cancelled attempt made no backend call after the stuck one returned.
    if stuck_in == "open":
        assert usb_port.captures[-1].calls == []
    else:
        assert usb_port.captures[-1].calls[-1] == "read"
        assert usb_port.captures[-1].calls.count("read") == 1
    _assert_every_capture_released_once(usb_port)


def test_auto_reconnect_keeps_the_session_during_the_grace_period(usb_port, read_failure_limits):
    # A backend that reports the capture closed as soon as the cable is pulled: is_connected
    # must not drop before the read loop starts reopening, or connect() could race it.
    read_failure_limits(grace_period_s=1.0, retry_delay_s=0.001)
    usb_port.closed_on_unplug = True
    camera = _connect(usb_port)
    camera.async_read()

    usb_port.unplug()
    assert not usb_port.captures[0].isOpened()
    assert camera.is_connected
    with pytest.raises(DeviceAlreadyConnectedError):
        camera.connect()

    camera.disconnect()
    assert not camera.is_connected
    _assert_every_capture_released_once(usb_port)


def test_auto_reconnect_waits_for_the_first_frame_of_a_reopened_camera(usb_port):
    usb_port.first_reads_fail = 3  # every reopened capture fails its first reads
    camera = _connect(usb_port)
    camera.async_read()

    usb_port.unplug()
    assert _wait_for(lambda: len(usb_port.captures) >= 2)
    stalled_at = camera.latest_timestamp
    usb_port.replug()

    assert _wait_for_new_frame(camera, stalled_at)
    camera.disconnect()
    _assert_every_capture_released_once(usb_port)


def test_auto_reconnect_accepts_a_camera_whose_first_frames_are_unusable(usb_port):
    usb_port.first_reads_grayscale = 2  # every reopened capture sends two odd frames first
    camera = _connect(usb_port)
    first_frame = camera.async_read()

    usb_port.unplug()
    assert _wait_for(lambda: len(usb_port.captures) >= 2)
    stalled_at = camera.latest_timestamp
    usb_port.replug()

    assert _wait_for_new_frame(camera, stalled_at)
    assert camera.async_read(timeout_ms=1000).shape == first_frame.shape


def test_auto_reconnect_rejects_frames_the_read_loop_would_reject(usb_port):
    camera = _connect(usb_port)
    first_frame = camera.async_read()

    usb_port.unplug()
    usb_port.grayscale = True  # right size, wrong number of channels
    usb_port.replug()
    assert _wait_for(lambda: len(usb_port.captures) >= 4)
    stalled_at = camera.latest_timestamp
    assert camera.videocapture is None

    usb_port.grayscale = False
    usb_port.unplug()
    usb_port.replug()
    assert _wait_for_new_frame(camera, stalled_at)
    assert camera.async_read(timeout_ms=1000).shape == first_frame.shape

    camera.disconnect()
    _assert_every_capture_released_once(usb_port)


def test_fourcc_configuration():
    """Test FourCC configuration validation and application."""

    # Test MJPG specifically (main use case)
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, fourcc="MJPG")
    camera = OpenCVCamera(config)
    assert camera.config.fourcc == "MJPG"

    # Test a few other common formats
    valid_fourcc_codes = ["YUYV", "YUY2", "RGB3"]

    for fourcc in valid_fourcc_codes:
        config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, fourcc=fourcc)
        camera = OpenCVCamera(config)
        assert camera.config.fourcc == fourcc

    # Test invalid FOURCC codes
    invalid_fourcc_codes = ["ABC", "ABCDE", ""]

    for fourcc in invalid_fourcc_codes:
        with pytest.raises(ValueError):
            OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, fourcc=fourcc)


def test_fourcc_with_camera():
    """Test FourCC functionality with actual camera connection."""
    config = OpenCVCameraConfig(index_or_path=DEFAULT_PNG_FILE_PATH, fourcc="MJPG", warmup_s=0)

    # Connect should work with MJPG specified
    with OpenCVCamera(config) as camera:
        assert camera.is_connected

        # Read should work normally
        img = camera.read()
        assert isinstance(img, np.ndarray)


@pytest.mark.parametrize("index_or_path", TEST_IMAGE_PATHS, ids=TEST_IMAGE_SIZES)
@pytest.mark.parametrize(
    "rotation",
    [
        Cv2Rotation.NO_ROTATION,
        Cv2Rotation.ROTATE_90,
        Cv2Rotation.ROTATE_180,
        Cv2Rotation.ROTATE_270,
    ],
    ids=["no_rot", "rot90", "rot180", "rot270"],
)
def test_rotation(rotation, index_or_path):
    filename = Path(index_or_path).name
    dimensions = filename.split("_")[-1].split(".")[0]  # Assumes filenames format (_wxh.png)
    original_width, original_height = map(int, dimensions.split("x"))

    config = OpenCVCameraConfig(index_or_path=index_or_path, rotation=rotation, warmup_s=0)
    with OpenCVCamera(config) as camera:
        img = camera.read()
        assert isinstance(img, np.ndarray)

        if rotation in (Cv2Rotation.ROTATE_90, Cv2Rotation.ROTATE_270):
            assert camera.width == original_height
            assert camera.height == original_width
            assert img.shape[:2] == (original_width, original_height)
        else:
            assert camera.width == original_width
            assert camera.height == original_height
            assert img.shape[:2] == (original_height, original_width)
