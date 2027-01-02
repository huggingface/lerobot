#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""Tests for the Foxglove backend's pure helpers.

These cover topic naming, series labelling and feature-name parsing. They import
``foxglove_visualization`` directly and need NO ``foxglove`` extra: the SDK is imported lazily inside
the functions that talk to the server, so the helpers below run in the base test tier.
"""

import numpy as np
import pytest

from lerobot.utils import foxglove_visualization as fv
from lerobot.utils.constants import ACTION, OBS_STATE


def test_foxglove_safe_name_collapses_dots():
    assert fv._foxglove_safe_name("observation.images.front") == "observation_images_front"
    assert fv._foxglove_safe_name("plain") == "plain"


def test_foxglove_topic_image_strips_prefix_without_doubling_images():
    # Fully-qualified camera key -> single clean segment (no doubled "images").
    assert fv._foxglove_topic("observation.images.front", is_image=True) == "/observation/images/front"
    # A nested camera name keeps its structure via safe-name collapsing.
    assert (
        fv._foxglove_topic("observation.images.wrist.left", is_image=True) == "/observation/images/wrist_left"
    )
    # Bare camera name (as real robots emit).
    assert fv._foxglove_topic("front", is_image=True) == "/observation/images/front"


def test_foxglove_topic_scalar_sources():
    assert fv._foxglove_topic(OBS_STATE) == "/observation/state"
    assert fv._foxglove_topic("observation.environment_state") == "/observation/state"
    assert fv._foxglove_topic(ACTION) == "/action/state"
    assert fv._foxglove_topic("action.delta") == "/action/state"


def test_labeled_scalars_uses_labels_then_index_fallback():
    assert fv._labeled_scalars("state", np.array([1.0, 2.0, 3.0])) == {
        "state_0": 1.0,
        "state_1": 2.0,
        "state_2": 3.0,
    }
    assert fv._labeled_scalars("state", [1.0, 2.0], ["pan", "lift"]) == {"pan": 1.0, "lift": 2.0}
    # Wrong-length labels fall back to index naming (never silently mislabels).
    assert fv._labeled_scalars("q", [1.0, 2.0], ["only_one"]) == {"q_0": 1.0, "q_1": 2.0}


def test_frame_to_scalars_matches_live_labeling_and_handles_scalar():
    frame = {OBS_STATE: np.array([1.0, 2.0])}
    # No metadata -> {short_name}_{i}, identical to the live-stream fallback.
    assert fv._frame_to_scalars(frame, OBS_STATE) == fv._labeled_scalars("state", np.array([1.0, 2.0]))
    assert fv._frame_to_scalars(frame, OBS_STATE) == {"state_0": 1.0, "state_1": 2.0}
    # Metadata labels are honored.
    assert fv._frame_to_scalars(frame, OBS_STATE, ["pan", "lift"]) == {"pan": 1.0, "lift": 2.0}
    # A 0-d scalar becomes a single entry named by the short feature name.
    assert fv._frame_to_scalars({ACTION: np.array(5.0)}, ACTION) == {"action": 5.0}
    # A missing feature yields an empty mapping.
    assert fv._frame_to_scalars({}, OBS_STATE) == {}


def test_feature_dim_names_formats():
    # Flat list of names.
    assert fv._feature_dim_names({"shape": [2], "names": ["x", "y"]}) == ["x", "y"]
    # Category mapping (dict of lists).
    assert fv._feature_dim_names({"shape": [2], "names": {"motors": ["m0", "m1"]}}) == ["m0", "m1"]
    # name -> index mapping (returned sorted by index).
    assert fv._feature_dim_names({"shape": [2], "names": {"delta_x": 0, "delta_y": 1}}) == [
        "delta_x",
        "delta_y",
    ]
    # Bool values must NOT be treated as an index map (bool is a subclass of int).
    assert fv._feature_dim_names({"shape": [2], "names": {"a": True, "b": False}}) is None
    # Mismatched length -> None (won't silently mislabel).
    assert fv._feature_dim_names({"shape": [3], "names": ["x", "y"]}) is None
    # Missing / absent names -> None.
    assert fv._feature_dim_names(None) is None
    assert fv._feature_dim_names({"shape": [2]}) is None


def test_is_scalar():
    assert fv._is_scalar(1.0)
    assert fv._is_scalar(np.float32(2.0))
    assert fv._is_scalar(np.array(3.0))  # 0-d array
    assert not fv._is_scalar(np.array([1.0, 2.0]))
    assert not fv._is_scalar("x")


def test_playback_times_ns():
    class WithHF:
        hf_dataset = {"timestamp": [0.0, 0.1, 0.2]}

    class NoHF:
        fps = 10

        def __len__(self):
            return 3

        @property
        def hf_dataset(self):
            raise AttributeError("not available for this storage format")

    assert fv._playback_times_ns(WithHF()) == [0, 100_000_000, 200_000_000]
    assert fv._playback_times_ns(NoHF()) == [0, 100_000_000, 200_000_000]


@pytest.mark.dataset
def test_playback_times_ns_accepts_non_hf_column_readers() -> None:
    from types import SimpleNamespace

    class Columns(dict):
        def select_columns(self, key: str):
            raise AssertionError("Cannot assume this reader supports HF transforms")

    dataset = SimpleNamespace(hf_dataset=Columns(timestamp=[0.125]))
    assert fv._playback_times_ns(dataset) == [125_000_000]


@pytest.mark.dataset
def test_playback_times_ns_skips_embedded_images() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    datasets = pytest.importorskip("datasets")
    pytest.importorskip("av")
    from PIL import Image

    from lerobot.datasets.io_utils import hf_transform_to_torch

    hf_dataset = datasets.Dataset.from_dict(
        {"timestamp": [0.125, 0.375], "observation.images.front": [Image.new("RGB", (2, 2))] * 2}
    ).with_transform(hf_transform_to_torch)
    with patch.object(
        datasets.Image, "decode_example", side_effect=AssertionError("Unexpected image decode")
    ):
        assert fv._playback_times_ns(SimpleNamespace(hf_dataset=hf_dataset)) == [125_000_000, 375_000_000]
    assert hf_dataset[0]["observation.images.front"].shape == (3, 2, 2)


@pytest.mark.dataset
def test_playback_times_ns_preserves_cross_column_transform() -> None:
    from types import SimpleNamespace

    datasets = pytest.importorskip("datasets")
    hf_dataset = datasets.Dataset.from_dict({"timestamp": [0.0], "corrected_time": [0.125]})
    hf_dataset.set_transform(lambda batch: {"timestamp": batch["corrected_time"]})
    dataset = SimpleNamespace(hf_dataset=hf_dataset, select_columns=hf_dataset.select_columns)
    assert fv._playback_times_ns(dataset) == [125_000_000]


def test_prediction_logs_the_first_env_on_prediction_topics(monkeypatch):
    import sys
    from types import SimpleNamespace

    import torch

    logged = {}

    class FakeChannel:
        def __init__(self, topic, **kwargs):
            self.topic = topic

        def log(self, message, **kwargs):
            logged[self.topic] = message

    monkeypatch.setitem(sys.modules, "foxglove", SimpleNamespace(Channel=FakeChannel))
    monkeypatch.setattr(fv.log_foxglove_data, "channels", {}, raising=False)
    monkeypatch.setitem(fv._IMAGE_SIZES, "/observation/images/top", (100, 200))
    monkeypatch.setattr(fv, "_log_foxglove_image", lambda topic, name, arr, **k: logged.update({topic: arr}))
    monkeypatch.setattr(
        fv, "_log_foxglove_scalars", lambda topic, values, **k: logged.update({topic: values})
    )
    monkeypatch.setattr(
        fv,
        "_log_foxglove_boxes",
        lambda topic, answer, size, log_time: logged.update({topic: (answer, size)}),
    )

    fv._log_foxglove_prediction(
        {
            "observation": {
                "observation.images.top": torch.stack([torch.zeros(3, 4, 6), torch.ones(3, 4, 6)]),
                "observation.state": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            },
            "language": {"subtask": ["reach", "grasp"]},
            "boxes": {
                "observation.images.top": [
                    {"detections": []},
                    {"detections": [{"label": "c", "bbox": [0, 0, 1, 1]}]},
                ],
                "observation.images.wrist": [{"detections": []}, {"detections": []}],  # camera never logged
            },
        },
        compress_images=False,
        log_time=0,
    )

    assert logged["/prediction/images/top"].shape == (3, 4, 6) and logged["/prediction/images/top"].max() == 0
    assert logged["/prediction/state"] == {"state_0": 1.0, "state_1": 2.0}
    assert logged["/prediction/subtask"] == {"text": "reach"}
    assert logged["/observation/images/top/prediction"] == ({"detections": []}, (100, 200))
    assert "/observation/images/wrist/prediction" not in logged


@pytest.mark.viz
def test_dataset_playback_logs_each_score_on_its_own_topic(monkeypatch):
    pytest.importorskip("foxglove")
    import threading
    import time
    from types import SimpleNamespace

    import foxglove
    import torch

    class FakeServer:
        def broadcast_time(self, time_ns):
            pass

        def broadcast_playback_state(self, state):
            pass

        def stop(self):
            pass

    class Dataset:
        repo_id = "test/dataset"
        fps = 10
        meta = SimpleNamespace(camera_keys=[], depth_keys=[], stats={}, features={})

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {"frame_index": torch.tensor(index)}

    def interrupt(seconds):
        raise KeyboardInterrupt

    logged = []
    monkeypatch.setattr(foxglove, "start_server", lambda **kwargs: FakeServer())
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    monkeypatch.setattr(threading.Thread, "join", lambda self, timeout=None: None)
    monkeypatch.setattr(time, "sleep", interrupt)
    monkeypatch.setattr(
        fv, "_log_foxglove_scalars", lambda topic, values, **k: logged.append((topic, values))
    )

    fv.serve_foxglove_dataset_playback(
        Dataset(),
        0,
        scores={
            "robometer-4b": {
                "robometer.progress": np.asarray([0.25, 0.5]),
                "robometer.success_probability": np.asarray([np.nan, 1.0]),
            }
        },
    )

    assert ("/scores/robometer-4b", {"robometer.progress": 0.25}) in logged
