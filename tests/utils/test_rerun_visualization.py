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

"""Tests for `lerobot.utils.rerun_visualization`, run against the installed `rerun-sdk`.

Each test logs into a real recording saved to an `.rrd` file, and checks what Rerun stored in it.
The `viz` extra allows `rerun-sdk` releases that are not out yet, so these tests are what catch a release
that breaks `log_rerun_data`: the daily latest-deps job runs them against each new one.
"""

import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("rerun", reason="rerun-sdk is required (install lerobot[viz])")

import rerun as rr
import torch
from rerun.chunk import RrdReader

import lerobot.utils.rerun_visualization as rv
from lerobot.lerobot_types import TransitionKey
from lerobot.utils.constants import OBS_STATE

pytestmark = pytest.mark.viz


@dataclass(frozen=True)
class Row:
    """One row logged to an entity."""

    archetype: str  # e.g. "Scalars", "Image", "DepthImage"
    static: bool
    # Each component's batch of instances, by field name: `{"scalars": [1.5]}` for `rr.Scalars(1.5)`.
    components: dict[str, Any]


@dataclass(frozen=True)
class View:
    """One view of a blueprint that was sent."""

    kind: str  # Rerun's view class: "2D", "TimeSeries" or "TextDocument"
    name: str
    origin: str
    contents: list[str]


class Recording:
    """The recording a test logs into, read back from its `.rrd` file."""

    def __init__(self, path: Path, stream: rr.RecordingStream):
        self._path = path
        self._stream = stream

    def _reader(self) -> RrdReader:
        self._stream.flush()
        return RrdReader(self._path)

    def rows(self) -> dict[str, list[Row]]:
        """The rows of each entity (named as logged, without a leading `/`), in the order they were logged."""
        logged = []
        with warnings.catch_warnings():
            # The file is still being written, so it has no footer yet, which the reader warns about.
            warnings.simplefilter("ignore")
            for chunk in self._reader().stream():
                entity = chunk.entity_path.removeprefix("/")
                if entity.startswith("__"):  # Recording properties, not logged by LeRobot.
                    continue
                batch = chunk.to_record_batch()
                columns = [name for name in batch.schema.names if ":" in name]  # "Scalars:scalars"
                archetype = columns[0].split(":")[0]
                # Row ids increase with each log call, so they put rows from different chunks in order.
                for i, row_id in enumerate(batch.column("rerun.controls.RowId").to_pylist()):
                    components = {name.split(":")[1]: batch.column(name)[i].as_py() for name in columns}
                    logged.append((row_id, entity, Row(archetype, chunk.is_static, components)))

        rows: dict[str, list[Row]] = {}
        for _, entity, row in sorted(logged, key=lambda logged_row: logged_row[0]):
            rows.setdefault(entity, []).append(row)
        return rows

    def blueprints(self) -> list[list[View]]:
        """The views of each blueprint that was sent, in the order they were sent."""
        sent = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reader = self._reader()
            # Each `send_blueprint` writes a blueprint store of its own.
            for store in reader.blueprints():
                values = {}
                row_ids = []
                for chunk in reader.stream(store=store):
                    batch = chunk.to_record_batch()
                    row_ids += batch.column("rerun.controls.RowId").to_pylist()
                    for name in batch.schema.names:
                        if ":" in name:
                            values[chunk.entity_path.strip("/"), name] = batch.column(name)[-1].as_py()

                # LeRobot's blueprint is a single grid, which lists its views in order.
                view_ids = next(
                    ids for (_, name), ids in values.items() if name == "ContainerBlueprint:contents"
                )
                views = [
                    View(
                        kind=values[view_id, "ViewBlueprint:class_identifier"][0],
                        name=values[view_id, "ViewBlueprint:display_name"][0],
                        origin=values[view_id, "ViewBlueprint:space_origin"][0],
                        contents=values.get((f"{view_id}/ViewContents", "ViewContents:query"), []),
                    )
                    for view_id in view_ids
                ]
                sent.append((min(row_ids), views))

        # The reader does not list the stores in the order they were sent, but their row ids are.
        return [views for _, views in sorted(sent, key=lambda store: store[0])]


@pytest.fixture
def recording(tmp_path: Path) -> Iterator[Recording]:
    """A recording that `log_rerun_data` logs into, with Rerun's strict mode on."""
    # Forget the blueprint and image sizes of earlier tests, as `init_rerun` does for a new session.
    rv.log_rerun_data.blueprint = None  # type: ignore[attr-defined]
    rv.log_rerun_data.blueprint_paths = None  # type: ignore[attr-defined]
    rv._IMAGE_SIZES.clear()

    path = tmp_path / "recording.rrd"
    stream = rr.RecordingStream("lerobot_test")
    stream.save(path)
    strict = rr.strict_mode()
    rr.set_strict_mode(True)  # Raise on SDK errors, which Rerun otherwise only logs.
    try:
        with stream:
            yield Recording(path, stream)
    finally:
        rr.set_strict_mode(strict)
        stream.disconnect()


def _only(rows: dict[str, list[Row]], entity: str) -> Row:
    """The single row logged to `entity`."""
    (row,) = rows[entity]
    return row


def _image_size(row: Row) -> tuple[int, int]:
    """(height, width) of an `Image` or `DepthImage` row."""
    image_format = row.components["format"][0]
    return image_format["height"], image_format["width"]


def _boxes_xyxy(row: Row) -> np.ndarray:
    """The boxes of a `Boxes2D` row, as (x_min, y_min, x_max, y_max)."""
    centers = np.asarray(row.components["centers"])
    half_sizes = np.asarray(row.components["half_sizes"])
    return np.hstack([centers - half_sizes, centers + half_sizes])


def _views(views: list[View], kind: str) -> list[View]:
    return [view for view in views if view.kind == kind]


def test_log_rerun_data_envtransition_scalars_and_image(recording):
    obs = {
        f"{OBS_STATE}.temperature": np.float32(25.0),
        # CHW image should be converted to HWC for rr.Image
        "observation.camera": np.zeros((3, 10, 20), dtype=np.uint8),
    }
    act = {
        "action.throttle": 0.7,
        # 1D array should be logged as a single Scalars batch under one entity path
        "action.vector": np.array([1.0, 2.0], dtype=np.float32),
    }
    transition = {
        TransitionKey.OBSERVATION: obs,
        TransitionKey.ACTION: act,
    }

    # Extract observation and action data from transition like in the real call sites
    obs_data = transition.get(TransitionKey.OBSERVATION, {})
    action_data = transition.get(TransitionKey.ACTION, {})
    rv.log_rerun_data(observation=obs_data, action=action_data)

    rows = recording.rows()
    assert set(rows) == {f"{OBS_STATE}.temperature", "observation.camera", "action.throttle", "action.vector"}

    temp = _only(rows, f"{OBS_STATE}.temperature")
    assert temp.archetype == "Scalars"
    assert not temp.static
    assert temp.components["scalars"] == pytest.approx([25.0])

    throttle = _only(rows, "action.throttle")
    assert throttle.archetype == "Scalars"
    assert throttle.components["scalars"] == pytest.approx([0.7])

    # 1D vector logged as a single batched Scalars under one entity path
    vector = _only(rows, "action.vector")
    assert vector.archetype == "Scalars"
    assert vector.components["scalars"] == pytest.approx([1.0, 2.0])

    # Images are static and CHW is transposed to HWC
    camera = _only(rows, "observation.camera")
    assert camera.archetype == "Image"
    assert camera.static
    assert _image_size(camera) == (10, 20)

    # A blueprint should have been built and sent exactly once, and cached on the function.
    blueprints = recording.blueprints()
    assert len(blueprints) == 1
    assert rv.log_rerun_data.blueprint is not None

    views = blueprints[0]
    # One spatial view per image path
    assert {v.origin for v in _views(views, "2D")} == {"observation.camera"}
    # One time-series view each for observation and action scalars
    assert {v.name: v.contents for v in _views(views, "TimeSeries")} == {
        "observation": [f"{OBS_STATE}.temperature"],
        "action": ["action.throttle", "action.vector"],
    }


def test_log_rerun_data_plain_list_ordering_and_prefixes(recording):
    # Keys without a prefix get "observation." or "action." depending on the dict they are in.
    obs_plain = {
        "temp": 1.5,
        # Already HWC image => should stay as-is
        "img": np.zeros((5, 6, 3), dtype=np.uint8),
        "none": None,  # should be skipped
    }
    act_plain = {
        "throttle": 0.3,
        "vec": np.array([9, 8, 7], dtype=np.float32),
    }

    rv.log_rerun_data(observation=obs_plain, action=act_plain)

    # Expected keys with auto-prefixes. The 1D vector is a single batched Scalars.
    rows = recording.rows()
    assert set(rows) == {"observation.temp", "observation.img", "action.throttle", "action.vec"}

    assert _only(rows, "observation.temp").components["scalars"] == pytest.approx([1.5])
    assert _only(rows, "action.throttle").components["scalars"] == pytest.approx([0.3])
    assert _only(rows, "action.vec").components["scalars"] == pytest.approx([9, 8, 7])

    # Image stays HWC
    img = _only(rows, "observation.img")
    assert img.archetype == "Image"
    assert img.static
    assert _image_size(img) == (5, 6)

    # Blueprint sent once with the expected view layout
    blueprints = recording.blueprints()
    assert len(blueprints) == 1
    views = blueprints[0]
    assert {v.origin for v in _views(views, "2D")} == {"observation.img"}
    assert {v.name: v.contents for v in _views(views, "TimeSeries")} == {
        "observation": ["observation.temp"],
        "action": ["action.throttle", "action.vec"],
    }


def test_log_rerun_data_kwargs_only(recording):
    rv.log_rerun_data(
        observation={"observation.temp": 10.0, "observation.gray": np.zeros((8, 8, 1), dtype=np.uint8)},
        action={"action.a": 1.0},
    )

    rows = recording.rows()
    assert set(rows) == {"observation.temp", "observation.gray", "action.a"}

    assert _only(rows, "observation.temp").components["scalars"] == pytest.approx([10.0])
    assert _only(rows, "action.a").components["scalars"] == pytest.approx([1.0])

    gray = _only(rows, "observation.gray")
    assert gray.archetype == "DepthImage"  # single-channel -> DepthImage
    assert gray.static
    assert _image_size(gray) == (8, 8)

    # Blueprint sent once, with a spatial view for the image and time-series views for scalars
    blueprints = recording.blueprints()
    assert len(blueprints) == 1
    views = blueprints[0]
    assert {v.origin for v in _views(views, "2D")} == {"observation.gray"}
    assert {v.name: v.contents for v in _views(views, "TimeSeries")} == {
        "observation": ["observation.temp"],
        "action": ["action.a"],
    }


def test_log_rerun_data_depth_unit_follows_the_frame_type(recording):
    rv.log_rerun_data(
        observation={
            "millimeters": np.zeros((4, 4, 1), dtype=np.uint16),
            "meters": np.zeros((4, 4, 1), dtype=np.float32),
        }
    )

    rows = recording.rows()
    assert _only(rows, "observation.millimeters").components["meter"] == pytest.approx([1000.0])
    assert _only(rows, "observation.meters").components["meter"] == pytest.approx([1.0])


def test_log_rerun_data_compressed_images_are_encoded(recording):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    rv.log_rerun_data(observation={"front": image}, compress_images=True)

    front = _only(recording.rows(), "observation.front")
    assert front.archetype == "EncodedImage"
    assert front.static
    assert front.components["media_type"] == ["image/jpeg"]


def test_log_rerun_data_blueprint_sent_only_once(recording):
    """The blueprint is built from the first call and not resent on subsequent calls."""
    rv.log_rerun_data(observation={"temp": 1.0}, action={"a": 2.0})
    assert len(recording.blueprints()) == 1
    first_blueprint = rv.log_rerun_data.blueprint

    rv.log_rerun_data(observation={"temp": 3.0}, action={"a": 4.0})
    # Still only one blueprint, and the cached one is unchanged.
    assert len(recording.blueprints()) == 1
    assert rv.log_rerun_data.blueprint is first_blueprint
    assert [row.components["scalars"] for row in recording.rows()["observation.temp"]] == [[1.0], [3.0]]


# ---------------------------------------------------------------------------
# Policy prediction
# ---------------------------------------------------------------------------


def test_log_rerun_prediction_named_after_what_it_predicts(recording):
    # A predicted camera frame (BCHW tensor) and a predicted subtask, for one env.
    rv.log_rerun_data(
        observation={"temp": 1.0},
        prediction={
            "observation": {"observation.images.top": torch.zeros(1, 3, 4, 6, dtype=torch.uint8)},
            "language": {"subtask": ["grasp the cube"]},
        },
    )

    rows = recording.rows()
    subtask = _only(rows, "prediction.subtask")
    assert subtask.archetype == "TextDocument"
    assert subtask.components["text"] == ["grasp the cube"]
    top = _only(rows, "prediction.images.top")
    assert top.archetype == "Image"
    assert top.static
    assert _image_size(top) == (4, 6)  # CHW -> HWC

    (views,) = recording.blueprints()
    assert {v.origin for v in _views(views, "2D")} == {"prediction.images.top"}
    assert {v.origin for v in _views(views, "TextDocument")} == {"prediction.subtask"}
    assert {v.name for v in _views(views, "TimeSeries")} == {"observation"}


def test_log_rerun_shows_the_first_env_of_a_batched_prediction(recording):
    frames = torch.stack([torch.zeros(3, 4, 6), torch.ones(3, 4, 6)]).to(torch.uint8)
    rv.log_rerun_data(
        observation={"top": np.zeros((100, 200, 3), dtype=np.uint8)},
        prediction={
            "observation": {
                "observation.images.top": frames,
                "observation.state": torch.tensor([[1.0], [2.0]]),
            },
            "language": {"subtask": ["reach", "grasp"]},
            "boxes": {
                "observation.images.top": [
                    {"detections": [{"label": "env0", "bbox": [0.0, 0.0, 0.5, 0.5]}]},
                    {"detections": [{"label": "env1", "bbox": [0.5, 0.5, 1.0, 1.0]}]},
                ]
            },
        },
    )

    rows = recording.rows()
    assert np.max(_only(rows, "prediction.images.top").components["buffer"][0]) == 0  # env 0's frame
    assert _only(rows, "prediction.state").components["scalars"] == pytest.approx([1.0])  # env 0's state
    assert _only(rows, "prediction.subtask").components["text"] == ["reach"]
    assert _only(rows, "observation.top/prediction").components["labels"] == ["env0"]


def test_log_rerun_predicted_boxes_draw_over_their_camera(recording):
    # Robot camera "top" (logged as observation.top), referenced by its feature key; spatial
    # answers follow the annotation VQA schema.
    rv.log_rerun_data(
        observation={"top": np.zeros((100, 200, 3), dtype=np.uint8)},
        prediction={
            "boxes": {
                "observation.images.top": [{"detections": [{"label": "cube", "bbox": [0.1, 0.2, 0.5, 1.0]}]}]
            }
        },
    )

    boxes = _only(recording.rows(), "observation.top/prediction")
    assert boxes.archetype == "Boxes2D"
    assert boxes.static
    np.testing.assert_allclose(_boxes_xyxy(boxes), [[20.0, 20.0, 100.0, 100.0]])  # fractions -> pixels
    assert boxes.components["labels"] == ["cube"]

    # No detections clears the boxes.
    rv.log_rerun_data(prediction={"boxes": {"observation.images.top": [{"detections": []}]}})
    cleared = recording.rows()["observation.top/prediction"][-1]
    assert cleared.archetype == "Clear"
    assert cleared.components["is_recursive"] == [False]


def test_log_rerun_predicted_boxes_without_camera_are_skipped(recording):
    answer = {"detections": [{"label": "cube", "bbox": [0.0, 0.0, 1.0, 1.0]}]}
    rv.log_rerun_data(prediction={"boxes": {"observation.images.wrist": [answer]}})
    assert recording.rows() == {}
    assert recording.blueprints() == []


def test_log_rerun_blueprint_grows_with_a_late_prediction(recording):
    rv.log_rerun_data(observation={"temp": 1.0})
    rv.log_rerun_data(observation={"temp": 2.0})
    assert len(recording.blueprints()) == 1

    # The first chunk's prediction arrives later: the layout is re-sent with a panel for it, once.
    rv.log_rerun_data(observation={"temp": 3.0}, prediction={"language": {"subtask": ["reach"]}})
    rv.log_rerun_data(observation={"temp": 4.0}, prediction={"language": {"subtask": ["grasp"]}})
    blueprints = recording.blueprints()
    assert len(blueprints) == 2
    assert {v.origin for v in _views(blueprints[-1], "TextDocument")} == {"prediction.subtask"}
    assert _views(blueprints[-1], "TimeSeries")[0].contents == ["observation.temp"]


def test_log_rerun_data_control_loop(recording):
    """A few steps of a control loop, with every kind of data `lerobot-record` and `lerobot-eval` log."""
    rng = np.random.default_rng(0)
    for step in range(3):
        rv.log_rerun_data(
            observation={
                "temperature": 20.0 + step,
                "state": rng.random(6, dtype=np.float32),
                "front": rng.integers(0, 255, (48, 64, 3), dtype=np.uint8),
                "wrist": rng.integers(0, 255, (3, 48, 64), dtype=np.uint8),
                "depth": rng.integers(0, 2000, (48, 64, 1), dtype=np.uint16),
            },
            action={"gripper": 0.5, "joints": rng.random(6, dtype=np.float32)},
            compress_images=step % 2 == 1,
            prediction={
                "observation": {OBS_STATE: torch.rand(1, 6)},
                "language": {"subtask": ["pick up the cube"]},
                # No detections on the last step, which logs a `Clear`.
                "boxes": {
                    "observation.images.front": [
                        {"detections": [{"bbox": [0.1, 0.1, 0.5, 0.5], "label": "cube"}] if step < 2 else []}
                    ]
                },
            },
        )

    rows = recording.rows()
    assert {entity: len(entity_rows) for entity, entity_rows in rows.items()} == {
        "observation.temperature": 3,
        "observation.state": 3,
        "observation.front": 3,
        "observation.wrist": 3,
        "observation.depth": 3,
        "observation.front/prediction": 3,
        "action.gripper": 3,
        "action.joints": 3,
        "prediction.state": 3,
        "prediction.subtask": 3,
    }
    assert [row.archetype for row in rows["observation.front"]] == ["Image", "EncodedImage", "Image"]
    assert [row.archetype for row in rows["observation.front/prediction"]] == ["Boxes2D", "Boxes2D", "Clear"]
    assert len(recording.blueprints()) == 1
