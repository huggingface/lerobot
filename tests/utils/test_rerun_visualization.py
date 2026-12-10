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

import importlib
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rerun", reason="rerun-sdk is required (install lerobot[viz])")

from lerobot.lerobot_types import TransitionKey
from lerobot.utils.constants import OBS_STATE

pytestmark = pytest.mark.viz


@pytest.fixture
def mock_rerun(monkeypatch):
    """
    Provide a mock `rerun` module (and `rerun.blueprint` submodule) so tests don't
    depend on the real library. Also reload the module-under-test so it binds to
    this mock `rr`.
    """
    calls = []
    blueprints = []

    class DummyScalar:
        def __init__(self, value):
            # Scalars may be built from a single float or from a 1D array batch.
            self.value = value

    class DummyImage:
        def __init__(self, arr):
            self.arr = arr

        def compress(self, *a, **k):
            return self

    class DummyDepthImage:
        def __init__(self, arr, meter=None, colormap=None):
            self.arr = arr
            self.meter = meter
            self.colormap = colormap

    class DummyArchetype:
        """Stands in for TextDocument / Boxes2D / Clear: records its args."""

        def __init__(self, kind):
            self.kind = kind

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(kind=self.kind, args=args, kwargs=kwargs)

    def dummy_log(key, obj=None, **kwargs):
        # Accept either positional `obj` or keyword `entity` and record remaining kwargs.
        if obj is None and "entity" in kwargs:
            obj = kwargs.pop("entity")
        calls.append((key, obj, kwargs))

    def dummy_send_blueprint(blueprint, *a, **k):
        blueprints.append(blueprint)

    # Mock the `rerun.blueprint` submodule used to build the layout.
    dummy_rrb = SimpleNamespace(
        Spatial2DView=lambda origin=None, name=None: SimpleNamespace(
            kind="Spatial2DView", origin=origin, name=name
        ),
        TimeSeriesView=lambda name=None, contents=None: SimpleNamespace(
            kind="TimeSeriesView", name=name, contents=contents
        ),
        TextDocumentView=lambda origin=None, name=None: SimpleNamespace(
            kind="TextDocumentView", origin=origin, name=name
        ),
        Grid=lambda *views: SimpleNamespace(kind="Grid", views=list(views)),
        Blueprint=lambda root: SimpleNamespace(kind="Blueprint", root=root),
    )

    dummy_rr = SimpleNamespace(
        __name__="rerun",
        __package__="rerun",
        __spec__=SimpleNamespace(name="rerun", submodule_search_locations=None),
        Scalars=DummyScalar,
        Image=DummyImage,
        DepthImage=DummyDepthImage,
        components=SimpleNamespace(Colormap=SimpleNamespace(Viridis="viridis")),
        TextDocument=DummyArchetype("TextDocument"),
        Boxes2D=DummyArchetype("Boxes2D"),
        Clear=DummyArchetype("Clear"),
        Box2DFormat=SimpleNamespace(XYXY="xyxy"),
        log=dummy_log,
        send_blueprint=dummy_send_blueprint,
        init=lambda *a, **k: None,
        spawn=lambda *a, **k: None,
        blueprint=dummy_rrb,
    )

    # Inject fake modules into sys.modules (both `rerun` and `rerun.blueprint`).
    monkeypatch.setitem(sys.modules, "rerun", dummy_rr)
    monkeypatch.setitem(sys.modules, "rerun.blueprint", dummy_rrb)

    # Now import and reload the module under test, to bind to our rerun mock
    import lerobot.utils.rerun_visualization as rv

    importlib.reload(rv)

    # Expose the reloaded module, the call recorder and the captured blueprints
    yield rv, calls, blueprints


def _keys(calls):
    """Helper to extract just the keys logged to rr.log"""
    return [k for (k, _obj, _kw) in calls]


def _obj_for(calls, key):
    """Find the first object logged under a given key."""
    for k, obj, _kw in calls:
        if k == key:
            return obj
    raise KeyError(f"Key {key} not found in calls: {calls}")


def _kwargs_for(calls, key):
    for k, _obj, kw in calls:
        if k == key:
            return kw
    raise KeyError(f"Key {key} not found in calls: {calls}")


def _views_by_kind(blueprint, kind):
    """Return the views of a given kind from the (single) blueprint's grid."""
    return [v for v in blueprint.root.views if v.kind == kind]


def test_log_rerun_data_envtransition_scalars_and_image(mock_rerun):
    rv, calls, blueprints = mock_rerun

    # Build EnvTransition dict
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

    # We expect:
    # - observation.state.temperature -> Scalars
    # - observation.camera -> Image (HWC) with static=True
    # - action.throttle -> Scalars
    # - action.vector -> single Scalars batch (no per-element suffix)
    expected_keys = {
        f"{OBS_STATE}.temperature",
        "observation.camera",
        "action.throttle",
        "action.vector",
    }
    assert set(_keys(calls)) == expected_keys

    # Check scalar types and values
    temp_obj = _obj_for(calls, f"{OBS_STATE}.temperature")
    assert type(temp_obj).__name__ == "DummyScalar"
    assert float(temp_obj.value) == pytest.approx(25.0)

    throttle_obj = _obj_for(calls, "action.throttle")
    assert type(throttle_obj).__name__ == "DummyScalar"
    assert float(throttle_obj.value) == pytest.approx(0.7)

    # 1D vector logged as a single batched Scalars under one entity path
    vec = _obj_for(calls, "action.vector")
    assert type(vec).__name__ == "DummyScalar"
    np.testing.assert_allclose(np.asarray(vec.value), [1.0, 2.0])

    # Check image handling: CHW -> HWC
    img_obj = _obj_for(calls, "observation.camera")
    assert type(img_obj).__name__ == "DummyImage"
    assert img_obj.arr.shape == (10, 20, 3)  # transposed
    assert _kwargs_for(calls, "observation.camera").get("static", False) is True  # static=True for images

    # A blueprint should have been built and sent exactly once, and cached on the function.
    assert len(blueprints) == 1
    assert rv.log_rerun_data.blueprint is blueprints[0]

    bp = blueprints[0]
    # One spatial view per image path
    spatial_views = _views_by_kind(bp, "Spatial2DView")
    assert {v.origin for v in spatial_views} == {"observation.camera"}

    # One time-series view each for observation and action scalars
    ts_views = {v.name: v for v in _views_by_kind(bp, "TimeSeriesView")}
    assert set(ts_views) == {"observation", "action"}
    assert ts_views["observation"].contents == [f"{OBS_STATE}.temperature"]
    assert ts_views["action"].contents == ["action.throttle", "action.vector"]


def test_log_rerun_data_plain_list_ordering_and_prefixes(mock_rerun):
    rv, calls, blueprints = mock_rerun

    # First dict without prefixes treated as observation
    # Second dict without prefixes treated as action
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

    # Extract observation and action data from list like the old function logic did
    # First dict was treated as observation, second as action
    rv.log_rerun_data(observation=obs_plain, action=act_plain)

    # Expected keys with auto-prefixes. The 1D vector is a single batched Scalars.
    expected = {
        "observation.temp",
        "observation.img",
        "action.throttle",
        "action.vec",
    }
    logged = set(_keys(calls))
    assert logged == expected

    # Scalars
    t = _obj_for(calls, "observation.temp")
    assert type(t).__name__ == "DummyScalar"
    assert float(t.value) == pytest.approx(1.5)

    throttle = _obj_for(calls, "action.throttle")
    assert type(throttle).__name__ == "DummyScalar"
    assert float(throttle.value) == pytest.approx(0.3)

    # Image stays HWC
    img = _obj_for(calls, "observation.img")
    assert type(img).__name__ == "DummyImage"
    assert img.arr.shape == (5, 6, 3)
    assert _kwargs_for(calls, "observation.img").get("static", False) is True

    # Vector logged as a single batched Scalars under one entity path
    vec = _obj_for(calls, "action.vec")
    assert type(vec).__name__ == "DummyScalar"
    np.testing.assert_allclose(np.asarray(vec.value), [9, 8, 7])

    # Blueprint sent once with the expected view layout
    assert len(blueprints) == 1
    bp = blueprints[0]
    spatial_views = _views_by_kind(bp, "Spatial2DView")
    assert {v.origin for v in spatial_views} == {"observation.img"}
    ts_views = {v.name: v for v in _views_by_kind(bp, "TimeSeriesView")}
    assert ts_views["observation"].contents == ["observation.temp"]
    assert ts_views["action"].contents == ["action.throttle", "action.vec"]


def test_log_rerun_data_kwargs_only(mock_rerun):
    rv, calls, blueprints = mock_rerun

    rv.log_rerun_data(
        observation={"observation.temp": 10.0, "observation.gray": np.zeros((8, 8, 1), dtype=np.uint8)},
        action={"action.a": 1.0},
    )

    keys = set(_keys(calls))
    assert "observation.temp" in keys
    assert "observation.gray" in keys
    assert "action.a" in keys

    temp = _obj_for(calls, "observation.temp")
    assert type(temp).__name__ == "DummyScalar"
    assert float(temp.value) == pytest.approx(10.0)

    img = _obj_for(calls, "observation.gray")
    assert type(img).__name__ == "DummyDepthImage"  # single-channel -> DepthImage
    assert img.arr.shape == (8, 8, 1)  # remains HWC
    assert _kwargs_for(calls, "observation.gray").get("static", False) is True

    a = _obj_for(calls, "action.a")
    assert type(a).__name__ == "DummyScalar"
    assert float(a.value) == pytest.approx(1.0)

    # Blueprint sent once, with a spatial view for the image and time-series views for scalars
    assert len(blueprints) == 1
    bp = blueprints[0]
    assert {v.origin for v in _views_by_kind(bp, "Spatial2DView")} == {"observation.gray"}
    ts_views = {v.name: v for v in _views_by_kind(bp, "TimeSeriesView")}
    assert ts_views["observation"].contents == ["observation.temp"]
    assert ts_views["action"].contents == ["action.a"]


def test_log_rerun_data_blueprint_sent_only_once(mock_rerun):
    """The blueprint is built from the first call and not resent on subsequent calls."""
    rv, calls, blueprints = mock_rerun

    rv.log_rerun_data(observation={"temp": 1.0}, action={"a": 2.0})
    assert len(blueprints) == 1
    first_blueprint = rv.log_rerun_data.blueprint

    rv.log_rerun_data(observation={"temp": 3.0}, action={"a": 4.0})
    # Still only one blueprint, and the cached one is unchanged.
    assert len(blueprints) == 1
    assert rv.log_rerun_data.blueprint is first_blueprint


# ---------------------------------------------------------------------------
# Policy prediction
# ---------------------------------------------------------------------------


def test_log_rerun_prediction_named_after_what_it_predicts(mock_rerun):
    rv, calls, blueprints = mock_rerun
    import torch

    # A predicted camera frame (BCHW tensor) and a predicted subtask, for one env.
    rv.log_rerun_data(
        observation={"temp": 1.0},
        prediction={
            "observation": {"observation.images.top": torch.zeros(1, 3, 4, 6, dtype=torch.uint8)},
            "language": {"subtask": ["grasp the cube"]},
        },
    )

    assert _obj_for(calls, "prediction.subtask").args == ("grasp the cube",)
    assert _obj_for(calls, "prediction.images.top").arr.shape == (4, 6, 3)  # CHW -> HWC
    assert _kwargs_for(calls, "prediction.images.top")["static"] is True

    bp = blueprints[-1]
    assert {v.origin for v in _views_by_kind(bp, "Spatial2DView")} == {"prediction.images.top"}
    assert {v.origin for v in _views_by_kind(bp, "TextDocumentView")} == {"prediction.subtask"}
    assert {v.name for v in _views_by_kind(bp, "TimeSeriesView")} == {"observation"}


def test_log_rerun_shows_the_first_env_of_a_batched_prediction(mock_rerun):
    rv, calls, _ = mock_rerun
    import torch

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

    assert _obj_for(calls, "prediction.images.top").arr.max() == 0  # env 0's frame
    np.testing.assert_allclose(_obj_for(calls, "prediction.state").value, [1.0])  # env 0's state
    assert _obj_for(calls, "prediction.subtask").args == ("reach",)
    assert _obj_for(calls, "observation.top/prediction").kwargs["labels"] == ["env0"]


def test_log_rerun_predicted_boxes_draw_over_their_camera(mock_rerun):
    rv, calls, _ = mock_rerun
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

    boxes = _obj_for(calls, "observation.top/prediction")
    assert boxes.kind == "Boxes2D"
    np.testing.assert_allclose(boxes.kwargs["array"], [[20.0, 20.0, 100.0, 100.0]])  # fractions -> pixels
    assert boxes.kwargs["labels"] == ["cube"]

    # No detections clears the boxes.
    rv.log_rerun_data(prediction={"boxes": {"observation.images.top": [{"detections": []}]}})
    assert calls[-1][0] == "observation.top/prediction" and calls[-1][1].kind == "Clear"


def test_log_rerun_predicted_boxes_without_camera_are_skipped(mock_rerun):
    rv, calls, _ = mock_rerun
    answer = {"detections": [{"label": "cube", "bbox": [0.0, 0.0, 1.0, 1.0]}]}
    rv.log_rerun_data(prediction={"boxes": {"observation.images.wrist": [answer]}})
    assert calls == []


def test_log_rerun_blueprint_grows_with_a_late_prediction(mock_rerun):
    rv, _, blueprints = mock_rerun
    rv.log_rerun_data(observation={"temp": 1.0})
    rv.log_rerun_data(observation={"temp": 2.0})
    assert len(blueprints) == 1

    # The first chunk's prediction arrives later: the layout is re-sent with a panel for it, once.
    rv.log_rerun_data(observation={"temp": 3.0}, prediction={"language": {"subtask": ["reach"]}})
    rv.log_rerun_data(observation={"temp": 4.0}, prediction={"language": {"subtask": ["grasp"]}})
    assert len(blueprints) == 2
    assert {v.origin for v in _views_by_kind(blueprints[-1], "TextDocumentView")} == {"prediction.subtask"}
    assert _views_by_kind(blueprints[-1], "TimeSeriesView")[0].contents == ["observation.temp"]


# ---------------------------------------------------------------------------
# Real rerun-sdk
# ---------------------------------------------------------------------------


def test_log_rerun_data_with_the_real_sdk(tmp_path):
    """Logs a control loop with the installed `rerun-sdk`, not a mock, and checks the `.rrd` it wrote.

    `rerun-sdk` has no upper bound, so this is what catches a release that breaks `log_rerun_data`.
    """
    import rerun as rr
    import torch
    from rerun.chunk import RrdReader

    import lerobot.utils.rerun_visualization as rv

    # Clear the module state (cached blueprint, image sizes) left by earlier tests.
    importlib.reload(rv)

    rrd = tmp_path / "control_loop.rrd"
    recording = rr.RecordingStream("lerobot_test_real_rerun")
    recording.save(rrd)
    # Raise on SDK errors, which would otherwise only be logged.
    strict = rr.strict_mode()
    rr.set_strict_mode(True)
    rng = np.random.default_rng(0)
    try:
        with recording:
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
                                {
                                    "detections": [{"bbox": [0.1, 0.1, 0.5, 0.5], "label": "cube"}]
                                    if step < 2
                                    else []
                                }
                            ]
                        },
                    },
                )
    finally:
        rr.set_strict_mode(strict)
        recording.disconnect()  # Flushes and closes the file.

    reader = RrdReader(rrd)
    rows: Counter[str] = Counter()
    for chunk in reader.stream():
        rows[chunk.entity_path] += chunk.num_rows

    expected = {
        "/observation.temperature",
        "/observation.state",
        "/observation.front",
        "/observation.wrist",
        "/observation.depth",
        "/observation.front/prediction",
        "/action.gripper",
        "/action.joints",
        "/prediction.state",
        "/prediction.subtask",
    }
    assert not [entity for entity in sorted(expected) if rows[entity] == 0], dict(rows)
    assert reader.blueprints(), "log_rerun_data did not send a blueprint"
