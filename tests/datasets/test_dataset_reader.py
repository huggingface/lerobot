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
"""Contract tests for DatasetReader."""

import importlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from collections.abc import Callable, Iterator
from importlib.metadata import Distribution
from pathlib import Path

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets import LeRobotDataset, register_dataset_reader, storage as storage_module
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.io_utils import hf_transform_to_torch
from lerobot.datasets.storage import (
    _DATASET_READER_MODULES,
    DEFAULT_STORAGE_FORMAT,
    localize_remote_root,
)
from lerobot.utils.constants import LANGUAGE_EVENTS
from lerobot.utils.import_utils import get_safe_default_video_backend
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_REPO_ID

pytestmark = pytest.mark.dataset

# ── Loading ──────────────────────────────────────────────────────────


def test_try_load_returns_true_when_data_exists(tmp_path, lerobot_dataset_factory):
    """Given a fully written dataset, try_load() returns True."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=2, total_frames=20, use_videos=False
    )
    reader = DatasetReader(
        meta=dataset.meta,
        root=dataset.root,
        episodes=None,
        tolerance_s=1e-4,
        video_backend=get_safe_default_video_backend(),
        delta_timestamps=None,
        image_transforms=None,
    )
    assert reader.try_load() is True
    assert reader.hf_dataset is not None


def test_try_load_returns_false_when_no_data(tmp_path):
    """When only metadata exists (no data/ parquets), try_load() returns False."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    root = tmp_path / "meta_only"
    features = {"state": {"dtype": "float32", "shape": (2,), "names": None}}
    meta = LeRobotDatasetMetadata.create(
        repo_id="test/meta_only", fps=30, features=features, root=root, use_videos=False
    )

    reader = DatasetReader(
        meta=meta,
        root=meta.root,
        episodes=None,
        tolerance_s=1e-4,
        video_backend=get_safe_default_video_backend(),
        delta_timestamps=None,
        image_transforms=None,
    )
    assert reader.try_load() is False
    assert reader.hf_dataset is None


def test_load_rejects_language_columns_missing_from_metadata(tmp_path, lerobot_dataset_factory):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=10, use_videos=False
    )
    parquet_path = next((dataset.root / "data").glob("*/*.parquet"))
    table = pq.read_table(parquet_path)
    language_events = pa.array([[] for _ in range(len(table))], type=pa.list_(pa.string()))
    pq.write_table(table.append_column(LANGUAGE_EVENTS, language_events), parquet_path)

    with pytest.raises(ValueError, match=r"language feature\(s\) missing from metadata.*language_events"):
        dataset.reader.load_and_activate()


@pytest.mark.parametrize(
    ("metadata_field", "offset"),
    [("dataset_from_index", 1), ("dataset_to_index", 3), ("dataset_to_index", -3)],
)
def test_load_rejects_episode_bounds_that_disagree_with_rows(
    tmp_path, lerobot_dataset_factory, metadata_field, offset
):
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=2,
        total_frames=60,
        use_videos=False,
        delta_timestamps={"action": [0.0, 1 / DEFAULT_FPS]},
    )
    episode_value = dataset.meta.episodes[0][metadata_field] + offset
    dataset.meta.episodes = dataset.meta.episodes.map(
        lambda _episode, index: {metadata_field: episode_value} if index == 0 else {},
        with_indices=True,
        load_from_cache_file=False,
    )

    with pytest.raises(ValueError, match=r"episode 0: metadata declares rows"):
        dataset.reader.load_and_activate()


def test_load_checks_only_selected_episode_metadata_from_parquet(tmp_path, lerobot_dataset_factory):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = tmp_path / "ds"
    original_dataset = lerobot_dataset_factory(
        root=root,
        total_episodes=2,
        total_frames=60,
        use_videos=False,
        delta_timestamps={"action": [0.0, 1 / DEFAULT_FPS]},
    )
    expected_frames = original_dataset.meta.episodes[1]["length"]

    episodes_path = next((root / "meta" / "episodes").glob("*/*.parquet"))
    table = pq.read_table(episodes_path)
    to_indices = table["dataset_to_index"].to_pylist()
    to_indices[0] -= 3
    column_index = table.schema.get_field_index("dataset_to_index")
    table = table.set_column(
        column_index,
        "dataset_to_index",
        pa.array(to_indices, type=table.schema.field(column_index).type),
    )
    pq.write_table(table, episodes_path)

    # Episode 0 is corrupt on disk, but it is not part of this reader's request.
    dataset = LeRobotDataset(
        repo_id=DUMMY_REPO_ID,
        root=root,
        episodes=[1],
        delta_timestamps={"action": [0.0, 1 / DEFAULT_FPS]},
    )
    assert dataset.episodes == [1]
    assert len(dataset) == expected_frames


def test_load_rejects_video_interval_that_cannot_contain_episode_frames(tmp_path, lerobot_dataset_factory):
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=2, total_frames=60, use_videos=True
    )
    video_key = dataset.meta.video_keys[0]
    metadata_field = f"videos/{video_key}/from_timestamp"
    episode_value = dataset.meta.episodes[0][metadata_field] + 1.5
    dataset.meta.episodes = dataset.meta.episodes.map(
        lambda _episode, index: {metadata_field: episode_value} if index == 0 else {},
        with_indices=True,
        load_from_cache_file=False,
    )

    with pytest.raises(ValueError, match=rf"episode 0: video interval for {video_key} is"):
        dataset.reader.load_and_activate()


# ── Counts ───────────────────────────────────────────────────────────


def test_num_frames_without_filter(tmp_path, lerobot_dataset_factory):
    """With episodes=None, num_frames equals total_frames."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=3, total_frames=60, use_videos=False
    )
    assert dataset.reader.num_frames == dataset.meta.total_frames


def test_num_episodes_without_filter(tmp_path, lerobot_dataset_factory):
    """With episodes=None, num_episodes equals total_episodes."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=3, total_frames=60, use_videos=False
    )
    assert dataset.reader.num_episodes == dataset.meta.total_episodes


def test_num_frames_with_episode_filter(tmp_path, lerobot_dataset_factory):
    """When filtering to a subset, only those episodes' frames are counted."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=5, total_frames=100, episodes=[0, 2], use_videos=False
    )
    # Filtered frames should be less than total
    assert dataset.reader.num_frames <= dataset.meta.total_frames
    assert dataset.reader.num_episodes == 2


# ── get_item ─────────────────────────────────────────────────────────


def test_get_item_returns_expected_keys(tmp_path, lerobot_dataset_factory):
    """get_item(0) returns a dict with expected keys."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=10, use_videos=False
    )
    item = dataset.reader.get_item(0)

    # Standard keys that must always be present
    for key in ["index", "episode_index", "frame_index", "timestamp", "task_index", "task"]:
        assert key in item, f"Missing key: {key}"


def test_get_item_values_are_correct(tmp_path, lerobot_dataset_factory):
    """get_item() returns correct index and episode_index."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=2, total_frames=20, use_videos=False
    )
    item_0 = dataset.reader.get_item(0)

    assert item_0["index"].item() == 0
    assert item_0["episode_index"].item() == 0


# ── Transforms ───────────────────────────────────────────────────────


def test_image_transforms_are_applied(tmp_path, lerobot_dataset_factory):
    """When image_transforms is provided, get_item() applies it to camera keys."""
    transform_called = {"count": 0}

    def sentinel_transform(img):
        transform_called["count"] += 1
        return img

    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=1,
        total_frames=5,
        use_videos=False,
        image_transforms=sentinel_transform,
    )
    item = dataset[0]  # noqa: F841

    # Should have been called once per camera key per frame
    num_cameras = len(dataset.meta.camera_keys)
    if num_cameras > 0:
        assert transform_called["count"] >= 1


# ── File paths ───────────────────────────────────────────────────────


def test_get_episodes_file_paths_returns_data_paths(tmp_path, lerobot_dataset_factory):
    """get_episodes_file_paths() returns paths including data/ paths."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=2, total_frames=20, use_videos=False
    )
    paths = dataset.reader.get_episodes_file_paths()

    assert len(paths) > 0
    assert any("data/" in str(p) for p in paths)


def test_get_episodes_file_paths_includes_video_paths(tmp_path, lerobot_dataset_factory):
    """When dataset has video keys, file paths include video/ paths."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=2, total_frames=20, use_videos=True
    )

    if len(dataset.meta.video_keys) > 0:
        paths = dataset.reader.get_episodes_file_paths()
        assert any("video" in str(p).lower() for p in paths)


# ── Reader registry ──────────────────────────────────────────────────


class ToyDatasetReader(DatasetReader):
    def __init__(self, revision=None, token=None, **kwargs):
        super().__init__(video_backend="pyav", **kwargs)


def test_register_dataset_reader(tmp_path, lerobot_dataset_factory, monkeypatch):
    root = tmp_path / "src"
    lerobot_dataset_factory(
        root=root, total_episodes=2, total_frames=60, use_videos=False, camera_features={}
    )
    plain_item = LeRobotDataset(DUMMY_REPO_ID, root=root)[0]

    module = types.ModuleType("toyfmt_reader")
    module.DATASET_READER = ToyDatasetReader
    monkeypatch.setitem(sys.modules, "toyfmt_reader", module)
    register_dataset_reader("toyfmt", "toyfmt_reader")
    try:
        info_path = root / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        info["storage_format"] = "toyfmt"
        info_path.write_text(json.dumps(info))

        ds = LeRobotDataset(DUMMY_REPO_ID, root=root)
        assert isinstance(ds.reader, ToyDatasetReader)
        item = ds[0]
        for key, expected in plain_item.items():
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(item[key], expected, rtol=0, atol=0)

        with pytest.raises(ValueError, match="already registered"):
            register_dataset_reader("toyfmt", "some.other.module")
        with pytest.raises(ValueError, match="already registered"):
            register_dataset_reader(DEFAULT_STORAGE_FORMAT, "toyfmt_reader")

        # a format whose optional deps are missing must not block probing the others
        module.localize_root = lambda *args, **kwargs: root
        broken = types.ModuleType("broken_reader")

        def raise_import_error(*args, **kwargs):
            raise ImportError("install some-extra")

        broken.localize_root = raise_import_error
        monkeypatch.setitem(sys.modules, "broken_reader", broken)
        monkeypatch.setattr(
            "lerobot.datasets.storage._DATASET_READER_MODULES",
            {"broken": "broken_reader", "toyfmt": "toyfmt_reader"},
        )
        assert localize_remote_root(DUMMY_REPO_ID, "s3://bucket/ds") == root
    finally:
        _DATASET_READER_MODULES.pop("toyfmt", None)


# ── Reader registry: installed plugin discovery ──────────────────────


def _install(directory: Path, name: str, source: str) -> None:
    """Write an importable package with genuine installed-distribution metadata."""
    package = directory / name
    package.mkdir()
    (package / "__init__.py").write_text(textwrap.dedent(source))
    metadata = directory / f"{name}-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")


@pytest.fixture
def plugin_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., list[str]]]:
    """Install real prefixed packages and metadata on an isolated import path."""
    real_distributions = importlib.metadata.distributions
    written: set[str] = set()

    def install(*entries: tuple[str, ...], initializers: dict[str, str] | None = None) -> list[str]:
        directory = tmp_path / "installed"
        directory.mkdir()
        grouped: dict[str, list[tuple[str, str]]] = {}
        for index, (storage_format, module, *provider) in enumerate(entries):
            suffix = provider[0].replace("-", "_") if provider else f"plugin_{index}"
            name = f"lerobot_dataset_{suffix}"
            grouped.setdefault(name, []).append((storage_format, module))
        for name, claims in grouped.items():
            body = "from lerobot.datasets.storage import register_dataset_reader\n"
            for storage_format, module in claims:
                body += f"register_dataset_reader({storage_format!r}, {module!r})\n"
            _install(directory, name, (initializers or {}).get(name, body))
            written.add(name)
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.syspath_prepend(str(directory))
        importlib.invalidate_caches()
        scans: list[str] = []

        def distributions() -> list[Distribution]:
            scans.append("dataset")
            order = {name: index for index, name in enumerate(grouped)}
            return sorted(real_distributions(path=[str(directory)]), key=lambda dist: order[dist.name])

        monkeypatch.setattr(storage_module, "distributions", distributions)
        monkeypatch.setattr(storage_module, "_DATASET_READER_MODULES", dict(_DATASET_READER_MODULES))
        monkeypatch.setattr(storage_module, "_AMBIGUOUS_READER_PROVIDERS", {})
        monkeypatch.setattr(storage_module, "_PLUGINS_DISCOVERED", False)
        return scans

    yield install
    for name in written:
        sys.modules.pop(name, None)


def test_installed_plugin_serves_a_dataset(plugin_packages, tmp_path, lerobot_dataset_factory, monkeypatch):
    """An installed package's storage format loads without the caller importing it."""
    root = tmp_path / "src"
    lerobot_dataset_factory(
        root=root, total_episodes=2, total_frames=60, use_videos=False, camera_features={}
    )
    plain_item = LeRobotDataset(DUMMY_REPO_ID, root=root)[0]

    module = types.ModuleType("plugin_reader")
    module.DATASET_READER = ToyDatasetReader
    monkeypatch.setitem(sys.modules, "plugin_reader", module)
    plugin_packages(("plugfmt", "plugin_reader"))

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["storage_format"] = "plugfmt"
    info_path.write_text(json.dumps(info))

    # Note there is no register_dataset_reader() call and no import of the
    # plugin anywhere in this test: installing its package is the whole setup.
    ds = LeRobotDataset(DUMMY_REPO_ID, root=root)

    assert isinstance(ds.reader, ToyDatasetReader)
    item = ds[0]
    for key, expected in plain_item.items():
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(item[key], expected, rtol=0, atol=0)


def test_plugins_cannot_shadow_builtin_formats(plugin_packages, monkeypatch):
    """Installing a package cannot change how built-in formats are read."""
    plugin_packages(("lerobot", "hijack_reader"), ("lance", "hijack_reader"))

    storage_module._discover_plugin_readers()

    assert DEFAULT_STORAGE_FORMAT not in storage_module._DATASET_READER_MODULES
    assert storage_module._DATASET_READER_MODULES["lance"] == "lerobot.datasets.lance_backend"


def test_broken_initializer_does_not_block_the_others(plugin_packages, monkeypatch):
    """One unusable plugin is skipped; the rest still register."""
    plugin_packages(
        ("brokenfmt", "not a module path!"),
        ("goodfmt", "good_reader"),
        initializers={"lerobot_dataset_plugin_0": 'raise ValueError("broken initializer")'},
    )

    storage_module._discover_plugin_readers()

    registry = storage_module._DATASET_READER_MODULES
    assert "brokenfmt" not in registry
    assert registry["goodfmt"] == "good_reader"


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_contested_format_is_an_error_naming_every_claimant(plugin_packages, order):
    """Both scan orders report the same providers and leave unrelated readers available."""
    claims = [("contestedfmt", "a_pkg.reader", "pkg-a"), ("contestedfmt", "b_pkg.reader", "pkg-b")]
    plugin_packages(
        *(claims[i] for i in order),
        ("goodfmt", "good_reader", "pkg-c"),
        ("goodfmt", "good_reader", "pkg-d"),
    )

    with pytest.raises(ValueError) as caught:
        storage_module._reader_module("contestedfmt")

    message = str(caught.value)
    assert "contestedfmt" in message
    assert message.index("lerobot_dataset_pkg_a 1.0 -> a_pkg.reader") < message.index(
        "lerobot_dataset_pkg_b 1.0 -> b_pkg.reader"
    )
    assert "register_dataset_reader" in message
    assert storage_module._DATASET_READER_MODULES["goodfmt"] == "good_reader"


@pytest.mark.parametrize("register_first", [True, False])
def test_explicit_registration_settles_a_contested_format(plugin_packages, monkeypatch, register_first):
    """The documented way out of a conflict works whichever side of discovery it lands on."""
    scans = plugin_packages(
        ("contestedfmt", "a_pkg.reader", "pkg-a"),
        ("contestedfmt", "b_pkg.reader", "pkg-b"),
    )
    if not register_first:
        storage_module._discover_plugin_readers()  # conflict recorded first

    register_dataset_reader("contestedfmt", "a_pkg.reader")
    storage_module._discover_plugin_readers()  # the scan itself, when registration came first

    assert scans == ["dataset"]
    assert storage_module._DATASET_READER_MODULES["contestedfmt"] == "a_pkg.reader"
    assert "contestedfmt" not in storage_module._AMBIGUOUS_READER_PROVIDERS


def test_remote_probe_reaches_the_owner_past_a_broken_backend(plugin_packages, monkeypatch, tmp_path):
    """A failing probe does not prevent a later backend from localizing the root."""
    plugin_packages(("brokenfmt", "broken_reader"), ("ownerfmt", "owner_reader"))
    monkeypatch.setattr(storage_module, "_DATASET_READER_MODULES", {})
    calls = []

    def broken(*args, **kwargs):
        calls.append("broken")
        raise ValueError("bad backend")

    monkeypatch.setitem(sys.modules, "broken_reader", types.SimpleNamespace(localize_root=broken))
    monkeypatch.setitem(
        sys.modules, "owner_reader", types.SimpleNamespace(localize_root=lambda *a, **kw: tmp_path)
    )
    assert localize_remote_root(DUMMY_REPO_ID, "s3://bucket/ds") == tmp_path
    assert calls == ["broken"]


def test_remote_probe_reraises_the_first_real_backend_error(plugin_packages, monkeypatch):
    """When no backend succeeds, a real failure surfaces instead of "No dataset found"."""
    plugin_packages(
        ("missingfmt", "missing_reader"), ("deniedfmt", "denied_reader"), ("laterfmt", "later_reader")
    )
    monkeypatch.setattr(storage_module, "_DATASET_READER_MODULES", {})
    calls = []

    def probe(name, error):
        def localize_root(*args, **kwargs):
            calls.append(name)
            raise error

        return types.SimpleNamespace(localize_root=localize_root)

    monkeypatch.setitem(sys.modules, "missing_reader", probe("missing", FileNotFoundError("not mine")))
    monkeypatch.setitem(sys.modules, "denied_reader", probe("denied", PermissionError("access denied")))
    monkeypatch.setitem(sys.modules, "later_reader", probe("later", ValueError("also broken")))

    with pytest.raises(PermissionError, match="access denied") as caught:
        localize_remote_root(DUMMY_REPO_ID, "s3://bucket/ds")

    assert calls == ["missing", "denied", "later"]
    note = "\n".join(caught.value.__notes__)
    assert "- missingfmt: not mine" in note
    assert "- laterfmt: also broken" in note


def test_contested_format_does_not_block_another_owner(plugin_packages, monkeypatch, tmp_path):
    """Report skipped formats if no backend succeeds, but still try other readers."""
    plugin_packages(
        ("contestedfmt", "a_pkg.reader", "pkg-a"),
        ("contestedfmt", "b_pkg.reader", "pkg-b"),
        ("ownerfmt", "lr_probe_owner", "pkg-owner"),
    )
    monkeypatch.setattr(storage_module, "_DATASET_READER_MODULES", {})
    monkeypatch.setitem(sys.modules, "lr_probe_owner", None)
    with pytest.raises(FileNotFoundError, match="not probed.*contestedfmt") as caught:
        localize_remote_root(DUMMY_REPO_ID, "s3://bucket/ds")
    assert "register_dataset_reader" in str(caught.value)

    owner = types.SimpleNamespace(localize_root=lambda *args, **kwargs: tmp_path)
    monkeypatch.setitem(sys.modules, "lr_probe_owner", owner)
    assert localize_remote_root(DUMMY_REPO_ID, "s3://bucket/ds") == tmp_path


def test_discovery_is_safe_under_concurrent_first_use(plugin_packages, monkeypatch):
    """Threads opening datasets at once all see a fully built registry.

    Discovery is triggered by first use, so two threads reach it together. The
    scan has to finish before either reads the registry -- otherwise the thread
    that did not run it gets "Unknown storage_format" for a format that is in
    the middle of being registered.
    """
    scans = plugin_packages(("racefmt", "race_reader"))
    scanning = storage_module.distributions

    def slow_distributions():
        points = scanning()
        time.sleep(0.05)  # widen the window a correct implementation has to close
        return points

    monkeypatch.setattr(storage_module, "distributions", slow_distributions)
    monkeypatch.setitem(sys.modules, "race_reader", types.ModuleType("race_reader"))

    started = threading.Barrier(8)
    results = []

    def open_dataset():
        started.wait()
        try:
            results.append(storage_module._reader_module("racefmt"))
        except Exception as error:  # noqa: BLE001 -- the failure is the assertion
            results.append(error)

    threads = [threading.Thread(target=open_dataset) for _ in range(started.parties)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert [r for r in results if isinstance(r, Exception)] == []
    assert len(results) == started.parties
    assert len(scans) == 1  # and the scan still ran exactly once


def _run_plugin_script(directory: Path, source: str, *args: str) -> None:
    """Execute the real discovery path with no inherited module/registry state."""
    repository = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(directory), str(repository / "src"), str(repository)])
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source), *args],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_recursive_initializer_is_isolated_without_hanging(tmp_path: Path) -> None:
    """Opening a dataset inside an initializer fails safely, rather than deadlocking the scan."""
    _install(
        tmp_path,
        "lerobot_dataset_recursive",
        """
        from lerobot.datasets import storage
        storage.register_dataset_reader("reentrantfmt", "missing_backend")
        storage._reader_module("reentrantfmt")
        """,
    )
    _install(
        tmp_path,
        "lerobot_dataset_good",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("healthyfmt", "good_backend")\n',
    )
    (tmp_path / "good_backend.py").write_text("ANSWER = 42\n")
    _run_plugin_script(
        tmp_path,
        """
        from lerobot.datasets import storage
        assert storage._reader_module("healthyfmt").ANSWER == 42
        assert "reentrantfmt" not in storage._DATASET_READER_MODULES
        """,
    )


def test_installed_plugin_reads_product_dataset(tmp_path: Path, lerobot_dataset_factory) -> None:
    """A really installed plugin, found by an unpatched scan, agrees with all eight ordinary-reader samples."""
    root = tmp_path / "dataset"
    plain = lerobot_dataset_factory(
        root=root, total_episodes=1, total_frames=8, use_videos=False, camera_features={}
    )
    torch.save([plain[index] for index in range(8)], tmp_path / "expected.pt")
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["storage_format"] = "realfmt"
    info_path.write_text(json.dumps(info))
    _install(
        tmp_path,
        "lerobot_dataset_live",
        "from lerobot.datasets.storage import register_dataset_reader\n"
        'register_dataset_reader("realfmt", "live_backend")\n',
    )
    (tmp_path / "live_backend.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            from lerobot.datasets.dataset_reader import DatasetReader
            OPTIONS = []
            class Reader(DatasetReader):
                def __init__(self, revision=None, token=None, storage_options=None, **kwargs):
                    OPTIONS.append(storage_options)
                    kwargs["root"] = Path(kwargs["root"])
                    super().__init__(video_backend="pyav", **kwargs)
            DATASET_READER = Reader
            """
        )
    )
    _run_plugin_script(
        tmp_path,
        """
        import sys, torch
        from lerobot.datasets import LeRobotDataset
        root, repo_id = sys.argv[1:]
        options = {"endpoint": "https://store.example"}
        expected = torch.load("expected.pt", weights_only=True)
        dataset = LeRobotDataset(repo_id, root=root, storage_options=options)
        assert len(dataset) == 8
        for index, reference in enumerate(expected):
            actual = dataset[index]
            assert actual.keys() == reference.keys()
            for key, value in reference.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
                else:
                    assert actual[key] == value
        import live_backend
        assert live_backend.OPTIONS and all(value == options for value in live_backend.OPTIONS)
        """,
        str(root),
        DUMMY_REPO_ID,
    )


# ── Delta queries ────────────────────────────────────────────────────


def test_query_hf_dataset_matches_row_query(tmp_path, lerobot_dataset_factory):
    """Delta queries answered through cached column views match a plain row query bit for bit."""
    # A window reaching 2 frames back and 2 forward crosses the episode
    # boundaries at both ends, covering the clamped-index padding cases.
    delta_timestamps = {"action": [i / DEFAULT_FPS for i in range(-2, 3)]}
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=2,
        total_frames=20,
        use_videos=False,
        delta_timestamps=delta_timestamps,
    )
    reader = dataset.reader

    for abs_idx in range(reader.num_frames):
        ep_idx = int(reader.hf_dataset[abs_idx]["episode_index"])
        query_indices, _ = reader._get_query_indices(abs_idx, ep_idx)
        result = reader._query_hf_dataset([query_indices])[0]
        for key, q_idx in query_indices.items():
            expected = torch.stack(reader.hf_dataset[q_idx][key])
            assert torch.equal(result[key], expected)


def test_delta_query_transform_receives_only_requested_column(tmp_path, lerobot_dataset_factory):
    """During a delta query, the transform receives only the requested column.

    This is the contract that makes single-column views safe:
    hf_transform_to_torch is column-wise, so feeding it one column cannot
    change outputs. It also guarantees embedded camera images are not
    fetched and decoded when only a low-dimensional column is queried.
    """
    delta_timestamps = {"action": [i / DEFAULT_FPS for i in range(-1, 2)]}
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=1,
        total_frames=10,
        use_videos=False,
        delta_timestamps=delta_timestamps,
    )
    reader = dataset.reader
    seen_key_sets = []

    def spy_transform(items_dict):
        seen_key_sets.append(set(items_dict))
        return hf_transform_to_torch(items_dict)

    # Set the spy before the first query: column views are built lazily, so
    # they inherit it.
    reader.hf_dataset.set_transform(spy_transform)

    query_indices, _ = reader._get_query_indices(5, 0)
    reader._query_hf_dataset([query_indices])

    assert seen_key_sets, "expected the transform to be invoked"
    assert all(keys == {"action"} for keys in seen_key_sets)


def test_column_views_are_rebuilt_after_set_transform(tmp_path, lerobot_dataset_factory):
    """Cached column views must not outlive a set_transform() on hf_dataset.

    set_transform() mutates the dataset in place, so dataset identity alone
    cannot invalidate the cache: a view built under the previous transform
    would keep answering delta queries with it.
    """
    delta_timestamps = {"action": [i / DEFAULT_FPS for i in range(-1, 2)]}
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=1,
        total_frames=10,
        use_videos=False,
        delta_timestamps=delta_timestamps,
    )
    reader = dataset.reader

    query_indices, _ = reader._get_query_indices(5, 0)
    baseline = reader._query_hf_dataset([query_indices])[0]

    def doubling_transform(items_dict):
        items = hf_transform_to_torch(items_dict)
        return {key: [2 * value for value in values] for key, values in items.items()}

    reader.hf_dataset.set_transform(doubling_transform)

    result = reader._query_hf_dataset([query_indices])[0]
    assert torch.equal(result["action"], 2 * baseline["action"])
