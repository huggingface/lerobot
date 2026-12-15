# 用途  用合成索引验证示教阶段、原片归属、裁剪和 ACT 跨集检查。
# 环境  在仓库根目录激活装有 dataset 和 pytest 的 dualarmlab 环境。
# 入口  用 pytest 运行，无需准备数据集。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_dataset_check.py
# 说明  仅在 pytest 临时目录写合成清单，不打开设备或启动训练。
"""Offline regression tests for the single-block ACT index audit."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.DualArmLab import dataset_check as qc, so101

pytestmark = pytest.mark.dataset

SAMPLE = Path(__file__).resolve().parents[2] / "examples/DualArmLab/act_qc"


@pytest.fixture
def manifest() -> dict[str, Any]:
    return json.loads((SAMPLE / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture
def frames() -> list[dict[str, str]]:
    with (SAMPLE / "frames.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_frames(tmp_path: Path, frames: list[dict[str, str]]) -> Path:
    path = tmp_path / "frames.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    return path


def errors(manifest: dict, path: Path = SAMPLE / "frames.csv") -> set[str]:
    return {e["code"] for e in qc.audit(manifest, path, 3).issues}


def test_distinct_episode_zero_and_legal_shared_layout(manifest: dict) -> None:
    # Both train and validation may use P1/B1. Source keys include the dataset.
    report = qc.audit(manifest, SAMPLE / "frames.csv", 30)
    assert report.issues == []
    assert not report.warnings
    assert (report.episodes, report.clips, report.annotations) == (3, 3, 1)
    assert report.frames_by_source == {"real": 12, "sim": 7}
    assert report.windows == 19
    assert report.padded_steps == 19 * 30 - (21 + 28 + 21)
    assert qc.audit(manifest, SAMPLE / "frames.csv", 1).padded_steps == 0


def test_readme_inclusive_42_to_218(tmp_path: Path, manifest: dict, frames: list[dict]) -> None:
    raw, clip = manifest["episodes"][0], manifest["clips"][0]
    raw.update(S=42, G=57, L=65, B=160, R=190, E=218, total_frames=219)
    clip["dataset_to_index"] = 177
    rows = [
        {**frames[0], "index": i, "frame_index": i, "top": f, "wrist": f, "state": f, "action": f}
        for i, f in enumerate(range(42, 219))
    ]
    report = qc.audit({"episodes": [raw], "clips": [clip]}, write_frames(tmp_path, rows), 30)
    assert report.issues == []
    assert "未同时提供训练和验证片段" in report.warnings[0]
    assert report.windows == 177
    assert report.padded_steps == sum(range(30))


@pytest.mark.parametrize(
    ("event", "value"),
    [
        ("S", -1),
        ("G", 1),
        ("L", 2),
        ("B", 2),
        ("R", 4),
        ("E", 5),
        ("E", 9),
        ("B", 4.0),
        ("S", True),
        ("G", None),
        ("total_frames", 0),
        ("episode_index", -1),
    ],
)
def test_invalid_events(manifest: dict, event: str, value: object) -> None:
    manifest["episodes"][0][event] = value
    assert errors(manifest) & {"stage_order", "invalid_episode"}


def test_missing_event_and_wrong_workbook_purpose(manifest: dict) -> None:
    del manifest["episodes"][0]["R"]
    manifest["episodes"][1]["trial_id"] = "PIL02"
    assert errors(manifest) >= {"invalid_episode", "trial_split"}


@pytest.mark.parametrize("size", [0, -1, True, 2.5])
def test_invalid_chunk_size(manifest: dict, size: Any) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        qc.audit(manifest, SAMPLE / "frames.csv", size)


def test_incomplete_frame_data(tmp_path: Path, manifest: dict, frames: list[dict]) -> None:
    frames[1]["action"] = ""
    with pytest.raises(ValueError, match="第 3 行 action"):
        qc.audit(manifest, write_frames(tmp_path, frames), 3)
    frames[0]["action_indices"] = "[0,1,2]"
    with pytest.raises(ValueError, match="action_is_pad"):
        qc.audit(manifest, write_frames(tmp_path, frames), 3)


@pytest.mark.parametrize("status", ["待核对", "补录", "未填", None])
def test_unapproved(manifest: dict, status: str | None) -> None:
    manifest["episodes"][0]["status"] = status
    assert "not_approved" in errors(manifest)


@pytest.mark.parametrize("cube,box", [("P1", "B3"), ("P2", "B1"), ("P3", "B2"), ("P4", "B3"), ("P5", "B1")])
@pytest.mark.parametrize("raw_index", [0, 1, 2], ids=["real-train", "sim-train", "real-val"])
def test_reserved_layouts(manifest: dict, cube: str, box: str, raw_index: int) -> None:
    manifest["episodes"][raw_index].update(cube=cube, box=box)
    assert "frozen_layout" in errors(manifest)


@pytest.mark.parametrize(
    "trial,split,box",
    [
        ("PIL01", "pilot", "B1"),
        ("D01", "control", "B1"),
        ("A01", "acceptance", "B3"),
        ("T01", "archive", "B1"),
    ],
)
def test_other_uses_cannot_be_relabelled(manifest: dict, trial: str, split: str, box: str) -> None:
    raw = dict(
        manifest["episodes"][0],
        dataset_id="example/other",
        batch_id="S04",
        trial_id=trial,
        split=split,
        box=box,
    )
    manifest["episodes"].append(raw)
    assert not errors(manifest)
    manifest["clips"][0]["source_dataset_id"] = raw["dataset_id"]
    assert "split_leak" in errors(manifest)
    if split == "acceptance":
        assert "frozen_layout" in errors(manifest)


def test_duplicate_source_and_split_across_different_clips(manifest: dict) -> None:
    train, _, val = manifest["episodes"]
    val.update(dataset_id=train["dataset_id"], batch_id=train["batch_id"])
    manifest["clips"][2]["source_dataset_id"] = train["dataset_id"]
    assert errors(manifest) >= {"duplicate_source", "split_leak", "duplicate_clip"}


def test_same_batch_different_episodes_or_different_ids(manifest: dict) -> None:
    train, _, val = manifest["episodes"]
    val["batch_id"] = train["batch_id"]
    assert "batch_conflict" in errors(manifest)
    val.update(dataset_id=train["dataset_id"], episode_index=1)
    assert "split_leak" in errors(manifest)


def test_archive_can_keep_original_batch(manifest: dict) -> None:
    manifest["episodes"].append(dict(manifest["episodes"][0], split="archive", episode_index=1))
    assert not errors(manifest)
    manifest["annotations"][0]["source_episode_index"] = 1
    assert "split_leak" in errors(manifest)


def test_derived_split_and_adjacent_annotation_leak(manifest: dict) -> None:
    manifest["annotations"][0]["split"] = "val"  # Original frame 0, before S.
    assert errors(manifest) == {"split_leak"}
    manifest["annotations"][0].update(split="train", source_frame_index=9)
    assert errors(manifest) == {"annotation_bounds"}
    manifest["clips"][0]["split"] = "val"
    assert "split_leak" in errors(manifest)


def test_foreign_key_and_orphan_rows(manifest: dict) -> None:
    manifest["clips"][0]["source_episode_index"] = 5
    manifest["clips"][2]["episode_index"] = 1
    assert errors(manifest) >= {"unknown_source", "missing_frames", "unknown_clip"}


@pytest.mark.parametrize("field", ["top", "wrist", "state", "action"])
def test_same_length_but_shifted_modality(
    tmp_path: Path, manifest: dict, frames: list[dict], field: str
) -> None:
    frames[3][field] = "3"
    assert errors(manifest, write_frames(tmp_path, frames)) == {"crop_mapping"}


@pytest.mark.parametrize("removed", [0, 3, 5])
def test_loss_of_s_interior_or_e(tmp_path: Path, manifest: dict, frames: list[dict], removed: int) -> None:
    frames.pop(removed)
    assert "crop_length" in errors(manifest, write_frames(tmp_path, frames))


def test_mixed_source_and_local_frame_reset(tmp_path: Path, manifest: dict, frames: list[dict]) -> None:
    frames[1]["source_dataset_id"] = "example/real_val"
    frames[6]["frame_index"] = "6"
    assert errors(manifest, write_frames(tmp_path, frames)) >= {"frame_origin", "frame_order"}


def test_joined_metadata_exposes_next_episode(manifest: dict) -> None:
    manifest["clips"][0]["dataset_to_index"] = 13
    assert errors(manifest) == {"episode_bounds", "window_bounds"}


@pytest.mark.parametrize(
    ("indices", "pad", "valid"),
    [
        ([5, 5, 5], [False, True, True], True),
        ([5, 6, 7], [False, False, False], False),  # Reads episode 1.
        ([5, 5, 6], [False, True, True], False),  # Masking does not permit a foreign frame.
        ([5, 5, 5], [False, False, True], False),
        ([5, 5, 5], [0, 1, 1], False),
    ],
)
def test_recorded_windows(
    tmp_path: Path, manifest: dict, frames: list[dict], indices: list[int], pad: list[bool | int], valid: bool
) -> None:
    for row, last in zip(frames, [5] * 6 + [12] * 7 + [5] * 6, strict=True):
        span = range(int(row["index"]), int(row["index"]) + 3)
        row["action_indices"] = json.dumps([min(n, last) for n in span])
        row["action_is_pad"] = json.dumps([n > last for n in span])
    frames[5].update(action_indices=json.dumps(indices), action_is_pad=json.dumps(pad))
    report = qc.audit(manifest, write_frames(tmp_path, frames), 3)
    assert report.recorded_windows == 19
    if valid:
        assert not report.issues
    else:
        assert [e["code"] for e in report.issues] == ["recorded_window"]
        assert "第 7 行" in report.issues[0]["where"]


def test_cli_summary_and_failure(tmp_path: Path, manifest: dict, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "test.json"
    args = ["dataset-check", "--manifest", str(path), "--frames", str(SAMPLE / "frames.csv"), "--json"]
    path.write_text(json.dumps(manifest))
    so101.main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["windows"] == 19 and result["chunk_size"] == 30

    manifest["episodes"][0].update(G=1, box="B3")
    path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit) as exc:
        so101.main([*args, "--chunk-size", "3"])
    assert exc.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and result["chunk_size"] == 3
    assert {"stage_order", "frozen_layout"} <= {issue["code"] for issue in result["issues"]}


@pytest.mark.parametrize("content", ["", "{", "[]", "{}", '{"episodes":[{}],"clips":[]}'])
def test_bad_input_fails_closed(tmp_path: Path, content: str, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(SystemExit) as exc:
        so101.main(
            ["dataset-check", "--manifest", str(path), "--frames", str(SAMPLE / "frames.csv"), "--json"]
        )
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_v3_dataset_and_native_windows(
    tmp_path: Path,
    manifest: dict,
    frames: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    import datasets
    import numpy as np
    import pyarrow.parquet as pq

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_cache")
    # Encode the absolute row in action[0] so each returned step identifies its true origin.
    root = tmp_path / "act_train"
    dataset_id = "example/act_train"
    features = {"action": {"dtype": "float32", "shape": (6,), "names": list("abcdef")}}
    writer = LeRobotDataset.create(
        dataset_id, fps=30, features=features, root=root, use_videos=False, video_backend="pyav"
    )
    for indices in (range(6), range(6, 13)):
        for i in indices:
            writer.add_frame({"action": np.full(6, i, dtype=np.float32), "task": "synthetic"})
        writer.save_episode()
    writer.finalize()

    reader = LeRobotDataset(
        dataset_id, root=root, delta_timestamps={"action": [i / 30 for i in range(3)]}, video_backend="pyav"
    )
    rows = frames[:13]
    for i, row in enumerate(rows):
        sample = reader[i]
        row.update(
            action_indices=json.dumps(sample["action"][:, 0].int().tolist()),
            action_is_pad=json.dumps(sample["action_is_pad"].tolist()),
        )
    assert json.loads(rows[5]["action_indices"]) == [5, 5, 5]
    assert json.loads(rows[6]["action_indices"]) == [6, 7, 8]
    path = write_frames(tmp_path, rows)
    manifest["clips"] = manifest["clips"][:2]
    report = qc.audit(manifest, path, 3, {dataset_id: root})
    assert not report.issues
    assert report.recorded_windows == 13
    assert report.datasets_read == [dataset_id]

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    so101.main(
        [
            "dataset-check",
            "--manifest",
            str(manifest_path),
            "--frames",
            str(path),
            "--chunk-size",
            "3",
            "--dataset",
            dataset_id,
            str(root),
            "--json",
        ]
    )
    assert json.loads(capsys.readouterr().out)["datasets_read"] == [dataset_id]

    # A correct sidecar must not hide a corrupted boundary or index in the dataset itself.
    metadata = next((root / "meta/episodes").rglob("*.parquet"))
    table = pq.read_table(metadata)
    end = table.schema.get_field_index("dataset_to_index")
    pq.write_table(table.set_column(end, "dataset_to_index", [[13, 13]]), metadata)
    data = next((root / "data").rglob("*.parquet"))
    table = pq.read_table(data)
    frame = table.schema.get_field_index("frame_index")
    pq.write_table(table.set_column(frame, "frame_index", [list(range(13))]), data)
    report = qc.audit(manifest, path, 3, {dataset_id: root})
    assert {e["code"] for e in report.issues} >= {"metadata_mismatch", "dataset_frame", "window_bounds"}
