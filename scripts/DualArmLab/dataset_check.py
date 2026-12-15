# 用途  按首批示教与验收工作簿、虚实统一接口 V1 复核 ACT 片段。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  通过 so101.py dataset-check 调用。
# 帮助  python scripts/DualArmLab/so101.py dataset-check --help
# 示例  python scripts/DualArmLab/so101.py dataset-check --manifest ~/data/qc.json --frames ~/data/frames.csv
# 说明  只读本地索引，不做时间配对、视频解码、训练或设备操作。
"""对照原始示教、派生 episode 边界和逐帧来源，检查 ACT 输入。"""

import argparse
import csv
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from itertools import chain, pairwise, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from lerobot.utils.import_utils import _av_available, _datasets_available, _pyarrow_available, require_package

if TYPE_CHECKING or _pyarrow_available:
    from pyarrow.parquet import ParquetFile

if TYPE_CHECKING or (_datasets_available and _av_available):
    from lerobot.datasets.utils import delta_window

if TYPE_CHECKING or __package__:
    from .interface import CONFIG_DIR, read_json
else:
    from interface import CONFIG_DIR, read_json

type Key = tuple[str, int]
type Record = dict[str, Any]

FROZEN = {("P1", "B3"), ("P2", "B1"), ("P3", "B2"), ("P4", "B3"), ("P5", "B1")}
PURPOSES = {"PIL": "pilot", "T": "train", "V": "val", "D": "control", "A": "acceptance"}
MODALITIES = ("top", "wrist", "state", "action")
FRAME_FIELDS = (
    "dataset_id",
    "episode_index",
    "index",
    "frame_index",
    "source_dataset_id",
    "source_episode_index",
    *MODALITIES,
)
WINDOW_FIELDS = {"action_indices", "action_is_pad"}


@dataclass
class Report:
    chunk_size: int
    episodes: int = 0
    clips: int = 0
    annotations: int = 0
    windows: int = 0
    recorded_windows: int = 0
    padded_steps: int = 0
    datasets_read: list[str] = field(default_factory=list)
    clips_by_split: dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0})
    frames_by_source: dict[str, int] = field(default_factory=lambda: {"real": 0, "sim": 0})
    warnings: list[str] = field(default_factory=list)
    issues: list[dict[str, str]] = field(default_factory=list)

    def error(self, code: str, where: str, detail: str) -> None:
        self.issues.append({"code": code, "where": where, "detail": detail})


def _text(row: Record, name: str) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} 应为非空字符串且首尾无空格")
    return value


def _index(row: Record, name: str) -> int:
    value = row.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} 应为非负整数，收到 {value!r}")
    return value


def _key(row: Record, prefix: str = "") -> Key:
    return _text(row, prefix + "dataset_id"), _index(row, prefix + "episode_index")


def _records(manifest: Record, name: str) -> list[Record]:
    rows = manifest.get(name, [])
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError(f"{name} 应为对象列表")
    if not rows and name != "annotations":
        raise ValueError(f"{name} 不得为空")
    return rows


def _check_episode(row: Record, where: str, report: Report) -> None:
    split = _text(row, "split")
    if split not in (*PURPOSES.values(), "archive"):
        raise ValueError(f"未知用途 {split}")
    if _text(row, "source") not in ("real", "sim"):
        raise ValueError("source 应为 real 或 sim")
    trial = _text(row, "trial_id")
    match = re.fullmatch(r"(PIL|T|V|D|A)[0-9]+", trial)
    if match and split != "archive" and PURPOSES[match[1]] != split:
        report.error("trial_split", where, f"工作簿编号 {trial} 与用途 {split} 不符")

    cube, box = _text(row, "cube"), _text(row, "box")
    if not re.fullmatch("P[1-5]", cube) or not re.fullmatch("B[1-3]", box):
        raise ValueError(f"未知布局 {cube}/{box}")
    if split != "archive" and ((cube, box) in FROZEN) != (split == "acceptance"):
        report.error("frozen_layout", where, f"{cube}/{box} 与用途 {split} 不符，冻结组合仅供验收")

    if split in ("train", "val", "pilot"):
        if row.get("status") != "合格":
            report.error("not_approved", where, "示教记录状态须为合格，未通过的原片请留档")
        stages = [_index(row, event) for event in "SGLBRE"]
        total = _index(row, "total_frames")
        if not all(a < b for a, b in pairwise([*stages, total])):
            report.error(
                "stage_order", where, f"须满足 0 ≤ S < G < L < B < R < E < 总帧数，收到 {stages} / {total}"
            )


def _read_episodes(rows: list[Record], report: Report) -> dict[Key, Record]:
    episodes: dict[Key, Record] = {}
    datasets: dict[str, tuple[str, str]] = {}
    splits: dict[str, str] = {}
    batches: dict[str, str] = {}
    for i, row in enumerate(rows):
        where = f"episodes[{i}]"
        try:
            key = _key(row)
            where += f" {key} {row.get('trial_id', '')}"
            batch = _text(row, "batch_id")
            split, source = _text(row, "split"), _text(row, "source")
            if key in episodes:
                report.error("duplicate_source", where, "原始轨迹重复登记")
                if episodes[key]["split"] != split:
                    report.error("split_leak", where, f"同一原片已属于 {episodes[key]['split']}")
            if batches.setdefault(batch, key[0]) != key[0]:
                report.error("batch_conflict", where, f"批次 {batch} 还指向 {batches[batch]}")
            if datasets.setdefault(key[0], (batch, source)) != (batch, source):
                report.error("batch_conflict", where, f"同一数据集混用批次或来源，原登记 {datasets[key[0]]}")
            # 失败重录保留原批次，留档条目本身不得派生样本。
            if split != "archive" and splits.setdefault(key[0], split) != split:
                report.error("split_leak", where, f"数据集用途与同批次的 {splits[key[0]]} 冲突")
            _check_episode(row, where, report)
            episodes.setdefault(key, row)
        except ValueError as exc:
            report.error("invalid_episode", where, str(exc))
    return episodes


def _read_frames(path: Path) -> dict[Key, list[Record]]:
    """保留 CSV 行序，不按帧号排序或跳过坏帧。"""
    groups: dict[Key, list[Record]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        missing = set(FRAME_FIELDS) - set(fields)
        if WINDOW_FIELDS.intersection(fields):
            missing |= WINDOW_FIELDS.difference(fields)
        if missing or not fields or len(fields) != len(set(fields)):
            raise ValueError(f"帧映射表头重复或缺少字段 {sorted(missing)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"CSV 第 {reader.line_num} 行列数异常")
            frame: Record = dict(row)
            frame["line"] = reader.line_num
            for name in FRAME_FIELDS:
                if not name.endswith("dataset_id"):
                    if not re.fullmatch("[0-9]+", row[name]):
                        raise ValueError(f"CSV 第 {reader.line_num} 行 {name} 应为非负整数")
                    frame[name] = int(row[name])
            groups[_key(frame)].append(frame)
    return groups


def _index_rows(folder: Path, columns: list[str]) -> Iterator[Record]:
    """只投影本地 Parquet 的索引列，避免读取图像列或触发 Hub 回退。"""
    files = sorted(folder.glob("chunk-*/*.parquet"))
    if not files:
        raise ValueError(f"{folder} 中找不到 Parquet 文件")
    for path in files:
        with ParquetFile(path) as file:
            if missing := set(columns).difference(file.schema_arrow.names):
                raise ValueError(f"{path} 缺少索引列 {sorted(missing)}")
            for batch in file.iter_batches(columns=columns):
                yield from batch.to_pylist()


def _dataset_bounds(
    dataset: str, root: Path, groups: dict[Key, list[Record]], report: Report
) -> dict[Key, Record]:
    """交叉核对派生集的实体行、逐帧来源和 episode 元数据。"""
    require_package("pyarrow", extra="dataset")
    keys = sorted(key for key in groups if key[0] == dataset)
    if not keys:
        raise ValueError(f"帧映射中没有派生数据集 {dataset}")
    info = read_json(root / "meta/info.json")
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"{root} 需要 LeRobotDataset v3.0")
    if _index(info, "total_episodes") != len(keys) or _index(info, "total_frames") != sum(
        len(groups[k]) for k in keys
    ):
        report.error("dataset_size", dataset, "meta/info.json 的集数或帧数与帧映射不符")

    columns = ["episode_index", "index", "frame_index"]
    rows = _index_rows(root / "data", columns)
    expected = chain.from_iterable(groups[k] for k in keys)
    for i, (actual, frame) in enumerate(zip_longest(rows, expected)):
        if actual is None or frame is None or any(_index(actual, c) != frame[c] for c in columns):
            report.error("dataset_frame", dataset, f"data 第 {i} 个索引与帧映射不符（从 0 计）")
            break

    bounds: dict[Key, Record] = {}
    fields = ["episode_index", "dataset_from_index", "dataset_to_index"]
    for i, meta in enumerate(_index_rows(root / "meta/episodes", fields)):
        if _index(meta, "episode_index") != i:
            report.error("dataset_order", dataset, f"meta/episodes 第 {i} 条集号异常")
        bounds[dataset, i] = meta
    if set(bounds) != set(keys):
        report.error("dataset_size", dataset, "meta/episodes 的集号与帧映射不符")
    report.datasets_read.append(dataset)
    return bounds


def _window_error(row: Record, expected: list[int], mask: list[bool]) -> str | None:
    """可选的实取窗口来自采样器跟踪，索引是派生数据集内的绝对行号。"""
    try:
        indices = json.loads(row["action_indices"])
        padding = json.loads(row["action_is_pad"])
    except ValueError:
        return "动作索引和填充标志须为 JSON 数组"
    if indices != expected or any(type(n) is not int for n in indices):
        return f"动作窗口跨集或错位，应为 {expected}，收到 {indices}"
    if padding != mask or any(type(b) is not bool for b in padding):
        return f"action_is_pad 错误，应为 {mask}，收到 {padding}"
    return None


def _check_frames(bounds: Record, episode: Record, frames: list[Record], where: str, report: Report) -> None:
    start = _index(bounds, "dataset_from_index")
    end = _index(bounds, "dataset_to_index")
    first, last = episode["S"], episode["E"]
    length = last - first + 1
    if len(frames) != length:
        report.error("crop_length", where, f"[{first}, {last}] 应有 {length} 帧，收到 {len(frames)}")
    # 由逐帧映射独立确定实际边界，避免拿同一份错误的 meta/episodes 同时生成和验证窗口。
    base = frames[0]["index"]
    stop = base + len(frames)
    if (start, end) != (base, stop):
        report.error("episode_bounds", where, f"元数据 [{start}, {end}) 与实际 [{base}, {stop}) 不符")

    source_key = _key(episode)
    deltas = range(report.chunk_size)
    seen: set[str] = set()

    def fail(line: int, code: str, detail: str) -> None:
        # 同一片段内同类错误只报第一处。
        if code not in seen:
            report.error(code, f"{where} CSV 第 {line} 行", detail)
            seen.add(code)

    for offset, frame in enumerate(frames):
        line = frame["line"]
        if (frame["index"], frame["frame_index"]) != (base + offset, offset):
            fail(line, "frame_order", f"index / frame_index 应为 {base + offset} / {offset}")
        actual_key = _key(frame, "source_")
        if actual_key != source_key:
            fail(line, "frame_origin", f"原片应为 {source_key}，收到 {actual_key}")
        for name in MODALITIES:
            if frame[name] != first + offset or frame[name] > last:
                fail(
                    line,
                    "crop_mapping",
                    f"{name} 原帧应为 {first + offset} 且不超过 E={last}，收到 {frame[name]}",
                )

        # 与 DatasetReader 一样读取元数据边界。ACT 从 t 取到 t+K-1，超出部分只可重复本集末帧。
        anchor = base + offset
        expected = [min(anchor + j, stop - 1) for j in deltas]
        mask = [anchor + j >= stop for j in deltas]
        indices, padding = delta_window(frame["index"], deltas, start, end)
        if indices != expected or padding.tolist() != mask:
            fail(line, "window_bounds", f"LeRobot 动作窗口跨集或填充异常，实际集范围 [{base}, {stop})")
        report.windows += 1
        report.padded_steps += sum(mask)
        if "action_indices" in frame:
            report.recorded_windows += 1
            if error := _window_error(frame, expected, mask):
                fail(line, "recorded_window", error)
    report.frames_by_source[episode["source"]] += len(frames)


def _owner(row: Record, episodes: dict[Key, Record], where: str, report: Report) -> Record | None:
    origin = _key(row, "source_")
    episode = episodes.get(origin)
    if episode is None:
        report.error("unknown_source", where, f"找不到原片 {origin}")
        return None
    split = _text(row, "split")
    if split not in ("train", "val") or episode["split"] != split:
        report.error("split_leak", where, f"原片 {origin} 属于 {episode['split']}，不得用于 {split}")
        if (episode["cube"], episode["box"]) in FROZEN:
            report.error("frozen_layout", where, f"不得引用冻结布局 {episode['cube']}/{episode['box']}")
    if episode["split"] not in ("train", "val"):
        return None
    return episode


def audit(
    manifest: Record, frames_path: Path, chunk_size: int, datasets: dict[str, Path] | None = None
) -> Report:
    """一次传入所有划分，原片按实际数据集 ID 与原集号唯一标识。"""
    require_package("datasets", extra="dataset")
    require_package("av", extra="dataset")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size 必须是正整数")
    if not isinstance(manifest, dict):
        raise ValueError("质检清单应为 JSON 对象")
    raw = _records(manifest, "episodes")
    clips = _records(manifest, "clips")
    annotations = _records(manifest, "annotations")
    report = Report(chunk_size, len(raw), len(clips), len(annotations))
    episodes = _read_episodes(raw, report)
    raw_ids = {key[0] for key in episodes}
    groups = _read_frames(frames_path)
    bounds: dict[Key, Record] = {}
    for name, root in (datasets or {}).items():
        bounds.update(_dataset_bounds(name, root, groups, report))

    # 每个派生数据集单独从第 0 集、第 0 行开始。输入顺序不影响集边界的判断。
    next_row: dict[str, int] = defaultdict(int)
    next_episode: dict[str, int] = defaultdict(int)
    for (dataset, ep), frames in sorted(groups.items()):
        if ep != next_episode[dataset] or frames[0]["index"] != next_row[dataset]:
            report.error(
                "dataset_order", f"{dataset} 第 {ep} 集", "集号或全局行号不连续，需提交完整的派生数据集"
            )
        next_episode[dataset] += 1
        next_row[dataset] += len(frames)

    used: dict[Key, Key] = {}
    destinations: dict[str, str] = {}
    for i, clip in enumerate(clips):
        where = f"clips[{i}]"
        try:
            key = _key(clip)
            origin = _key(clip, "source_")
            where += f" {key} ← {origin}"
            split = _text(clip, "split")
            if split in report.clips_by_split:
                report.clips_by_split[split] += 1
            if key[0] in raw_ids:
                report.error("raw_overwrite", where, "派生数据集 ID 与原片重复")
            if destinations.setdefault(key[0], split) != split:
                report.error("split_leak", where, "同一派生数据集混入两个用途")
            if origin in used:
                report.error("duplicate_clip", where, f"同一原片已经裁为 {used[origin]}")
            used[origin] = key
            episode = _owner(clip, episodes, where, report)
            if key not in groups:
                report.error("missing_frames", where, "派生集重复登记或缺少逐帧映射")
                continue
            frames = groups.pop(key)
            if key in bounds:
                for name in ("dataset_from_index", "dataset_to_index"):
                    if name in clip and _index(clip, name) != bounds[key][name]:
                        report.error("metadata_mismatch", where, f"清单 {name} 与本地 meta/episodes 不符")
            if episode:
                _check_frames(bounds.get(key, clip), episode, frames, where, report)
        except ValueError as exc:
            report.error("invalid_clip", where, str(exc))
    for key in groups:
        report.error("unknown_clip", str(key), "帧映射中存在未登记的派生集")

    # 分割抽帧可以在 S 前或 E 后，但必须跟随完整原片的划分。
    for i, row in enumerate(annotations):
        where = f"annotations[{i}]"
        try:
            episode = _owner(row, episodes, where, report)
            if episode and _index(row, "source_frame_index") >= episode["total_frames"]:
                report.error("annotation_bounds", where, "标注帧超出原片范围")
        except ValueError as exc:
            report.error("invalid_annotation", where, str(exc))
    if not all(report.clips_by_split.values()):
        report.warnings.append("未同时提供训练和验证片段，无法完整检查两者之间的泄漏。")
    return report


def run(args: argparse.Namespace) -> None:
    chunk_size = args.chunk_size
    try:
        if chunk_size is None:
            config = yaml.safe_load((CONFIG_DIR / "train_act.yaml").read_text(encoding="utf-8"))
            chunk_size = config.get("chunk_size") if isinstance(config, dict) else None
        manifest = json.loads(args.manifest.expanduser().read_text(encoding="utf-8-sig"))
        datasets: dict[str, Path] = {}
        for name, path in args.dataset or []:
            root = Path(path).expanduser().resolve()
            if name in datasets or root in datasets.values():
                raise ValueError(f"--dataset 重复指定 ID 或路径 {name} {root}")
            datasets[name] = root
        report = audit(manifest, args.frames.expanduser(), chunk_size, datasets)
    except (OSError, ValueError, csv.Error, ImportError, OverflowError, yaml.YAMLError) as exc:
        report = Report(chunk_size)
        report.error("input", "输入", str(exc))
    if args.json:
        print(json.dumps({"ok": not report.issues, **asdict(report)}, ensure_ascii=False, indent=2))
    else:
        print(
            f"原片 {report.episodes} 集，训练 {report.clips_by_split['train']} 集，"
            f"验证 {report.clips_by_split['val']} 集，抽帧标注 {report.annotations} 条。"
            f"真机 {report.frames_by_source['real']} 帧，仿真 {report.frames_by_source['sim']} 帧。"
        )
        print(
            f"本地比对 {len(report.datasets_read)} 个派生数据集。"
            f"ACT K={chunk_size}，按元数据检查 {report.windows} 个窗口，预计补齐 {report.padded_steps} 步，"
            f"另核对采样器实取窗口 {report.recorded_windows} 个。"
        )
        for warning in report.warnings:
            print(f"提示　{warning}")
        for issue in report.issues:
            print(f"[{issue['code']}] {issue['where']}　{issue['detail']}")
        print(f"质检未通过，共 {len(report.issues)} 项。" if report.issues else "索引质检通过。")
    if report.issues:
        raise SystemExit(1)
