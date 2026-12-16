# 用途  离线核对主摄投影、独立验证点、腕摄文件及标定板同名点。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  通过 so101.py calibration-check 调用，文件格式见 docs/DualArmLab/视觉标定与机械臂交接.md。
# 帮助  python scripts/DualArmLab/so101.py calibration-check --help
# 示例  python scripts/DualArmLab/so101.py calibration-check --calibration-dir examples/DualArmLab/calibration --json
# 说明  仅访问本地文件。示例为合成数据，平面给出的 Z 不代表相机实测深度。
"""标定交接的离线核对与误差报告。只报告数据支持的比较项。"""

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING or __package__:
    from .geometry import BASE, VERSION, fit_board
    from .vision_calibration import DEFAULT_DIR, IMAGE_WH, TARGETS, TopCalibration, image_size, load_wrist
else:
    from geometry import BASE, VERSION, fit_board
    from vision_calibration import DEFAULT_DIR, IMAGE_WH, TARGETS, TopCalibration, image_size, load_wrist

REFERENCE = "vision_vs_reference"
PAIR = "vision_vs_probe"
PROBE = "probe_vs_reference"
Report = dict[str, Any]


def _rows(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    with path.expanduser().open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path.name} 缺少表头或列名重复")
        try:
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("列数与表头不符")
                yield reader.line_num, {key: value.strip() for key, value in row.items()}
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{path.name} 第 {reader.line_num} 行。{exc}") from exc


def _field(row: dict[str, str], key: str) -> str:
    if not row.get(key):
        raise ValueError(f"缺少 {key}")
    return row[key]


def _number(row: dict[str, str], key: str) -> float:
    raw = _field(row, key)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{key} 应为数值，收到 {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} 不是有限数值")
    return value


def _timestamp(row: dict[str, str], key: str) -> int | None:
    if not row.get(key):
        return None
    if not row[key].isdecimal():
        raise ValueError(f"{key} 应为非负整数纳秒，未知时请留空")
    return int(row[key])


def _xyz(row: dict[str, str], prefix: str) -> np.ndarray:
    keys = [f"{prefix}_{axis}_mm" for axis in "xyz"]
    if prefix == "vision":
        keys[2] = "vision_z_from_plane_mm"
    return np.array([_number(row, k) for k in keys])


def _present(row: dict[str, str], prefix: str) -> bool:
    return any(row.get(f"{prefix}_{axis}_mm") for axis in "xyz") or (
        prefix == "vision" and bool(row.get("vision_z_from_plane_mm"))
    )


def board_report(path: Path) -> Report:
    """同一张固定板，按一行一对物理点拟合。禁止混用不同板、版本或重复点号。"""
    board, base, ids = [], [], []
    identity: dict[str, str] = {}
    for line_no, row in _rows(path):
        try:
            current = {k: _field(row, k) for k in ("source", "calibration_id", "board_id")}
            if current["source"] not in ("real", "synthetic") or (identity and current != identity):
                raise ValueError("标定板来源、版本或板号不一致")
            identity = current
            point_id = _field(row, "point_id")
            if point_id in ids:
                raise ValueError(f"重复标定板点号 {point_id}")
            ids.append(point_id)
            board.append(_xyz(row, "board") / 1000)
            base.append(_xyz(row, "base") / 1000)
        except ValueError as exc:
            raise ValueError(f"{path.name} 第 {line_no} 行。{exc}") from exc
    matrix, stats = fit_board(np.asarray(board), np.asarray(base))
    return {
        "version": VERSION,
        **identity,
        "base_frame": BASE,
        "length_unit": "m",
        "T_base_board": matrix.tolist(),
        "point_ids": ids,
        "fit": stats,
    }


def _measurement(row: dict[str, str], camera: TopCalibration, image_wh: tuple[int, int]) -> Report:
    if "source" in row and _field(row, "source") != camera.intrinsics.source:
        raise ValueError("独立验证点的实测或合成来源不匹配")
    if _field(row, "calibration_id") != camera.intrinsics.calibration_id:
        raise ValueError("独立验证点的 calibration_id 不匹配")
    group = _field(row, "height_group")
    if group not in TARGETS:
        raise ValueError(f"未知高度组 {group}")
    point_id = _field(row, "point_id")
    if not _field(row, "repeat").isdecimal() or int(row["repeat"]) < 1:
        raise ValueError("repeat 必须是正整数")
    repeat = int(row["repeat"])
    height = _number(row, "plane_height_above_table_mm")
    pixel = [_number(row, "u_px"), _number(row, "v_px")]
    if "image_width" in row or "image_height" in row:
        raw = [_field(row, key) for key in ("image_width", "image_height")]
        if not all(n.isdecimal() for n in raw) or (int(raw[0]), int(raw[1])) != image_wh:
            raise ValueError("验证图宽高与批次声明不一致")
    vision: np.ndarray = camera.pixel_to_base(pixel, height_mm=height, image_wh=image_wh) * 1000
    errors: dict[str, np.ndarray] = {}
    reference = None
    if _present(row, "reference"):
        _field(row, "reference_method")
        reference = _xyz(row, "reference")
        errors[REFERENCE] = vision - reference
    if _present(row, "probe"):
        _field(row, "tool_offset_id")
        probe = _xyz(row, "probe")
        errors[PAIR] = vision - probe
        if reference is not None:
            errors[PROBE] = probe - reference
    if not errors:
        raise ValueError("验证行需要独立参考 XYZ 或探针 XYZ，不能用视觉结果自证")
    if _present(row, "vision"):
        errors["vision_vs_recorded"] = vision - _xyz(row, "vision")
    return {
        "height_group": group,
        "point_id": point_id,
        "repeat": repeat,
        "height_mm": height,
        "pixel_uv": pixel,
        "vision_base_mm": vision.tolist(),
        "reference_method": row.get("reference_method") or None,
        "tool_offset_id": row.get("tool_offset_id") or None,
        "t_image_available_ns": _timestamp(row, "t_image_available_ns"),
        "t_state_ns": _timestamp(row, "t_state_ns"),
        "errors": {
            key: {"xy_mm": float(np.linalg.norm(delta[:2])), "dz_mm": float(delta[2])}
            for key, delta in errors.items()
        },
    }


def _summary(rows: list[Report]) -> Report:
    stats: Report = {}
    keys = sorted({key for r in rows for key in r["errors"]})
    for key in keys:
        errors = [r["errors"][key] for r in rows if key in r["errors"]]
        xy = np.array([e["xy_mm"] for e in errors])
        stats[key] = {
            "count": len(errors),
            "median_xy_mm": float(np.median(xy)),
            "p95_xy_mm": float(np.percentile(xy, 95)),
            "max_xy_mm": float(xy.max()),
            "max_abs_dz_mm": max(abs(e["dz_mm"]) for e in errors),
        }
    repeats: dict[str, list[list[float]]] = defaultdict(list)
    for r in rows:
        repeats[r["point_id"]].append(r["vision_base_mm"][:2])
    # 同一点的重复定位离散程度，不等于对独立真值的误差。
    spread = {
        key: float(np.max(np.linalg.norm(np.asarray(points) - np.mean(points, axis=0), axis=1)))
        for key, points in repeats.items()
        if len(points) > 1
    }
    return {
        "count": len(rows),
        "points": len(repeats),
        "min_repeats": min(map(len, repeats.values())),
        "max_radius_xy_mm_by_point": spread,
        "comparisons": stats,
    }


def validate_points(camera: TopCalibration, path: Path, *, image_wh: tuple[int, int] = IMAGE_WH) -> Report:
    seen: set[tuple[str, str, int]] = set()
    rows: list[Report] = []
    by_group: dict[str, list[Report]] = defaultdict(list)
    for line_no, raw in _rows(path):
        try:
            row = _measurement(raw, camera, image_wh)
        except ValueError as exc:
            raise ValueError(f"{path.name} 第 {line_no} 行。{exc}") from exc
        group = row["height_group"]
        key = (group, row["point_id"], row["repeat"])
        if key in seen:
            raise ValueError(f"{path.name} 第 {line_no} 行重复验证记录 {key}")
        seen.add(key)
        if by_group[group] and row["height_mm"] != by_group[group][0]["height_mm"]:
            raise ValueError(f"{path.name} 第 {line_no} 行，同一高度组 {group} 出现多种高度")
        by_group[group].append(row)
        rows.append(row)
    if not rows:
        raise ValueError("验证文件没有数据行")
    return {
        "count": len(rows),
        "groups": {group: _summary(items) for group, items in by_group.items()},
        "missing_groups": sorted(set(TARGETS) - by_group.keys()),
        "rows": rows,
    }


def camera_report(
    directory: Path,
    pixel: list[float] | None,
    height: float | None,
    validation: Path | None,
    *,
    image_wh: tuple[int, int] | None = None,
) -> Report:
    if (height is None) != (pixel is None):
        raise ValueError("--pixel 与 --height-mm 需同时指定")
    directory = directory.expanduser()
    camera = TopCalibration.load(directory)
    intr = camera.intrinsics
    default = directory / "validation.csv"
    has_pixels = pixel is not None or validation is not None or default.exists()
    if has_pixels and image_wh is None and intr.image_wh != IMAGE_WH:
        raise ValueError("非默认模式的像素或验证批次须提供 --image-wh 宽 高，使用原图尺寸")
    wh = image_size(image_wh) if image_wh is not None else intr.image_wh
    if wh != intr.image_wh:
        raise ValueError(f"原图宽高与标定不符，应为 {intr.image_wh}")
    result: Report = {
        "version": VERSION,
        "calibration_id": intr.calibration_id,
        "camera_id": intr.camera_id,
        "source": intr.source,
        "image_wh": list(intr.image_wh),
        "base_frame": BASE,
        "length_unit": "m",
        "workspace_checked": camera.workspace_xy_m is not None,
        "wrist": None,
        "validation": None,
    }
    if any((directory / name).exists() for name in ("wrist_intrinsics.yaml", "wrist_to_tool.yaml")):
        wrist, _ = load_wrist(directory, camera)
        result["wrist"] = wrist.camera_id
    if pixel is not None and height is not None:
        point = camera.pixel_to_base(pixel, height_mm=height, image_wh=wh)
        result.update(pixel_uv=pixel, height_mm=height, point_base_m=point.tolist())
    if validation is not None or default.exists():
        result["validation"] = validate_points(camera, validation or default, image_wh=wh)
    return result


def _display(result: Report) -> None:
    print(f"{result['calibration_id']}  {result['source']}  {BASE}  矩阵平移单位 m")
    if result["source"] == "synthetic":
        print("仅用于离线对算，不能作为实测结果。")
    if "T_base_board" in result:
        print("T_base_board", np.asarray(result["T_base_board"]), sep="\n")
        fit = result["fit"]
        print(f"{fit['count']} 点  拟合 RMS {fit['rms_mm']:.4f} mm  最大三维残差 {fit['max_mm']:.4f} mm")
        return
    print(f"主摄 {result['camera_id']}  腕摄 {result['wrist'] or '未提供'}")
    if not result["workspace_checked"]:
        print("未声明工作区边界，仅作几何计算。")
    if "point_base_m" in result:
        print("主摄投影 XYZ (mm)", np.round(np.array(result["point_base_m"]) * 1000, 4))
    if (report := result["validation"]) is None:
        print("未提供独立点验证文件，仅检查标定格式和几何关系。")
        return
    print("XY 误差单位 mm。Z 由指定平面给出，不能作为独立深度测量。")
    for name, group in report["groups"].items():
        print(f"{name}  {group['points']} 点  {group['count']} 行  每点至少 {group['min_repeats']} 次")
        for label, stats in group["comparisons"].items():
            print(
                f"  {label}  n={stats['count']}  中位 {stats['median_xy_mm']:.4f}  "
                f"P95 {stats['p95_xy_mm']:.4f}  最大 {stats['max_xy_mm']:.4f}"
            )
        if REFERENCE not in group["comparisons"]:
            print("  仅有相对一致性，缺少独立参考。")
    if report["missing_groups"]:
        print("未测高度组", ", ".join(report["missing_groups"]))


def run(args: argparse.Namespace) -> None:
    limit = args.max_error_mm
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("--max-error-mm 必须为正的有限值")
    raw_size = getattr(args, "image_wh", None)
    wh = image_size(raw_size) if raw_size is not None else None
    if args.board_pairs:
        if (
            args.calibration_dir
            or args.validation
            or args.pixel
            or args.height_mm is not None
            or wh is not None
        ):
            raise ValueError("--board-pairs 为独立拟合模式，不能同时读取主摄文件或像素")
        result = board_report(args.board_pairs)
        maximum = result["fit"]["max_mm"]
    else:
        directory = (args.calibration_dir or DEFAULT_DIR).expanduser()
        result = camera_report(directory, args.pixel, args.height_mm, args.validation, image_wh=wh)
        if limit is not None and not result["validation"]:
            raise ValueError("未提供验证数据，无法检查 --max-error-mm")
        maximum = max(
            (
                stats["max_xy_mm"]
                for group in (result["validation"] or {}).get("groups", {}).values()
                for stats in group["comparisons"].values()
            ),
            default=0.0,
        )
    if limit is not None:
        result.update(limit_mm=limit, within_limit=maximum <= limit)
    if args.json:
        print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))
    else:
        _display(result)
    if limit is not None and maximum > limit:
        raise ValueError(f"最大误差 {maximum:.4f} mm 超出指定的 {limit:g} mm")
