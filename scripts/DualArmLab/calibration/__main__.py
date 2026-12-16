"""C01 camera intrinsics and fixed top-to-base calibration CLI; all measurements remain local."""

import argparse
import json
from pathlib import Path

import cv2

from .board import NOMINAL_CENTER_DISTANCE_MM
from .cameras import inventory
from .capture import capture, pick_pixel
from .core import DEFAULT_ROOT, init_session
from .rounds import create_round, select_round
from .synthetic import run_self_test
from .workflow import check_intrinsics, extrinsics, intrinsics, map_pixel, validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--rounds-dir", type=Path, help="Picture collection; --root supplies settings for new rounds"
    )
    parser.add_argument(
        "--round", type=int, help="Use an existing numbered round instead of creating a new one"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--block-height", type=float)
    init.add_argument("--box-height", type=float)
    init.add_argument("--camera-role", choices=["top", "wrist"], default="top")
    init.add_argument("--device", help="Verified camera path, stored only in this session")
    init.add_argument(
        "--printed-center-distance",
        type=float,
        default=NOMINAL_CENTER_DISTANCE_MM,
        help="Measured Q01-Q02 distance in mm, only for a uniformly scaled print",
    )
    sub.add_parser("devices")
    smoke = sub.add_parser("self-test", help="Run the full synthetic workflow without hardware")
    smoke.add_argument("--output", type=Path, required=True)
    inspect = sub.add_parser("check-intrinsics")
    inspect.add_argument(
        "--intrinsics", type=Path, help="Compare a saved candidate K/D on the same held-out images"
    )
    cap = sub.add_parser("capture")
    cap.add_argument(
        "--purpose",
        choices=["intrinsics", "intrinsics_validation", "extrinsics", "validation", "objects"],
        required=True,
    )
    cap.add_argument("--device")
    cap.add_argument(
        "--resume", action="store_true", help="Continue the latest round without creating a folder"
    )
    sub.add_parser("intrinsics")
    pick = sub.add_parser("pick")
    pick.add_argument("--image", type=Path, required=True)
    ext = sub.add_parser("extrinsics")
    ext.add_argument("--image", type=Path, required=True)
    sub.add_parser("validate")
    mapping = sub.add_parser("map")
    mapping.add_argument("--image", type=Path, required=True)
    mapping.add_argument("--u", type=float, required=True)
    mapping.add_argument("--v", type=float, required=True)
    mapping.add_argument("--surface", choices=["block_top", "box_rim"], required=True)
    mapping.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if args.command == "self-test":
        output = args.output.expanduser().resolve()
        if args.rounds_dir is not None and output.is_relative_to(args.rounds_dir.expanduser().resolve()):
            raise ValueError("Synthetic output must be outside the real picture collection")
        print(json.dumps(run_self_test(output), ensure_ascii=False, indent=2))
        return
    if args.command == "devices":
        print(json.dumps(inventory(), ensure_ascii=False, indent=2))
        return
    if args.command == "init":
        if any((p / ".git").exists() for p in [root, *root.parents]):
            raise ValueError("Personal calibration must be outside the Git repository")
        init_session(
            root,
            args.block_height,
            args.box_height,
            args.printed_center_distance,
            role=args.camera_role,
            device=args.device,
        )
        print("Created pending templates:", root)
        return
    if args.round is not None and args.rounds_dir is None:
        raise ValueError("--round requires --rounds-dir")
    if args.rounds_dir is not None:
        if (
            args.command == "capture"
            and args.purpose == "intrinsics"
            and not args.resume
            and args.round is None
        ):
            root = create_round(args.rounds_dir, root)
        else:
            root = select_round(args.rounds_dir, args.round)
        print("当前标定文件夹：", root, flush=True)
    if args.command == "check-intrinsics":
        check_intrinsics(root, args.intrinsics)
        return
    if args.command == "capture":
        capture(root, args.purpose, args.device)
    elif args.command == "pick":
        pick_pixel(root, args.image)
    elif args.command == "intrinsics":
        intrinsics(root)
    elif args.command == "extrinsics":
        extrinsics(root, args.image)
    elif args.command == "validate":
        if not validate(root)["passed"]:
            raise ValueError("Independent validation failed; inspect validation.csv")
    elif args.command == "map":
        print(
            json.dumps(
                map_pixel(root, args.image, [args.u, args.v], args.surface, args.preview),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, RuntimeError, cv2.error) as exc:
        raise SystemExit("未完成：" + str(exc)) from exc
