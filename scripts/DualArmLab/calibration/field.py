"""C01 local field launcher. Never opens serial devices or controls a robot."""

import argparse
import json
import re
from pathlib import Path

import cv2

from . import cameras, capture, core, rounds, workflow

ROOT = core.DEFAULT_ROOT.parents[2]


def physical_cameras():
    found = {}
    for item in cameras.inventory():
        for path in item["stable_paths"]:
            if "/by-path/" in path and path.endswith("-video-index0"):
                found.setdefault(item["resolved_node"], (path, item))
    return list(found.values())


MODEL = ("05a3", "9230")
SONIX = ("0c45", "6340")
LABELS = {"top": "主摄", "wrist": "腕摄"}


def port_file():
    return ROOT / "data/calibration/camera_ports.yaml"


def configured_ports():
    return cameras.local_camera_paths(port_file())


def by_port(number):
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", number):
        raise ValueError("USB 口使用 2.2 或 2.1.3 这样的数字")
    matches = [path for path, _ in physical_cameras() if f":{number}:" in path]
    if len(matches) != 1:
        raise ValueError("端口未连接或不唯一，请通过 devices 核对完整 by-path 路径")
    return matches[0]


def set_ports(mapping):
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("需要两个不同的端口")
    for role, path in mapping.items():
        check_port(role, path)
    if len({Path(d).resolve() for d in mapping.values()}) != len(mapping):
        raise ValueError("两个端口指向同一设备")
    core.write_yaml(port_file(), mapping, archive=True)
    print("已更新本机端口", mapping, "请遮挡镜头核对机位。")


def check_port(role, path):
    if not path or not Path(path).is_char_device():
        raise ValueError(f"{LABELS[role]}尚未在 USB 上就绪，端口 {path}。未创建新轮次。")
    item = cameras.identity(path)
    if (item.get("idVendor"), item.get("idProduct")) not in ((MODEL, SONIX) if role == "wrist" else (MODEL,)):
        raise ValueError("设备型号和原记录不符，请复核实体相机")
    return item


def read_stream(path, *, preview=False, count=30):
    """Probe only the team raw stream. Do not scale or switch resolutions."""
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    window = "C01 | Q / Esc exit | No recording"
    shown = False
    try:
        if not cap.isOpened():
            raise ValueError("无法打开，请确认其他窗口未占用")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        def read():
            ok, im = cap.read()
            if not ok or im is None:
                raise ValueError("读取中断，检查 USB 连接及相机占用")
            capture.require_live_size(im.shape[1::-1])
            return im

        frame = read()
        for _ in range(count - 1):
            frame = read()
        fmt = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", errors="replace")
        if not fmt.isprintable() or "�" in fmt:
            raise ValueError("未报告有效像素格式")
        fps = cap.get(cv2.CAP_PROP_FPS)
        found = capture.detect_board(frame)["found"]
        print(f"实际出图 {count}/{count} 帧，640×480 {fmt}，五圆和方向码完整 {found}", flush=True)
        if preview:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            shown = True
            while True:
                cv2.imshow(window, capture.draw_detection(frame, capture.detect_board(frame)))
                if (
                    cv2.waitKey(5) & 255 in (27, ord("q"))
                    or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
                frame = read()
        return {"image_size": [640, 480], "fourcc": fmt, "fps": fps if 0 < fps < 1000 else 30}
    finally:
        cap.release()
        if shown:
            cv2.destroyWindow(window)


def probe():
    devices = physical_cameras()
    roles = {v: LABELS[k] for k, v in configured_ports().items()}
    print(f"检测到 {len(devices)} 个 USB 相机视频入口，同机附加节点不重复计数。", flush=True)
    for path, item in devices:
        print(roles.get(path, "未分配"), item.get("usb_port"), item["resolved_node"], path, flush=True)
        if (item.get("idVendor"), item.get("idProduct")) not in (MODEL, SONIX):
            print("其他型号，未自动试读。")
            continue
        try:
            read_stream(path)
        except (ValueError, OSError, cv2.error) as exc:
            print(exc)


def photo(root, purpose, number):
    if not re.fullmatch(r"Q\d{2,}", number):
        raise ValueError("使用实际图号，例如 Q01，不要带文件扩展名")
    return core.image_directory(root, purpose) / (number + ".png")


def main():
    parser = argparse.ArgumentParser(
        description="主摄和腕摄均采集 640×480 原图。devices 查看端口，probe 短暂试读，不保存照片。"
    )
    parser.add_argument("role", choices=["devices", "probe", "top", "wrist", "pair"])
    parser.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=[
            "status",
            "probe",
            "preview",
            "only",
            "start",
            "more",
            "fit",
            "independent",
            "check",
            "board",
            "solve",
            "points",
            "pick",
            "validate",
            "objects",
            "locate",
            "map",
        ],
    )
    parser.add_argument("args", nargs="*")
    parser.add_argument("--round", type=int)
    parser.add_argument("--legacy640", action="store_true", help="访问旧版单独的主摄640或腕摄640文件夹")
    parser.add_argument("--port", help="单机口，如 2.2")
    parser.add_argument("--top-port", help="双摄主摄口")
    parser.add_argument("--wrist-port", help="双摄腕摄口")
    parser.add_argument("--printed-center-distance", type=float, help="首次创建模板时必填，实测同排圆心距 mm")
    parser.add_argument("--block-height", type=float)
    parser.add_argument("--box-height", type=float)
    a = parser.parse_args()
    if a.action != "start" and (
        any(v is not None for v in (a.printed_center_distance, a.block_height, a.box_height))
    ):
        parser.error("采集模式和新模板尺寸仅用于 start")
    if a.role == "pair":
        if not a.top_port or not a.wrist_port:
            parser.error("pair --top-port 主摄口 --wrist-port 腕摄口")
        set_ports({"top": by_port(a.top_port), "wrist": by_port(a.wrist_port)})
        return
    if a.role == "probe":
        probe()
        return
    if a.role == "devices":
        print(json.dumps(cameras.inventory(), ensure_ascii=False, indent=2))
        return
    role, op = a.role, a.action
    if len(a.args) != {"solve": 1, "pick": 1, "locate": 1, "map": 4}.get(op, 0):
        parser.error("solve/pick/locate 后接 Q01 等图号，map 后接 图号 u v block_top 或 box_rim")
    if op == "only":
        if not a.port:
            parser.error("only --port 实际端口，例如 2.2")
        set_ports({role: by_port(a.port)})
        return
    if a.port or a.top_port or a.wrist_port:
        parser.error("指定端口请使用 only 或 pair")
    path = configured_ports().get(role)
    if op in ("start", "more", "independent", "points", "objects", "board", "probe", "preview") and not path:
        raise ValueError(f"{LABELS[role]}当前未分配。核对接线后用 {role} only --port 实际端口 或 pair 设置。")
    if op in ("probe", "preview"):
        check_port(role, path)
        print(LABELS[role], path, flush=True)
        read_stream(path, preview=op == "preview")
        return
    if role == "wrist" and op not in ("status", "start", "more", "fit", "independent", "check"):
        raise ValueError("腕摄仅做本机位的内参和独立检查。固定外参只适用于主摄。")
    collection = ROOT / "图片"
    if a.legacy640:
        collection /= "主摄640" if role == "top" else "腕摄640"
    elif role == "wrist":
        collection /= "腕摄"
    if op == "status":
        print(
            LABELS[role],
            path or "当前未分配",
            "\n端口在线",
            bool(path and Path(path).is_char_device()),
            "\n图片目录",
            collection,
        )
        if not (collection / "current_round.yaml").exists():
            print("尚未建立采集轮。确认机位后使用", role, "start")
            return
    if op == "start":
        if a.round is not None or a.legacy640:
            raise ValueError("start 只用于新一轮，续拍使用 more")
        identity = check_port(role, path)
        mode = read_stream(path)
        mode["capture_usb_model"] = [identity["idVendor"], identity["idProduct"]]
        template = ROOT / "data/calibration" / ("C01" if role == "top" else "C01_wrist")
        if not template.exists():
            if a.printed_center_distance is None:
                parser.error("首次采集请设置 --printed-center-distance，单位 mm")
            core.init_session(
                template, a.block_height, a.box_height, a.printed_center_distance, role=role, device=path
            )
        settings = core.read_yaml(template / "setup.yaml")
        if core.camera_role(settings) != role:
            raise ValueError("模板机位不匹配")
        for value, key in (
            (a.printed_center_distance, "printed_center_distance_mm"),
            (a.block_height, "block_top_height_mm"),
            (a.box_height, "box_rim_height_mm"),
        ):
            if value is not None and settings.get(key) != value:
                parser.error("实测尺寸与已有模板不同，请用 calibration init 新建独立模板")
        root = rounds.create_round(collection, template)
        cfg = core.read_yaml(root / "setup.yaml")
        if cfg["camera_device"] != path or any(cfg.get(k) != v for k, v in mode.items()):
            cfg.update(camera_device=path, **mode)
            core.write_yaml(root / "setup.yaml", cfg, archive=True)
    else:
        if not (collection / "current_round.yaml").is_file():
            raise ValueError(f"该机位还没有采集轮，请先执行 {role} start")
        root = rounds.select_round(collection, a.round)
    cfg = core.read_yaml(root / "setup.yaml")
    if core.camera_role(cfg) != role or cfg["synthetic"]:
        raise ValueError("机位不匹配或为模拟数据")
    print("当前轮", root, flush=True)
    print("本轮成像", *cfg["image_size"], cfg["fourcc"], "记录端口", cfg["camera_device"], flush=True)
    if op == "status":
        print(
            "拟合图", len(list(root.glob("Q*.png"))), "独立图", len(list((root / "独立检查").glob("Q*.png")))
        )
        intr = core.read_yaml(root / f"{role}_intrinsics.yaml")
        print("内参", intr["status"])
        if intr.get("reused_from"):
            print(
                "本轮沿用内参，来源", intr["reused_from"]["path"], "采用", len(intr["accepted_images"]), "张"
            )
        if role == "top":
            print(
                "外参采图",
                len(list(core.image_directory(root, "extrinsics").glob("Q*.png"))),
                "主摄到基座",
                core.read_yaml(root / "top_to_base.yaml")["status"],
            )
        return
    purposes = {
        "start": "intrinsics",
        "more": "intrinsics",
        "independent": "intrinsics_validation",
        "board": "extrinsics",
        "points": "validation",
        "objects": "objects",
    }
    if op in purposes:
        if cfg["camera_device"] != path:
            raise ValueError("当前端口与本轮记录不一致，请恢复原接线或确认实物后 start 新轮。")
        if op != "start":
            identity = check_port(role, path)
            expected = cfg.get("capture_usb_model")
            if expected is None:
                for entry in sorted(root.glob("Q*.yaml")) + [root / f"{role}_intrinsics.yaml"]:
                    camera = core.read_yaml(entry).get("camera_identity") or {}
                    if camera.get("idVendor") and camera.get("idProduct"):
                        expected = [camera["idVendor"], camera["idProduct"]]
                        break
            if expected and [identity["idVendor"], identity["idProduct"]] != expected:
                raise ValueError("本轮相机型号已改变，请确认实物后另开新轮。")
        print("请先遮挡再移开当前镜头核对机位。按 S 保存原图，按 Q 退出。", flush=True)
        capture.capture(root, purposes[op])
    elif op == "fit":
        workflow.intrinsics(root)
    elif op == "check":
        workflow.check_intrinsics(root)
    elif op == "solve":
        workflow.extrinsics(root, photo(root, "extrinsics", a.args[0]))
    elif op == "pick":
        capture.pick_pixel(root, photo(root, "validation", a.args[0]))
    elif op == "locate":
        capture.pick_pixel(root, photo(root, "objects", a.args[0]))
    elif op == "validate":
        result = workflow.validate(root)
        print(json.dumps(result["xy_by_surface_mm"], ensure_ascii=False, indent=2))
        if not result["passed"]:
            raise ValueError("未达标，请查看 validation.csv")
    elif op == "map":
        n, u, v, surface = a.args
        result = workflow.map_pixel(root, photo(root, "objects", n), [float(u), float(v)], surface, False)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError, cv2.error) as err:
        raise SystemExit("未完成：" + str(err)) from err
