# 用途  双摄分别录像。加 --teleop 后，只有双路已录制且在终端手动确认才启动真实遥操。
# 环境  仓库根目录，conda activate dualarmlab。默认保存到 ~/dualarmlab-videos/，不上传。
# 配置  读取 configs/DualArmLab/so101.yaml 的 wrist、top，不占用电脑内置相机。
# 入口  so101.py video 或直接运行本文件，参数相同。
# 帮助  python scripts/DualArmLab/so101.py video --help
# 示例  python scripts/DualArmLab/so101.py video --seconds 60
# 说明  --measure-only 不保存图像。--teleop 要求两路录像正常且在终端确认。
"""双机位本地录像。录像进程不连接机械臂，遥操沿用 so101.py 的预检、跟随与退出流程。"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import re
import signal
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import draccus
import numpy as np
import yaml

from lerobot.cameras import CameraConfig
from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.utils.import_utils import _av_available, require_package

if TYPE_CHECKING or _av_available:
    import av

if TYPE_CHECKING or __package__:
    from .calibration.cameras import local_camera_paths
    from .interface import SO101_CONFIG
else:
    from calibration.cameras import local_camera_paths
    from interface import SO101_CONFIG

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from multiprocessing.sharedctypes import Synchronized
    from multiprocessing.synchronize import Event

CONFIG = SO101_CONFIG
VIEWS = {"wrist": "腕摄", "top": "主摄"}
TIME_BASE = Fraction(1, 90000)
FRAME_TIMEOUT = 1.0


def camera_specs(path: Path) -> dict[str, OpenCVCameraConfig]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["robot"]["cameras"]
    ports = local_camera_paths() if path == CONFIG else {}
    if ports and set(ports) != set(VIEWS):
        raise ValueError("当前为单摄测试模式，双摄录像需要分别绑定主摄和腕摄")
    specs = {}
    for key, label in VIEWS.items():
        if ports:
            raw[key]["index_or_path"] = ports[key]
        spec = draccus.decode(CameraConfig, raw[key])
        if not isinstance(spec, OpenCVCameraConfig) or not isinstance(spec.index_or_path, Path):
            raise ValueError(f"{label} 需要 OpenCV 和固定的 V4L2 设备路径")
        device = spec.index_or_path
        node = device.resolve()
        match = re.fullmatch(r"/dev/video(\d+)", str(node))
        if not match or not device.is_char_device():
            raise ValueError(f"未找到{label} {device}，请检查 USB 连接和设备路径")
        if not (spec.width and spec.height and spec.fps):
            raise ValueError(f"请配置{label}的宽度、高度和帧率")
        specs[key] = replace(spec, index_or_path=int(match[1]), color_mode=ColorMode.RGB)
    if specs["top"].index_or_path == specs["wrist"].index_or_path:
        raise ValueError("两路指向同一相机，请核对设备路径")
    return specs


@contextmanager
def video_writer(
    path: Path, width: int, height: int, fps: int
) -> Iterator[Callable[[np.ndarray, int], None]]:
    """各原片保留实际采集时间，分片 MP4 每隔一个关键帧落盘。"""
    require_package("av", "av-dep")
    options = {"movflags": "frag_keyframe+empty_moov+default_base_moof", "flush_packets": "1"}
    with av.open(str(path), "w", options=options) as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = stream.time_base = TIME_BASE
        stream.codec_context.thread_count = 2
        stream.gop_size = fps
        stream.options = {"crf": "17", "preset": "veryfast", "tune": "zerolatency"}

        def write(image: np.ndarray, pts: int) -> None:
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = pts, TIME_BASE
            for packet in stream.encode(frame):
                output.mux(packet)

        try:
            yield write
        finally:
            for packet in stream.encode():
                output.mux(packet)


def preview_window(*, recording: bool) -> Callable[[dict[str, np.ndarray], float], None]:
    """预览不写入视频。关闭窗口只隐藏画面，停止键始终在终端。"""
    import tkinter as tk

    from PIL import Image, ImageTk

    root = tk.Tk()
    mode = "录像" if recording else "测速"
    root.title(f"DualArmLab  |  {mode}  ·  请在终端操作，Ctrl+C 停止")
    root.configure(bg="#101b2e")
    root.protocol("WM_DELETE_WINDOW", root.withdraw)
    tiles = {}
    photos = {}
    for i, (key, label) in enumerate(VIEWS.items()):
        tk.Label(root, text=label, bg="#101b2e", fg="white", font=("", 14)).grid(row=0, column=i, pady=6)
        tiles[key] = tk.Label(root, bg="#101b2e")
        tiles[key].grid(row=1, column=i, padx=4, pady=4)

    def refresh(images: dict[str, np.ndarray], seconds: float) -> None:
        root.title(f"DualArmLab  |  {mode} {seconds:.1f} 秒  ·  回到终端操作，Ctrl+C 停止")
        if root.state() != "withdrawn":
            for key, image in images.items():
                tile = tiles[key]
                photos[key] = ImageTk.PhotoImage(
                    Image.fromarray(image).resize((480, 360), Image.Resampling.BILINEAR)
                )
                tile.configure(image=photos[key])
        root.update()

    return refresh


def record(
    cameras: dict[str, OpenCVCamera],
    folder: Path,
    stop: Event,
    heartbeat: Synchronized,
    preview: bool,
    *,
    measure_only: bool = False,
    seconds: int | None = None,
) -> None:
    """两路共用单调时钟，以接收时间计时，丢帧不加速或缩短另一条轨道。"""
    show = preview_window(recording=not measure_only) if preview else None
    parent = mp.parent_process()
    with ExitStack() as stack:
        timing = stack.enter_context((folder / "时间戳.csv").open("x", encoding="utf-8-sig", newline=""))
        log = csv.writer(timing)
        log.writerow(["机位", "帧序号", "收到画面_相对秒", "原片时间_秒", "主机可用时间_ns"])
        writers = {}
        pools = {}
        pending: dict[str, deque[tuple[float, Future[None]]]] = {key: deque() for key in cameras}
        for key, cam in cameras.items():
            if measure_only:
                continue
            height, width = cam.read_latest(max_age_ms=1000).shape[:2]
            writers[key] = stack.enter_context(
                video_writer(folder / f"{key}.mp4", width, height, int(cam.fps))
            )
            # 每个编码器由自己的单线程顺序写入。先排空工作线程，再封装 MP4。
            pools[key] = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix=key))
        start = time.perf_counter()
        last = dict.fromkeys(cameras, start)
        counts = dict.fromkeys(cameras, 0)
        completed = last.copy()
        images = {}
        next_preview = start
        while not stop.is_set() and (parent is None or parent.is_alive()):
            if seconds is not None and time.perf_counter() - start >= seconds:
                break
            for key, cam in cameras.items():
                queue = pending[key]
                while queue and queue[0][1].done():
                    finished_at, future = queue.popleft()
                    future.result()
                    completed[key] = finished_at
                with cam.frame_lock:
                    stamp, frame = cam.latest_timestamp, cam.latest_frame
                if stamp is None or frame is None or time.perf_counter() - stamp > FRAME_TIMEOUT:
                    raise RuntimeError(f"{VIEWS[key]}连续 1 秒没有新画面，请检查 USB 连接")
                if stamp <= last[key]:
                    continue
                # 两路首帧 PTS 各为 0，之后共用 start。跨设备配对使用 CSV 中的主机时间。
                pts = round((stamp - start) / TIME_BASE) if counts[key] else 0
                if measure_only:
                    completed[key] = stamp
                else:
                    # 有界积压，避免磁盘停顿时无限缓存，或把排队当作写入成功。
                    if len(queue) >= 4:
                        finished_at, future = queue.popleft()
                        future.result(timeout=FRAME_TIMEOUT)
                        completed[key] = finished_at
                    queue.append((stamp, pools[key].submit(writers[key], frame, pts)))
                log.writerow(
                    [
                        VIEWS[key],
                        counts[key],
                        f"{stamp - start:.6f}",
                        "" if measure_only else f"{pts * float(TIME_BASE):.6f}",
                        round(stamp * 1e9),
                    ]
                )
                counts[key] += 1
                last[key], images[key] = stamp, frame
            # 等两个编码器都写出首个完整视频分片，不能把空的 MP4 文件头当成就绪。
            if all(counts[key] - len(pending[key]) > cam.fps for key, cam in cameras.items()):
                heartbeat.value = min(completed.values())
                now = time.perf_counter()
                if show and now >= next_preview:
                    show(images, now - start)
                    next_preview = now + 0.08
            stop.wait(0.002)
        for key, queue in pending.items():
            for stamp, future in queue:
                future.result(timeout=FRAME_TIMEOUT)
                completed[key] = stamp
        if all(counts[key] > cam.fps for key, cam in cameras.items()):
            heartbeat.value = min(completed.values())


@contextmanager
def open_cameras(specs: dict[str, OpenCVCameraConfig]) -> Iterator[dict[str, OpenCVCamera]]:
    """固定两路各等首帧最多 6 秒，任一路失败时关闭已连接的相机。"""
    with ExitStack() as stack:
        cameras = {}
        for key, spec in specs.items():
            print(
                f"打开{VIEWS[key]} /dev/video{spec.index_or_path}  {spec.width}×{spec.height}  {spec.fps} FPS",
                flush=True,
            )
            cam = OpenCVCamera(spec)
            cam.connect(warmup=False)
            stack.callback(cam.disconnect)
            try:
                cam.async_read(timeout_ms=6000)
            except TimeoutError as exc:
                raise TimeoutError(f"{VIEWS[key]}等了 6 秒还没有首帧") from exc
            cameras[key] = cam
        yield cameras


def camera_process(folder: Path, stop: Event, heartbeat: Synchronized, args: argparse.Namespace) -> None:
    # Ctrl+C 由主进程处理，等遥操清理完毕再封装两份视频。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with open_cameras(camera_specs(CONFIG)) as cameras:
            if not stop.is_set():
                record(
                    cameras,
                    folder,
                    stop,
                    heartbeat,
                    not args.no_preview,
                    measure_only=args.measure_only,
                    seconds=args.seconds,
                )
    except Exception as exc:
        print(
            f"\n双摄录像中断。{exc}\n若遥操已启动，仍需在终端按 Ctrl+C 停止遥操。",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1) from exc
    finally:
        heartbeat.value = 0.0


def confirm_teleop(healthy: Callable[[], bool], launch: Callable[[], None], *, preview: bool = True) -> None:
    if not healthy():
        raise RuntimeError("双摄未就绪，未启动遥操")
    if preview:
        print("请核对左侧腕摄和右侧主摄。手机录像可选，仅供展示或复核。")
    else:
        print("已关闭预览，请确认本轮已核对双摄机位。")
    print("支撑好从臂，清空运动范围，手离开从臂和夹口。")
    answer = input("在本终端输入 y 并回车，启动真机遥操（对齐后立即上力跟随）。其他输入结束录像 > ")
    if answer.strip().lower() != "y":
        print("已取消遥操。")
        return
    if not healthy():
        raise RuntimeError("双摄录像已中断，未启动遥操")
    launch()


def run(args: argparse.Namespace) -> None:
    if args.teleop:
        if not sys.stdin.isatty():
            raise ValueError("真机遥操需要在交互终端中手动确认")
        import termios

        if TYPE_CHECKING or __package__:
            from . import so101
        else:
            import so101

    folder = Path.home() / "dualarmlab-videos" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"本次双摄目录  {folder}", flush=True)
    ctx = mp.get_context("spawn")
    stop, heartbeat = ctx.Event(), ctx.Value("d", 0.0)
    worker = ctx.Process(target=camera_process, args=(folder, stop, heartbeat, args))

    def healthy() -> bool:
        return (
            worker.is_alive()
            and heartbeat.value > 0
            and time.perf_counter() - heartbeat.value < FRAME_TIMEOUT
        )

    worker.start()
    try:
        while worker.is_alive() and not heartbeat.value:
            worker.join(0.1)
        if not healthy():
            raise RuntimeError("双摄未能开始录像")
        if args.teleop:
            # 忽略相机启动前粘贴或误输入的字符，只接受看到就绪提示后的确认。
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        mode = "只测帧率，不保存画面" if args.measure_only else "正在分别录制 wrist.mp4 和 top.mp4"
        print(f"双摄已就绪，{mode}。可在本终端按 Ctrl+C 停止。", flush=True)
        if args.teleop:
            confirm_teleop(healthy, lambda: so101.main(["teleoperate"]), preview=not args.no_preview)
        else:
            worker.join()
    except (KeyboardInterrupt, EOFError):
        print("\n正在结束录像。")
    finally:
        stop.set()
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join()
        if worker.exitcode == 0:
            print(f"双摄进程已结束。目录  {folder}")
        else:
            print(f"录像异常，请核对目录中的文件  {folder}", file=sys.stderr)
    if worker.exitcode != 0:
        raise SystemExit(1)
    if TYPE_CHECKING or __package__:
        from .video_stats import report
    else:
        from video_stats import report
    report(folder)


if __name__ == "__main__":
    if TYPE_CHECKING or __package__:
        from . import so101
    else:
        import so101
    so101.main(["video", *sys.argv[1:]])
