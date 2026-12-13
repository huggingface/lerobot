# 用途  离线合成同一次演示的手机全景、主摄、腕摄。连续 30 秒，无变速，无中间剪切。
# 环境  conda activate dualarmlab，需要 FFmpeg、ffprobe 和 Noto Sans CJK 字体。
# 输入  录像目录含 top.mp4、wrist.mp4。两个起点是同一个动作在手机、双摄原片中的秒数。
# 帮助  python scripts/DualArmLab/compose_video.py --help
# 示例  python scripts/DualArmLab/compose_video.py 录像目录 手机.MOV --phone-start 5.1 --camera-start 12.8
"""把三路实拍画面按指定起点合成一段 1920×1080 的原速横屏视频。默认静音，保留原片。"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FPS = 30
SECONDS = 30
FRAMES = FPS * SECONDS
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
PROJECT_TITLE = "面向小批量装配的视觉引导样件回收系统"


def tool(name: str) -> str:
    program = shutil.which(name, path=str(Path(sys.executable).parent)) or shutil.which(name)
    if not program:
        raise FileNotFoundError(f"当前环境找不到 {name}")
    return program


def inspect_video(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"找不到视频 {path}")
    result = subprocess.run(
        [
            tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration,nb_frames,width,height,avg_frame_rate:format=duration",
            "-of",
            "json",
            str(path.resolve()),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise ValueError(f"{path.name} 没有视频轨道")
    return {**data.get("format", {}), **data["streams"][0]}


def check_source(path: Path, start: float) -> None:
    if not math.isfinite(start) or start < 0:
        raise ValueError("起点必须是非负秒数")
    info = inspect_video(path)
    if "duration" in info and float(info["duration"]) - start < SECONDS - 0.5 / FPS:
        raise ValueError(f"{path.name} 从 {start:g} 秒起不足 {SECONDS} 秒，请选更早的共同起点或换一条原片")


def layout() -> str:
    """所有标识都放在画面外。保留完整视野，遇到短片立即结束合成。"""
    regular = FONT_DIR / "NotoSansCJK-Regular.ttc"
    bold = FONT_DIR / "NotoSansCJK-Bold.ttc"
    if not regular.is_file() or not bold.is_file():
        raise FileNotFoundError("合成需要 Noto Sans CJK 字体，请检查 fonts-noto-cjk")
    accent, white, grey, line = "0x63E4CC", "0xF2F7FA", "0xA5B6CC", "0x304154"

    def text(label: str, x: int, y: int, size: int, color: str, heavy: bool = False) -> str:
        font = bold if heavy else regular
        return f"drawtext=fontfile={font}:text='{label}':x={x}:y={y}:fontsize={size}:fontcolor={color}"

    def box(x: int, y: int, w: int, h: int, color: str) -> str:
        return f"drawbox=x={x}:y={y}:w={w}:h={h}:color={color}:t=fill"

    background = [
        f"color=c=0x0C1522:s=1920x1080:r={FPS}:d={SECONDS}",
        box(32, 42, 8, 32, accent),
        text("DualArmLab", 56, 42, 34, white, True),
        box(286, 44, 2, 28, line),
        text("SO-101", 312, 48, 26, grey, True),
        text(PROJECT_TITLE, 32, 106, 50, white, True),
        text("01", 32, 936, 28, accent, True),
        text("操作全景", 92, 932, 32, white, True),
        text("原速 · 连续拍摄", 1060, 936, 26, grey),
        text("02", 1312, 36, 26, accent, True),
        text("桌面俯视", 1370, 32, 30, white, True),
        text("03", 1312, 564, 26, accent, True),
        text("腕部视角", 1370, 560, 30, white, True),
    ]
    graph = [",".join(background) + "[base]"]
    # 进度条限定在手机画面下方，不遮盖夹爪和物体。
    graph.append(f"color=c={accent}:s=1248x4:r={FPS}:d={SECONDS}[bar]")
    graph.append(f"color=c={line}:s=1248x4:r={FPS}:d={SECONDS}[track]")
    graph.append(f"[track][bar]overlay=x='-1248+1248*n/{FRAMES}':y=0:shortest=1[progress]")
    graph.append("[base][progress]overlay=32:1012:shortest=1[layer0]")
    for i, (x, y, width, height) in enumerate(
        ((32, 188, 1248, 702), (1312, 84, 576, 432), (1312, 612, 576, 432))
    ):
        graph.append(
            f"[{i}:v:0]fps={FPS}:start_time=0,scale={width}:{height}:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2:flags=lanczos,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x060C14,"
            f"setsar=1,format=yuv420p[view{i}]"
        )
        graph.append(
            f"[layer{i}][view{i}]overlay={x}:{y}:shortest=1:eof_action=endall:repeatlast=0[layer{i + 1}]"
        )
    return ";".join(graph)


def compose(
    folder: Path, phone: Path, phone_start: float, camera_start: float, *, audio: bool = False
) -> Path:
    output = folder / "DualArmLab_三机位_30秒.mp4"
    if output.exists():
        raise FileExistsError(f"成片已存在，请先重命名或移走 {output}")
    sources = [(phone, phone_start), (folder / "top.mp4", camera_start), (folder / "wrist.mp4", camera_start)]
    cmd = [
        tool("ffmpeg"),
        "-nostdin",
        "-n",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-filter_complex_threads",
        "2",
    ]
    for path, start in sources:
        check_source(path, start)
        cmd.extend(["-ss", str(start), "-i", str(path.resolve())])
    cmd.extend(["-filter_complex", layout(), "-map", "[layer3]"])
    if audio:
        cmd.extend(["-map", "0:a:0", "-c:a", "aac", "-b:a", "160k"])
    else:
        cmd.append("-an")
    cmd.extend(
        [
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-t",
            str(SECONDS),
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "passthrough",
            "-movflags",
            "+faststart",
        ]
    )
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        partial = Path(temp) / "render.mp4"
        subprocess.run([*cmd, str(partial)], check=True)
        info = inspect_video(partial)
        if (
            (info["width"], info["height"]) != (1920, 1080)
            or info.get("avg_frame_rate") != f"{FPS}/1"
            or int(info.get("nb_frames", 0)) != FRAMES
            or abs(float(info["duration"]) - SECONDS) > 0.001
        ):
            raise ValueError("三路有效画面未覆盖完整 30 秒，未输出成片。请核对同步点和素材。")
        # 在同一目录验证成功后再发布文件，不覆盖已有同名成片。
        output.hardlink_to(partial)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="示例  python scripts/DualArmLab/compose_video.py 录像目录 手机.MOV --phone-start 5.1 --camera-start 12.8",
    )
    parser.add_argument("folder", type=Path, help="record_video.py 生成的本次录像目录")
    parser.add_argument("phone", type=Path, help="手机原视频文件")
    parser.add_argument("--phone-start", type=float, required=True, help="手机原片的成片起点，单位为秒")
    parser.add_argument(
        "--camera-start", type=float, required=True, help="两路 USB 原片的同一成片起点，单位为秒"
    )
    parser.add_argument("--audio", action="store_true", help="保留手机原声，手机素材需要有音轨")
    args = parser.parse_args()
    try:
        print("正在合成三路原速画面…", flush=True)
        output = compose(
            args.folder.expanduser(),
            args.phone.expanduser(),
            args.phone_start,
            args.camera_start,
            audio=args.audio,
        )
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"音视频处理失败。{exc.stderr or '请检查上方 FFmpeg 的提示。'}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"合成中止。{exc}\n")
    print(f"已验证 1920×1080，30 FPS，900 帧。成片  {output}")


if __name__ == "__main__":
    main()
