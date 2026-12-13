"""
界面使用说明
1. 在 web-twin 目录运行 python3 live.py，浏览器打开 http://127.0.0.1:8765/。
   只用手动仿真和历史回放时，可直接双击 DualArmLab.html。
2. 手动仿真：拖动 J1–J6 滑块。取消“从臂跟随主臂”可单独选臂；“初始姿态”复位双臂。
   点“开始采集”，操作后点“停止采集”，再点“导出 CSV”。刷新前请导出，采集中不能换模式。
3. 实机同步：已有 DualArmLab 遥操程序输出日志时，点“实机同步”查看两臂实测值。
   等待表示还没有新数据；超时会保留最后姿态。页面只读，退出同步不会停止真实机械臂。
4. 历史回放：点“历史回放”查看内置示例，或“导入 CSV”载入本页导出的文件。
   点“播放”或拖动时间条，可调倍速。导入双臂 robot.csv 前先选择度数或旧版归一化。
5. 黑色为主臂，白色为从臂。J1–J5 显示度数，J6 为开度百分比，0% 表示闭合。
   左上角可切换自由、全局、从臂腕部和俯视视角。“复位视角”只改变镜头。
"""

import argparse
import json
import math
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("DualArmLab.html")
LOGS = Path.home() / "dualarmlab-logs" / "teleop"


def snapshot(path: Path) -> dict:
    # Read a bounded tail even when attaching halfway through a long session.
    with path.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, 2) - 65536))
        lines = stream.read().split(b"\n")
    if len(lines) < 2:
        return {"state": "waiting"}
    row = json.loads(lines[-2])
    if row["event"] == "stop":
        return {"state": "stopped"}
    if row["event"] != "frame":
        return {"state": "waiting"}
    stamp = datetime.fromisoformat(row["time"]).timestamp()
    if not -0.1 <= time.time() - stamp <= 0.5:
        return {"state": "stale"}
    joints = [row[arm][f"J{i}"] for arm in ("leader", "follower") for i in range(1, 7)]
    if not all(type(v) in (int, float) and math.isfinite(v) and abs(v) <= 360 for v in joints):
        return {"state": "invalid"}
    return {"state": "live", "joints": joints, "time": stamp}


def events(directory: Path):
    path = None
    scan = 0
    last = None
    heartbeat = 0
    while True:
        now = time.monotonic()
        try:
            if now >= scan:
                path = max(directory.glob("teleop_*.jsonl"), default=None)
                scan = now + 0.25
            data = snapshot(path) if path else {"state": "waiting"}
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            data = {"state": "invalid"}
        if data != last or now >= heartbeat:
            yield json.dumps(data, allow_nan=False).encode()
            last = data
            heartbeat = now + 1
        time.sleep(0.008 if data["state"] == "live" else 0.05)


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
            self.send_error(403)
            return
        if self.path not in ("/", "/feedback"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8" if self.path == "/" else "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.end_headers()
        try:
            if self.path == "/":
                self.wfile.write(PAGE.read_bytes().replace(b"<html ", b"<html data-live ", 1))
                return
            self.connection.settimeout(2)
            for data in events(self.server.logs):
                self.wfile.write(b"data: " + data + b"\n\n")
        except OSError:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.logs = args.logs
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
