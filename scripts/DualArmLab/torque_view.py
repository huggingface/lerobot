# 用途  绘制从臂示意图、J1–J6 状态和操作按钮，本模块不读写串口。
# 入口  内部模块，由 torque.py 的面板调用。无须单独运行此文件。
# 帮助  python scripts/DualArmLab/torque.py panel --help
# 示例  python scripts/DualArmLab/torque.py panel
# 说明  面板启动会读取从臂状态，锁定和卸力按钮会操作真机。
"""力矩窗口的显示层。用 Pillow 排版，避免无 Xft 的 Tk 将中文字形替换成点阵字。"""

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING or __package__:
    from .joints import JOINTS, joint_label
else:
    from joints import JOINTS, joint_label

BG = "#0e1521"
WHITE = "#eff5ff"
MUTED = "#a6b8ce"
BLUE = "#68bcff"
WIDTH = 888
ACTIONS = (("status", "刷新状态", 232), ("lock", "锁定当前位置", 324), ("unlock", "卸力", 260))
_STATES = {
    0: ("已卸力", "#50e0bd", "#123730"),
    1: ("有力矩", "#ffbe68", "#39291c"),
    None: ("未知", MUTED, "#243043"),
}


@lru_cache(maxsize=24)
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    weight = "Bold" if bold else "Regular"
    # Ubuntu 上 Noto 字体集合的第 3 个字族为简体中文。
    for file, index in (
        (f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", 2),
        ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
        ("NotoSansCJK-Regular.ttc", 2),
        ("msyh.ttc", 0),
        ("DroidSansFallbackFull.ttf", 0),
        ("DejaVuSans.ttf", 0),
    ):
        try:
            return ImageFont.truetype(file, size * 2, index=index)
        except OSError:
            continue
    raise RuntimeError("未找到可用字体，请安装 Noto Sans CJK。")


class _Layer:
    """Design coordinates are in logical pixels, drawn at double resolution."""

    def __init__(self, w: int, h: int):
        self.image = Image.new("RGB", (2 * w, 2 * h), BG)
        self.draw = ImageDraw.Draw(self.image)

    def text(
        self, x: int, y: int, value: str, size: int, color: str, bold: bool = False, anchor: str = "l"
    ) -> None:
        # Geometric centering keeps Chinese, digits and English on the same optical line.
        font = _font(size, bold)
        a, b, c, d = self.draw.textbbox((0, 0), value, font=font)
        dx = {"l": a, "m": (a + c) // 2, "r": c}[anchor]
        self.draw.text((2 * x - dx, 2 * y - (b + d) // 2), value, fill=color, font=font)

    def box(self, x: int, y: int, w: int, h: int, r: int, fill: str, outline: str | None = None) -> None:
        self.draw.rounded_rectangle(
            (2 * x, 2 * y, 2 * (x + w) - 1, 2 * (y + h) - 1),
            radius=2 * r,
            fill=fill,
            outline=outline,
            width=2,
        )

    def dot(self, x: int, y: int, r: int, color: str) -> None:
        self.draw.ellipse((2 * (x - r), 2 * (y - r), 2 * (x + r), 2 * (y + r)), fill=color)

    def line(self, points: list[tuple[int, int]], color: str, width: int = 2) -> None:
        self.draw.line([(2 * x, 2 * y) for x, y in points], fill=color, width=2 * width, joint="curve")

    def finish(self, scale: float) -> Image.Image:
        return self.image.resize(
            tuple(round(s * scale / 2) for s in self.image.size), Image.Resampling.LANCZOS
        )


def _arm(layer: _Layer, x: int, y: int, joint: int) -> None:
    # 从底座往夹爪依次标记真实电机编号；蓝色只表示位置，力矩状态单独显示。
    pivots = [(x + a, y + b) for a, b in [(16, 63), (16, 47), (40, 13), (77, 25), (91, 35), (103, 43)]]
    line = "#637f9f"
    for a in range(4, 120, 10):
        for b in range(5, 70, 10):
            layer.draw.point((2 * (x + a), 2 * (y + b)), fill="#56708d")
    layer.box(x + 1, y + 66, 31, 5, 2, line)
    layer.box(x + 6, y + 60, 21, 7, 2, line)
    layer.line(pivots[:4], line, 9)
    layer.line(pivots[:4], "#27394f", 4)
    layer.line(pivots[3:], line, 6)
    layer.line([(x + 103, y + 43), (x + 112, y + 41), (x + 119, y + 47)], line, 3)
    layer.line([(x + 103, y + 43), (x + 103, y + 52), (x + 110, y + 58)], line, 3)
    for px, py in pivots:
        layer.dot(px, py, 5, line)
        layer.dot(px, py, 3, "#1b283a")
    px, py = pivots[joint - 1]
    layer.dot(px, py, 10, "#1c4367")
    layer.dot(px, py, 7, BLUE)
    layer.dot(px, py, 5, "#1255aa")
    layer.dot(px, py, 3, WHITE)


def dashboard(device: str, port: str, states: dict[str, int] | None, scale: float = 1) -> Image.Image:
    """Render a read-only snapshot, independent from serial I/O."""
    layer = _Layer(WIDTH, 258)
    layer.box(24, 22, 48, 48, 14, "#163354", "#25476f")
    layer.line([(34, 58), (50, 58)], BLUE, 3)
    layer.line([(42, 58), (42, 51), (52, 34), (61, 44)], BLUE, 4)
    for x, y in [(42, 51), (52, 34)]:
        layer.dot(x, y, 5, BLUE)
        layer.dot(x, y, 2, "#163354")
    layer.line([(57, 48), (57, 44), (61, 41), (65, 44), (65, 48)], BLUE)
    layer.text(86, 33, "从臂力矩", 22, WHITE, True)
    layer.box(190, 21, 70, 24, 6, "#223249")
    layer.text(225, 33, "SO-101", 13, "#bcd5f2", True, "m")
    serial = Path(port).name.removesuffix("-if00").rsplit("_", 1)[-1]
    layer.text(87, 62, f"{device}    ·    SN  {serial}", 14, MUTED)
    count = sum(states.values()) if states is not None else None
    summary = {None: "状态未知", 0: "全部已卸力", 6: "全部有力矩"}.get(count, f"{count} 轴有力矩")
    _, color, tint = _STATES[None if count is None else int(count > 0)]
    layer.box(738, 28, 126, 36, 18, tint)
    layer.dot(758, 46, 4, color)
    layer.text(812, 46, summary, 15, color, True, "m")
    for name, number in JOINTS.items():
        x = 24 + (number - 1) * 142
        state = states[name] if states is not None else None
        label, tone, _ = _STATES[state]
        layer.box(x, 94, 130, 164, 14, "#172233", "#624936" if state else "#2a3a50")
        layer.text(x + 65, 119, joint_label(name), 23, WHITE, True, "m")
        _arm(layer, x + 5, 137, number)
        layer.line([(x + 13, 216), (x + 117, 216)], "#2b3a4d", 1)
        layer.dot(x + 36, 236, 3, tone)
        layer.text(x + 71, 236, label, 14, tone, True, "m")
    return layer.finish(scale)


def _control_icon(layer: _Layer, x: int, y: int, kind: str, color: str) -> None:
    if kind == "status":
        layer.draw.arc((2 * x - 15, 2 * y - 15, 2 * x + 15, 2 * y + 15), -38, 264, fill=color, width=4)
        layer.line([(x + 1, y - 3), (x + 7, y - 3), (x + 7, y - 9)], color)
    else:
        layer.box(x - 8, y - 1, 16, 11, 3, color)
        px = x if kind == "lock" else x + 5
        layer.draw.arc((2 * px - 10, 2 * y - 19, 2 * px + 10, 2 * y + 1), 180, 360, fill=color, width=4)
        layer.line([(px - 4, y - 5), (px - 4, y)], color)
        if kind == "lock":
            layer.line([(px + 4, y - 5), (px + 4, y)], color)
        layer.dot(x, y + 4, 2, BG)


def control(kind: str, title: str, width: int, state: str, scale: float = 1) -> Image.Image:
    """Render the default, hover and disabled appearances of a native Tk button."""
    normal, hover, border, fg = {
        "status": ("#202d40", "#2a405b", "#344861", WHITE),
        "lock": ("#246ae6", "#357ef9", "#387ef3", WHITE),
        "unlock": ("#3b222e", "#542a39", "#8f4052", "#ff9b9e"),
    }[kind]
    fill = hover if state == "hover" else normal
    if state == "disabled":
        fill, border, fg = "#1b2533", "#283547", "#788ca5"
    layer = _Layer(width, 50)
    layer.box(0, 0, width, 50, 10, fill, border)
    _control_icon(layer, width // 2 - len(title) * 8 - 6, 25, kind, fg)
    layer.text(width // 2 + 14, 25, title, 16, fg, True, "m")
    return layer.finish(scale)


def notice(message: str, error: bool, scale: float = 1) -> Image.Image:
    """Keep error text visible without changing button positions on short messages."""
    lines = []
    font = _font(14, False)
    for paragraph in message.splitlines():
        line = ""
        for char in paragraph:
            if font.getlength(line + char) > (WIDTH - 52) * 2:
                lines.append(line)
                line = ""
            line += char
        lines.append(line)
    height = 54 + max(0, len(lines) - 2) * 21
    layer = _Layer(WIDTH, height)
    for i, line in enumerate(lines):
        layer.text(
            26, (height - 21 * (len(lines) - 1)) // 2 + i * 21, line, 14, "#ffa4a4" if error else MUTED
        )
    return layer.finish(scale)


def footer(scale: float = 1) -> Image.Image:
    """Keep the release warning visible in every device state."""
    layer = _Layer(WIDTH, 62)
    amber = "#f7bb69"
    layer.line([(25, 37), (33, 23), (41, 37), (25, 37)], amber)
    layer.line([(33, 28), (33, 32)], amber)
    layer.dot(33, 35, 1, amber)
    layer.text(51, 31, "卸力前请支撑好从臂，避免下落。", 14, amber)
    layer.text(862, 31, "遥操期间请在原终端按 Ctrl+C 停止", 14, MUTED, False, "r")
    return layer.finish(scale)
