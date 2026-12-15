# 用途  只计算从臂 J6 目标，复用执行循环里已经采集的反馈，不访问串口。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  executor.py 每个运动会话创建一个 GripperController。
# 帮助  python scripts/DualArmLab/so101.py teleoperate --help
# 示例  python -m pytest -q tests/scripts/test_gripper.py
# 说明  示例只用模拟反馈测试接触、夹持和释放，不上力。
"""Contact-aware position control. All positions are in follower encoder counts."""

from collections import deque
from math import ceil

# 本机试验值。电流和负载均为驱动原值，闭合受阻时负载为负，不能换算成夹持力。
CONTACT_CURRENT = 200
CLOSING_LOAD = -300
CONTACT_FRAMES = 4
STILL_COUNTS = 3
RELIEF_FRAMES = 4


class GripperController:
    """J6 开度随刻度增大。接触后根据电流减小闭合量，继续捏手柄只更新松手起点。"""

    def __init__(self, minimum: int, maximum: int) -> None:
        span = maximum - minimum
        self._maximum = maximum
        self._gap = ceil(span * 0.02)  # 至少落后 2% 行程
        self._preload = span // 100  # 保持目标最多比接触点多闭合 1% 行程
        self._release = ceil(span * 0.01)
        self._relief_step = ceil(self._preload / 4)
        self._samples: deque[int] = deque(maxlen=CONTACT_FRAMES)
        self.state = "自由跟随"
        self.contact_raw: int | None = None
        self._tightest = 0
        self._hold = 0
        self._pressing_frames = 0
        self.relief_raw = 0

    def _regulate(self, previous: int, position: int, current: int, load: int) -> int:
        """只在实际下发保持目标后调节。电流回落时不主动重新夹紧。"""
        if previous != self._hold or current < CONTACT_CURRENT or load >= 0 or position <= self._hold:
            self._pressing_frames = 0
            return self._hold

        self._pressing_frames += 1
        if self._pressing_frames >= RELIEF_FRAMES and self.contact_raw is not None:
            # 每次调节后重新积累反馈，避免把同一段滞后读数当作多次加压。
            # 最多退到接触点，不主动张开，也不越过当前实测位置或校准上限。
            self._hold = min(self._hold + self._relief_step, self.contact_raw, position, self._maximum)
            self.relief_raw = self._hold - previous
            self._pressing_frames = 0
        return self._hold

    def command(self, *, request: int, previous: int, position: int, current: int, load: int) -> int:
        """输入从臂坐标目标、上帧实际指令和本帧写入前的反馈。"""
        self.relief_raw = 0
        if self.contact_raw is not None:
            self._tightest = min(self._tightest, request)
            if self.state == "夹持保持" and request - self._tightest < self._release:
                return self._regulate(previous, position, current, load)

            # 手柄可能已捏到底。先从接触点张开少许，等绝对开度追上再交还控制，
            # 避免松手第一帧又向闭合端运动。
            self.state = "释放跟随"
            opening = min(self._maximum, self.contact_raw + self._release)
            if request < opening:
                return opening
            self.contact_raw = None
            self.state = "自由跟随"
            return request

        # 本帧反馈对应上帧命令。新请求也必须仍在尝试闭合，不能把张开当成接触。
        if (
            request > previous + 1
            or position - max(previous, request) < self._gap
            or current < CONTACT_CURRENT
            or load > CLOSING_LOAD
        ):
            self._samples.clear()
            self.state = "自由跟随"
            return request

        self._samples.append(position)
        if len(self._samples) < CONTACT_FRAMES or max(self._samples) - min(self._samples) > STILL_COUNTS:
            self.state = "疑似接触"
            return request

        self._samples.clear()
        self.state = "夹持保持"
        self.contact_raw = position
        self._tightest = request
        self._pressing_frames = 0
        self._hold = min(self._maximum, max(request, previous, position - self._preload))
        return self._hold
