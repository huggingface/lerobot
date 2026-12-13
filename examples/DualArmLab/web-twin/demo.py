"""Deterministic synthetic SO-101 encoder samples. No device files are read."""

from math import cos, pi, sin


def make_demo() -> list[list[float]]:
    def arm(t: float) -> list[int]:
        phase = 2 * pi * t / 10
        degrees = [35 * sin(phase), -50 - 12 * cos(2 * phase), 45 + 20 * sin(2 * phase),
                   28 + 20 * cos(2 * phase), 30 * sin(phase)]
        opening = 50 + 40 * cos(phase)
        return [round(2048 + value * 4095 / 360) for value in degrees] + [round(4095 * opening / 100)]

    return [[i / 20, *arm(i / 20), *arm(max(0, i - 2) / 20)] for i in range(798)]
