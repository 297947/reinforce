"""Small dependency-free terminal progress displays for long pilot runs."""

from __future__ import annotations

import sys
import time
from typing import TextIO


class TerminalProgress:
    """Render one-line progress with rate, elapsed time, and ETA."""

    def __init__(
        self,
        total: int,
        label: str,
        stream: TextIO | None = None,
        width: int = 28,
    ) -> None:
        if total <= 0:
            raise ValueError("progress total must be positive")
        self.total = total
        self.label = label
        self.stream = stream or sys.stderr
        self.width = max(10, width)
        self.started = time.perf_counter()
        self.last_render = 0.0
        self.finished = False

    @staticmethod
    def _duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

    def update(self, current: int, force: bool = False) -> None:
        current = min(max(0, current), self.total)
        now = time.perf_counter()
        if not force and current < self.total and now - self.last_render < 0.25:
            return
        self.last_render = now
        elapsed = now - self.started
        rate = current / elapsed if elapsed > 0 else 0.0
        remaining = (self.total - current) / rate if rate > 0 else 0.0
        filled = int(self.width * current / self.total)
        bar = "#" * filled + "-" * (self.width - filled)
        line = (
            f"\r{self.label} [{bar}] {current:>6}/{self.total:<6} "
            f"{100.0 * current / self.total:6.2f}% "
            f"{rate:6.2f} step/s elapsed {self._duration(elapsed)} "
            f"ETA {self._duration(remaining)}"
        )
        print(line, end="", file=self.stream, flush=True)
        if current >= self.total:
            print(file=self.stream, flush=True)
            self.finished = True

    def close(self, current: int | None = None) -> None:
        value = self.total if current is None else current
        if not self.finished:
            self.update(value, force=True)
