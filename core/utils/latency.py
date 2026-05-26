"""Latency measurement helpers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from time import perf_counter


@dataclass(slots=True)
class LatencyMeter:
    """Track per-block processing latency in milliseconds."""

    window_size: int = 128
    _start_time: float | None = None
    _measurements_ms: deque[float] = field(default_factory=deque)

    def start(self) -> None:
        self._start_time = perf_counter()

    def stop(self) -> float:
        if self._start_time is None:
            raise RuntimeError("LatencyMeter.stop() called before start().")
        elapsed_ms = (perf_counter() - self._start_time) * 1000.0
        self._start_time = None
        self._measurements_ms.append(elapsed_ms)
        while len(self._measurements_ms) > self.window_size:
            self._measurements_ms.popleft()
        return elapsed_ms

    @property
    def average_ms(self) -> float:
        if not self._measurements_ms:
            return 0.0
        return sum(self._measurements_ms) / len(self._measurements_ms)

    @property
    def latest_ms(self) -> float:
        if not self._measurements_ms:
            return 0.0
        return self._measurements_ms[-1]

