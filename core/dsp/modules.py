"""Foundational DSP modules for phase 1."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def db_to_amplitude(db_value: float) -> float:
    """Convert dBFS-like values to linear amplitude."""

    return float(10 ** (db_value / 20))


@dataclass(slots=True)
class GainControl:
    """Apply linear gain with optional clipping protection."""

    gain_db: float = 0.0
    clip: bool = True

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        gain = db_to_amplitude(self.gain_db)
        output = np.asarray(block, dtype=np.float32) * gain
        if self.clip:
            output = np.clip(output, -1.0, 1.0)
        return output.astype(np.float32, copy=False)


@dataclass(slots=True)
class NoiseGate:
    """Attenuate signal below a threshold."""

    threshold_db: float = -45.0
    floor_db: float = -80.0
    attack_ms: float = 5.0
    release_ms: float = 50.0
    _gain: float = field(default=0.0, init=False)

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = np.asarray(block, dtype=np.float32)
        mono_level = np.max(np.abs(audio), axis=1) if audio.ndim > 1 else np.abs(audio)
        threshold = db_to_amplitude(self.threshold_db)
        floor = db_to_amplitude(self.floor_db)
        attack = self._coefficient(self.attack_ms, sample_rate)
        release = self._coefficient(self.release_ms, sample_rate)

        gains = np.empty_like(mono_level, dtype=np.float32)
        for index, level in enumerate(mono_level):
            target = 1.0 if level >= threshold else floor
            coefficient = attack if target > self._gain else release
            self._gain += coefficient * (target - self._gain)
            gains[index] = self._gain

        if audio.ndim > 1:
            gains = gains[:, np.newaxis]
        return (audio * gains).astype(np.float32, copy=False)

    @staticmethod
    def _coefficient(time_ms: float, sample_rate: int) -> float:
        samples = max(1.0, sample_rate * (time_ms / 1000.0))
        return float(1.0 - np.exp(-1.0 / samples))
