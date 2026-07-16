"""Foundational DSP modules for phase 1."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.audio.validation import ensure_audio_block


def db_to_amplitude(db_value: float) -> float:
    """Convert dBFS-like values to linear amplitude."""

    if not np.isfinite(db_value):
        raise ValueError("db_value must be finite.")
    return float(10 ** (db_value / 20))


def amplitude_to_db(amplitude: float, floor_db: float = -120.0) -> float:
    """Convert linear amplitude to dB with a practical floor."""

    if amplitude <= 0.0:
        return floor_db
    return max(floor_db, float(20.0 * np.log10(amplitude)))


@dataclass(slots=True)
class GainControl:
    """Apply linear gain with optional clipping protection."""

    gain_db: float = 0.0
    clip: bool = True

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = ensure_audio_block(block)
        gain = db_to_amplitude(self.gain_db)
        output = audio * gain
        if self.clip:
            output = np.clip(output, -1.0, 1.0)
        return output.astype(np.float32, copy=False)


@dataclass(slots=True)
class PeakLimiter:
    """Transparent safety limiter for float audio blocks."""

    ceiling_db: float = -1.0

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = ensure_audio_block(block)
        ceiling = db_to_amplitude(self.ceiling_db)
        if ceiling <= 0.0:
            raise ValueError("ceiling_db must produce a positive amplitude.")

        peak = float(np.max(np.abs(audio)))
        if peak <= ceiling:
            return audio.astype(np.float32, copy=False)
        return (audio * (ceiling / peak)).astype(np.float32, copy=False)


@dataclass(slots=True)
class NoiseGate:
    """Attenuate signal below a threshold with hysteresis and smoothing."""

    threshold_db: float = -45.0
    hysteresis_db: float = 6.0
    floor_db: float = -80.0
    attack_ms: float = 5.0
    release_ms: float = 50.0
    _gain: float = field(default=1.0, init=False)
    _open: bool = field(default=True, init=False)

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = ensure_audio_block(block)
        mono_level = np.max(np.abs(audio), axis=1) if audio.ndim > 1 else np.abs(audio)
        open_threshold = db_to_amplitude(self.threshold_db)
        close_threshold = db_to_amplitude(self.threshold_db - abs(self.hysteresis_db))
        floor = db_to_amplitude(self.floor_db)
        attack = self._coefficient(self.attack_ms, sample_rate)
        release = self._coefficient(self.release_ms, sample_rate)

        gains = np.empty_like(mono_level, dtype=np.float32)
        for index, level in enumerate(mono_level):
            if self._open:
                self._open = level >= close_threshold
            else:
                self._open = level >= open_threshold
            target = 1.0 if self._open else floor
            coefficient = attack if target > self._gain else release
            self._gain += coefficient * (target - self._gain)
            gains[index] = self._gain

        if audio.ndim > 1:
            gains = gains[:, np.newaxis]
        return (audio * gains).astype(np.float32, copy=False)

    @staticmethod
    def _coefficient(time_ms: float, sample_rate: int) -> float:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        samples = max(1.0, sample_rate * (time_ms / 1000.0))
        return float(1.0 - np.exp(-1.0 / samples))

    def reset(self) -> None:
        self._gain = 1.0
        self._open = True
