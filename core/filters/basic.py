"""Simple stateful filters for streaming audio blocks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.audio.validation import ensure_audio_block


@dataclass(slots=True)
class LowPassFilter:
    """One-pole low-pass filter."""

    cutoff_hz: float = 8_000.0
    _previous: np.ndarray | None = field(default=None, init=False, repr=False)

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = ensure_audio_block(block)
        alpha = self._alpha(sample_rate)
        output = np.empty_like(audio, dtype=np.float32)
        previous = self._initial_state(audio)

        for index in range(audio.shape[0]):
            previous = previous + alpha * (audio[index] - previous)
            output[index] = previous

        self._previous = np.array(previous, dtype=np.float32, copy=True)
        return output

    def reset(self) -> None:
        self._previous = None

    def _initial_state(self, audio: np.ndarray) -> np.ndarray:
        if self._previous is not None:
            return self._previous
        shape = audio.shape[1:] if audio.ndim > 1 else ()
        return np.zeros(shape, dtype=np.float32)

    def _alpha(self, sample_rate: int) -> float:
        if sample_rate <= 1:
            raise ValueError("sample_rate must be greater than 1.")
        cutoff = min(max(self.cutoff_hz, 1.0), sample_rate / 2 - 1.0)
        rc = 1.0 / (2.0 * np.pi * cutoff)
        dt = 1.0 / sample_rate
        return float(dt / (rc + dt))


@dataclass(slots=True)
class HighPassFilter:
    """One-pole high-pass filter."""

    cutoff_hz: float = 80.0
    _previous_input: np.ndarray | None = field(default=None, init=False, repr=False)
    _previous_output: np.ndarray | None = field(default=None, init=False, repr=False)

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = ensure_audio_block(block)
        alpha = self._alpha(sample_rate)
        output = np.empty_like(audio, dtype=np.float32)
        previous_input, previous_output = self._initial_state(audio)

        for index in range(audio.shape[0]):
            current = audio[index]
            previous_output = alpha * (previous_output + current - previous_input)
            output[index] = previous_output
            previous_input = current

        self._previous_input = np.array(previous_input, dtype=np.float32, copy=True)
        self._previous_output = np.array(previous_output, dtype=np.float32, copy=True)
        return output

    def reset(self) -> None:
        self._previous_input = None
        self._previous_output = None

    def _initial_state(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shape = audio.shape[1:] if audio.ndim > 1 else ()
        if self._previous_input is None:
            self._previous_input = np.zeros(shape, dtype=np.float32)
        if self._previous_output is None:
            self._previous_output = np.zeros(shape, dtype=np.float32)
        return self._previous_input, self._previous_output

    def _alpha(self, sample_rate: int) -> float:
        if sample_rate <= 1:
            raise ValueError("sample_rate must be greater than 1.")
        cutoff = min(max(self.cutoff_hz, 1.0), sample_rate / 2 - 1.0)
        rc = 1.0 / (2.0 * np.pi * cutoff)
        dt = 1.0 / sample_rate
        return float(rc / (rc + dt))
