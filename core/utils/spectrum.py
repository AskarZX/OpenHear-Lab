"""Frequency-domain utilities."""

from __future__ import annotations

import numpy as np


def fft_spectrum(block: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return frequency bins and normalized magnitude for a mono or stereo block."""

    audio = np.asarray(block, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    window = np.hanning(audio.size)
    spectrum = np.fft.rfft(audio * window)
    magnitude = np.abs(spectrum)
    peak = np.max(magnitude)
    if peak > 0:
        magnitude = magnitude / peak
    frequencies = np.fft.rfftfreq(audio.size, d=1.0 / sample_rate)
    return frequencies.astype(np.float32), magnitude.astype(np.float32)

