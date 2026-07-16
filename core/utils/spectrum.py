"""Frequency-domain utilities."""

from __future__ import annotations

import numpy as np

from core.audio.validation import ensure_audio_block


def fft_spectrum(
    block: np.ndarray,
    sample_rate: int,
    *,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frequency bins and normalized magnitude for a mono or stereo block."""

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    audio = ensure_audio_block(block)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    window = np.hanning(audio.size)
    spectrum = np.fft.rfft(audio * window)
    magnitude = np.abs(spectrum)
    peak = np.max(magnitude)
    if normalize and peak > 0:
        magnitude = magnitude / peak
    frequencies = np.fft.rfftfreq(audio.size, d=1.0 / sample_rate)
    return frequencies.astype(np.float32), magnitude.astype(np.float32)
