"""Audio block validation and level helpers."""

from __future__ import annotations

import numpy as np


def ensure_audio_block(block: np.ndarray, *, name: str = "block") -> np.ndarray:
    """Return a finite float32 mono/stereo block with shape ``(frames[, channels])``."""

    audio = np.asarray(block, dtype=np.float32)
    if audio.ndim not in (1, 2):
        raise ValueError(f"{name} must be a 1D mono or 2D multi-channel audio block.")
    if audio.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one frame.")
    if audio.ndim == 2 and audio.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one channel.")
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"{name} contains NaN or infinite samples.")
    return audio


def rms_dbfs(block: np.ndarray, floor_db: float = -120.0) -> float:
    """Return RMS level in dBFS for a float audio block."""

    audio = ensure_audio_block(block)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float32))))
    if rms <= 0.0:
        return floor_db
    return max(floor_db, float(20.0 * np.log10(rms)))
