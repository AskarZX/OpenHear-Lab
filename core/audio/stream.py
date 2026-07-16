"""Real-time audio streaming utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.audio.validation import ensure_audio_block

AudioCallback = Callable[[np.ndarray], np.ndarray]


@dataclass(slots=True)
class StreamConfig:
    """Configuration for a full-duplex audio stream."""

    sample_rate: int = 48_000
    block_size: int = 256
    channels: int = 1
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive.")
        if self.channels <= 0:
            raise ValueError("channels must be positive.")


class RealTimeAudioEngine:
    """Small wrapper around sounddevice for live block processing."""

    def __init__(
        self,
        processor: AudioCallback,
        config: StreamConfig | None = None,
    ) -> None:
        self.processor = processor
        self.config = config or StreamConfig()
        self._stream = None

    def start(self) -> None:
        """Start the input/output stream."""

        if self._stream is not None:
            return

        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is required for real-time audio. Install requirements.txt."
            ) from exc

        def callback(indata, outdata, frames, time, status) -> None:  # noqa: ANN001
            if status:
                print(status)

            processed = self.processor(ensure_audio_block(indata, name="indata"))
            outdata[:] = self._fit_block(processed, frames)

        self._stream = sd.Stream(
            samplerate=self.config.sample_rate,
            blocksize=self.config.block_size,
            channels=self.config.channels,
            dtype=self.config.dtype,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop and close the stream."""

        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None

    def __enter__(self) -> "RealTimeAudioEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:  # noqa: ANN001
        self.stop()

    def _fit_block(self, block: np.ndarray, frames: int) -> np.ndarray:
        output = ensure_audio_block(block)
        if output.ndim == 1:
            output = output[:, np.newaxis]
        expected_shape = (frames, self.config.channels)
        if output.shape == expected_shape:
            return output

        fitted = np.zeros(expected_shape, dtype=np.float32)
        frame_count = min(frames, output.shape[0])
        channel_count = min(self.config.channels, output.shape[1])
        fitted[:frame_count, :channel_count] = output[:frame_count, :channel_count]
        return fitted
