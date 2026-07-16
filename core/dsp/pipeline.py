"""Composable block-based DSP pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from core.audio.validation import ensure_audio_block


class DSPModule(Protocol):
    """Protocol implemented by processing modules."""

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        """Process an audio block and return a block with the same shape."""


class ResettableDSPModule(DSPModule, Protocol):
    """Optional protocol for modules with state."""

    def reset(self) -> None:
        """Reset state accumulated across audio blocks."""


@dataclass(slots=True)
class DSPPipeline:
    """Run audio blocks through a list of DSP modules."""

    sample_rate: int
    modules: list[DSPModule] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")

    def add(self, module: DSPModule) -> "DSPPipeline":
        self.modules.append(module)
        return self

    def process(self, block: np.ndarray) -> np.ndarray:
        output = ensure_audio_block(block)
        original_shape = output.shape
        for module in self.modules:
            output = module.process(output, self.sample_rate)
            output = ensure_audio_block(output, name=module.__class__.__name__)
            if output.shape != original_shape:
                raise ValueError(
                    f"{module.__class__.__name__} changed block shape "
                    f"from {original_shape} to {output.shape}."
                )
        return output.astype(np.float32, copy=False)

    def reset(self) -> None:
        for module in self.modules:
            reset = getattr(module, "reset", None)
            if callable(reset):
                reset()
