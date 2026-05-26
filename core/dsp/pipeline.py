"""Composable block-based DSP pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class DSPModule(Protocol):
    """Protocol implemented by processing modules."""

    def process(self, block: np.ndarray, sample_rate: int) -> np.ndarray:
        """Process an audio block and return a block with the same shape."""


@dataclass(slots=True)
class DSPPipeline:
    """Run audio blocks through a list of DSP modules."""

    sample_rate: int
    modules: list[DSPModule] = field(default_factory=list)

    def add(self, module: DSPModule) -> "DSPPipeline":
        self.modules.append(module)
        return self

    def process(self, block: np.ndarray) -> np.ndarray:
        output = np.asarray(block, dtype=np.float32)
        for module in self.modules:
            output = module.process(output, self.sample_rate)
        return output.astype(np.float32, copy=False)

