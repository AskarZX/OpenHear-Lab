"""DSP pipeline primitives."""

from core.dsp.modules import GainControl, NoiseGate
from core.dsp.pipeline import DSPPipeline

__all__ = ["DSPPipeline", "GainControl", "NoiseGate"]

