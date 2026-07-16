"""DSP pipeline primitives."""

from core.dsp.modules import GainControl, NoiseGate, PeakLimiter
from core.dsp.pipeline import DSPPipeline

__all__ = ["DSPPipeline", "GainControl", "NoiseGate", "PeakLimiter"]
