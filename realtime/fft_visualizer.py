"""Visualize FFT magnitude from a generated test tone."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from core.utils import fft_spectrum


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenHear FFT visualization demo")
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--frequency", type=float, default=1_000.0)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=0.05)
    args = parser.parse_args()

    t = np.arange(int(args.sample_rate * args.duration)) / args.sample_rate
    tone = np.sin(2 * np.pi * args.frequency * t).astype(np.float32)
    if args.noise > 0.0:
        rng = np.random.default_rng(seed=7)
        tone = tone + rng.normal(0.0, args.noise, size=tone.shape).astype(np.float32)
    frequencies, magnitude = fft_spectrum(tone, args.sample_rate)

    plt.plot(frequencies, magnitude)
    plt.title("OpenHear FFT magnitude")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized magnitude")
    plt.xlim(0, min(args.sample_rate / 2, args.frequency * 4))
    plt.grid(True)
    plt.show()
