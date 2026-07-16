"""Offline latency benchmark for the phase 1 processing chain."""

from __future__ import annotations

import argparse

import numpy as np

from core.utils import LatencyMeter
from realtime.live_processor import build_pipeline


def synthetic_speech_like_signal(sample_rate: int, seconds: float) -> np.ndarray:
    """Generate a deterministic speech-band signal for repeatable benchmarks."""

    frames = int(sample_rate * seconds)
    t = np.arange(frames, dtype=np.float32) / sample_rate
    carrier = (
        0.35 * np.sin(2 * np.pi * 180 * t)
        + 0.18 * np.sin(2 * np.pi * 720 * t)
        + 0.08 * np.sin(2 * np.pi * 2_200 * t)
    )
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 3.5 * t)
    rng = np.random.default_rng(seed=13)
    noise = rng.normal(0.0, 0.015, size=frames)
    return ((carrier * envelope) + noise).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenHear phase 1 offline benchmark")
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--gain-db", type=float, default=0.0)
    args = parser.parse_args()

    pipeline = build_pipeline(
        sample_rate=args.sample_rate,
        gain_db=args.gain_db,
        high_pass_hz=80.0,
        low_pass_hz=8_000.0,
        gate_threshold_db=-50.0,
    )
    signal = synthetic_speech_like_signal(args.sample_rate, args.seconds)
    latency = LatencyMeter(window_size=max(1, len(signal) // args.block_size))

    for start in range(0, len(signal), args.block_size):
        block = signal[start : start + args.block_size]
        if block.size < args.block_size:
            block = np.pad(block, (0, args.block_size - block.size))
        latency.start()
        pipeline.process(block)
        latency.stop()

    stats = latency.summary()
    block_budget_ms = (args.block_size / args.sample_rate) * 1000.0
    realtime_ratio = stats.average_ms / block_budget_ms if block_budget_ms else 0.0
    print(f"blocks: {stats.count}")
    print(f"block budget: {block_budget_ms:.3f} ms")
    print(f"latency avg: {stats.average_ms:.3f} ms")
    print(f"latency p95: {stats.p95_ms:.3f} ms")
    print(f"latency max: {stats.max_ms:.3f} ms")
    print(f"average realtime budget used: {realtime_ratio:.2%}")


if __name__ == "__main__":
    main()
