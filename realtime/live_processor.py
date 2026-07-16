"""Run the phase 1 live audio pipeline."""

from __future__ import annotations

import argparse
import time

from core.audio.stream import RealTimeAudioEngine, StreamConfig
from core.dsp import DSPPipeline, GainControl, NoiseGate, PeakLimiter
from core.filters import HighPassFilter, LowPassFilter
from core.utils import LatencyMeter


def build_pipeline(
    sample_rate: int,
    gain_db: float,
    high_pass_hz: float,
    low_pass_hz: float,
    gate_threshold_db: float,
) -> DSPPipeline:
    return (
        DSPPipeline(sample_rate=sample_rate)
        .add(HighPassFilter(high_pass_hz))
        .add(LowPassFilter(low_pass_hz))
        .add(NoiseGate(threshold_db=gate_threshold_db))
        .add(GainControl(gain_db=gain_db, clip=False))
        .add(PeakLimiter(ceiling_db=-1.0))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenHear phase 1 live processor")
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--high-pass-hz", type=float, default=80.0)
    parser.add_argument("--low-pass-hz", type=float, default=8_000.0)
    parser.add_argument("--gate-threshold-db", type=float, default=-50.0)
    args = parser.parse_args()

    pipeline = build_pipeline(
        args.sample_rate,
        args.gain_db,
        args.high_pass_hz,
        args.low_pass_hz,
        args.gate_threshold_db,
    )
    latency = LatencyMeter()

    def process(block):
        latency.start()
        output = pipeline.process(block)
        latency.stop()
        return output

    config = StreamConfig(
        sample_rate=args.sample_rate,
        block_size=args.block_size,
        channels=args.channels,
    )
    print("OpenHear live processor running. Press Ctrl+C to stop.")
    with RealTimeAudioEngine(processor=process, config=config):
        try:
            while True:
                time.sleep(1.0)
                stats = latency.summary()
                print(
                    "processing latency "
                    f"avg={stats.average_ms:.3f}ms "
                    f"p95={stats.p95_ms:.3f}ms "
                    f"max={stats.max_ms:.3f}ms"
                )
        except KeyboardInterrupt:
            print("Stopping OpenHear live processor.")


if __name__ == "__main__":
    main()
