"""Run the phase 1 live audio pipeline."""

from __future__ import annotations

import argparse
import time

from core.audio.stream import RealTimeAudioEngine, StreamConfig
from core.dsp import DSPPipeline, GainControl, NoiseGate
from core.filters import HighPassFilter, LowPassFilter
from core.utils import LatencyMeter


def build_pipeline(sample_rate: int, gain_db: float) -> DSPPipeline:
    return DSPPipeline(sample_rate=sample_rate).add(HighPassFilter(80.0)).add(
        LowPassFilter(8_000.0)
    ).add(NoiseGate(threshold_db=-50.0)).add(GainControl(gain_db=gain_db))


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenHear phase 1 live processor")
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--gain-db", type=float, default=0.0)
    args = parser.parse_args()

    pipeline = build_pipeline(args.sample_rate, args.gain_db)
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
                print(f"processing latency avg: {latency.average_ms:.3f} ms")
        except KeyboardInterrupt:
            print("Stopping OpenHear live processor.")


if __name__ == "__main__":
    main()

