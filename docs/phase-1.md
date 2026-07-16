# Phase 1 - Foundation

This phase establishes a small block-based audio engine that can run offline in
tests and live through `sounddevice`.

## Current Deliverables

- Modular DSP pipeline
- Gain control
- Peak limiter for output safety
- Noise gate
- Stateful high-pass and low-pass filters
- Per-block processing latency meter
- FFT spectrum helper
- Live processor entry point
- FFT visualization demo
- Offline latency benchmark
- Unit tests for DSP behavior and validation

## Signal Chain

The default real-time chain is:

```text
input block -> high-pass -> low-pass -> noise gate -> gain -> peak limiter -> output
```

The modules process `float32` blocks and preserve the incoming shape. Mono blocks
use `(frames,)`; multi-channel blocks use `(frames, channels)`.

## Run

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run unit tests:

```powershell
python -m unittest discover
```

Run the live processor:

```powershell
python -m realtime.live_processor --gain-db 0
```

Useful live controls:

```powershell
python -m realtime.live_processor --gain-db 3 --high-pass-hz 100 --low-pass-hz 7500 --gate-threshold-db -52
```

Run the FFT demo:

```powershell
python -m realtime.fft_visualizer --frequency 1000 --noise 0.02
```

Run an offline latency benchmark:

```powershell
python -m benchmarks.offline_latency --seconds 5 --block-size 256
```

## Phase 1 Quality Bar

- DSP modules validate finite audio blocks.
- Stateful modules expose `reset()` so benchmark and live sessions can restart cleanly.
- The pipeline rejects modules that change block shape unexpectedly.
- The live path prints average, p95, and max processing latency.
