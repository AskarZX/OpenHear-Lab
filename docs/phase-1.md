# Phase 1 - Foundation

This phase establishes a small block-based audio engine that can run offline in
tests and live through `sounddevice`.

## Current Deliverables

- Modular DSP pipeline
- Gain control
- Noise gate
- Stateful high-pass and low-pass filters
- Per-block processing latency meter
- FFT spectrum helper
- Live processor entry point
- FFT visualization demo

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

Run the FFT demo:

```powershell
python -m realtime.fft_visualizer
```
