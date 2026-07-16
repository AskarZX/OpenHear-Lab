import unittest

import numpy as np

from core.audio import StreamConfig, ensure_audio_block, rms_dbfs
from core.dsp import DSPPipeline, GainControl, NoiseGate, PeakLimiter
from core.filters import HighPassFilter, LowPassFilter
from core.utils import LatencyMeter, fft_spectrum


class Phase1DSPTests(unittest.TestCase):
    def test_gain_control_applies_db_gain(self):
        block = np.array([0.25, -0.25], dtype=np.float32)
        output = GainControl(gain_db=6.0, clip=False).process(block, 48_000)
        self.assertTrue(np.allclose(output, block * (10 ** (6.0 / 20)), atol=1e-6))

    def test_pipeline_preserves_shape_and_dtype(self):
        block = np.ones((128, 1), dtype=np.float32) * 0.1
        pipeline = DSPPipeline(sample_rate=48_000).add(GainControl(gain_db=0.0))
        output = pipeline.process(block)
        self.assertEqual(output.shape, block.shape)
        self.assertEqual(output.dtype, np.float32)

    def test_noise_gate_reduces_quiet_signal(self):
        block = np.ones(256, dtype=np.float32) * 0.0001
        output = NoiseGate(threshold_db=-40.0, floor_db=-80.0).process(block, 48_000)
        self.assertLess(float(np.max(np.abs(output))), float(np.max(np.abs(block))))

    def test_peak_limiter_reduces_peak_without_changing_shape(self):
        block = np.array([-2.0, 0.0, 2.0], dtype=np.float32)
        output = PeakLimiter(ceiling_db=-6.0).process(block, 48_000)
        self.assertEqual(output.shape, block.shape)
        self.assertLessEqual(float(np.max(np.abs(output))), 10 ** (-6.0 / 20) + 1e-6)

    def test_low_pass_smooths_step(self):
        block = np.concatenate(
            [np.zeros(16, dtype=np.float32), np.ones(16, dtype=np.float32)]
        )
        output = LowPassFilter(cutoff_hz=200.0).process(block, 48_000)
        self.assertGreater(output[-1], output[16])
        self.assertLess(output[16], 1.0)

    def test_high_pass_removes_dc_over_time(self):
        block = np.ones(4096, dtype=np.float32)
        output = HighPassFilter(cutoff_hz=200.0).process(block, 48_000)
        self.assertLess(abs(float(output[-1])), 0.01)

    def test_fft_spectrum_detects_test_tone(self):
        sample_rate = 48_000
        frequency = 1_000
        t = np.arange(4096) / sample_rate
        tone = np.sin(2 * np.pi * frequency * t).astype(np.float32)
        frequencies, magnitude = fft_spectrum(tone, sample_rate)
        peak_frequency = frequencies[int(np.argmax(magnitude))]
        self.assertAlmostEqual(float(peak_frequency), frequency, delta=20.0)

    def test_pipeline_rejects_shape_changes(self):
        class BadModule:
            def process(self, block, sample_rate):
                return block[:-1]

        pipeline = DSPPipeline(sample_rate=48_000).add(BadModule())
        with self.assertRaises(ValueError):
            pipeline.process(np.ones(16, dtype=np.float32))

    def test_pipeline_reset_resets_stateful_modules(self):
        filt = LowPassFilter(cutoff_hz=200.0)
        pipeline = DSPPipeline(sample_rate=48_000).add(filt)
        pipeline.process(np.ones(16, dtype=np.float32))
        self.assertIsNotNone(filt._previous)
        pipeline.reset()
        self.assertIsNone(filt._previous)

    def test_audio_validation_rejects_nonfinite_samples(self):
        with self.assertRaises(ValueError):
            ensure_audio_block(np.array([0.0, np.nan], dtype=np.float32))

    def test_rms_dbfs_returns_expected_level(self):
        block = np.ones(128, dtype=np.float32) * 0.5
        self.assertAlmostEqual(rms_dbfs(block), -6.0206, places=3)

    def test_latency_meter_summary(self):
        meter = LatencyMeter()
        meter.start()
        elapsed = meter.stop()
        stats = meter.summary()
        self.assertEqual(stats.count, 1)
        self.assertGreaterEqual(stats.latest_ms, 0.0)
        self.assertAlmostEqual(stats.latest_ms, elapsed, places=6)

    def test_stream_config_validation(self):
        with self.assertRaises(ValueError):
            StreamConfig(sample_rate=0)


if __name__ == "__main__":
    unittest.main()
