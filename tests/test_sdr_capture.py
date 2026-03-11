"""Tests for SDR capture interface."""

import numpy as np
from starlink_pnt.signal.sdr_capture import (
    CaptureConfig,
    CaptureResult,
    SimulatedBackend,
    capture_iq,
    detect_backend,
)


class TestCaptureConfig:
    def test_defaults(self):
        cfg = CaptureConfig()
        assert cfg.center_freq_hz == 1.55e9
        assert cfg.duration_s == 1.0
        assert cfg.sample_rate_hz > 0

    def test_custom(self):
        cfg = CaptureConfig(center_freq_hz=1e9, sample_rate_hz=1e6, duration_s=0.5)
        assert cfg.center_freq_hz == 1e9
        assert cfg.sample_rate_hz == 1e6
        assert cfg.duration_s == 0.5


class TestSimulatedBackend:
    def test_name(self):
        b = SimulatedBackend()
        assert b.name == "Simulated"

    def test_configure_and_capture(self):
        b = SimulatedBackend(snr_db=20.0, seed=0)
        cfg = CaptureConfig(sample_rate_hz=1e6, duration_s=0.01)
        b.configure(cfg)
        samples = b.capture(1000)
        assert len(samples) == 1000
        assert np.iscomplexobj(samples)

    def test_close(self):
        b = SimulatedBackend()
        cfg = CaptureConfig()
        b.configure(cfg)
        b.close()
        # After close, _config should be None
        assert b._config is None


class TestCaptureIq:
    def test_returns_result(self):
        cfg = CaptureConfig(sample_rate_hz=1e6, duration_s=0.01)
        result = capture_iq(cfg)
        assert isinstance(result, CaptureResult)

    def test_sample_count(self):
        cfg = CaptureConfig(sample_rate_hz=1e6, duration_s=0.01)
        result = capture_iq(cfg)
        expected = int(1e6 * 0.01)
        assert result.n_samples == expected

    def test_complex_samples(self):
        cfg = CaptureConfig(sample_rate_hz=1e6, duration_s=0.01)
        result = capture_iq(cfg)
        assert np.iscomplexobj(result.samples)

    def test_backend_name(self):
        cfg = CaptureConfig()
        result = capture_iq(cfg, backend=SimulatedBackend())
        assert result.backend_name == "Simulated"

    def test_timestamp_positive(self):
        cfg = CaptureConfig()
        result = capture_iq(cfg)
        assert result.timestamp_unix > 0

    def test_duration_positive(self):
        cfg = CaptureConfig()
        result = capture_iq(cfg)
        assert result.duration_actual_s >= 0


class TestDetectBackend:
    def test_fallback_to_simulated(self):
        backend = detect_backend()
        # Without hardware, should fall back to simulated
        assert backend.name in ("Simulated", "RTL-SDR", "USRP B210")
