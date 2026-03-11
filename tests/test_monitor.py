"""Tests for signal.monitor — live spectrum monitor."""

import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from dataclasses import dataclass

from starlink_pnt.signal.monitor import (
    MonitorSnapshot,
    MonitorConfig,
    LiveMonitor,
    run_monitor_cli,
)
from starlink_pnt.signal.sdr_capture import CaptureConfig, CaptureResult


def _make_config(**overrides) -> MonitorConfig:
    cap = CaptureConfig(
        center_freq_hz=1.55e9,
        sample_rate_hz=2.4e6,
        gain_db=40.0,
        duration_s=0.01,
    )
    defaults = dict(capture_config=cap, update_interval_s=0.05,
                    nfft=256, history_size=10)
    defaults.update(overrides)
    return MonitorConfig(**defaults)


def _fake_iq(n: int = 4096) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(n) / 2.4e6
    sig = np.exp(2j * np.pi * 200e3 * t)
    noise = np.sqrt(0.01) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return (sig + noise).astype(np.complex64)


def _fake_capture_result(n: int = 4096) -> CaptureResult:
    import time
    return CaptureResult(
        samples=_fake_iq(n),
        config=CaptureConfig(),
        backend_name="simulated",
        timestamp_unix=time.time(),
        duration_actual_s=0.01,
        n_samples=n,
    )


# ── MonitorConfig ──────────────────────────────────────────────────────

class TestMonitorConfig:
    def test_defaults(self):
        cap = CaptureConfig()
        cfg = MonitorConfig(capture_config=cap)
        assert cfg.update_interval_s == 1.0
        assert cfg.nfft == 4096
        assert cfg.history_size == 60
        assert cfg.enable_detection is True
        assert cfg.enable_waterfall is True
        assert cfg.min_snr_db == 6.0

    def test_custom_values(self):
        cfg = _make_config(nfft=512, history_size=5, min_snr_db=10.0)
        assert cfg.nfft == 512
        assert cfg.history_size == 5
        assert cfg.min_snr_db == 10.0


# ── MonitorSnapshot ────────────────────────────────────────────────────

class TestMonitorSnapshot:
    def test_fields(self):
        snap = MonitorSnapshot(
            timestamp=0.0,
            psd_freqs_hz=np.zeros(10),
            psd_power_dbfs=np.zeros(10),
            noise_floor_db=-50.0,
            peak_power_db=-10.0,
            snr_db=40.0,
            peaks=[],
            detection=None,
            waterfall_freqs_hz=None,
            waterfall_times_s=None,
            waterfall_power_dbfs=None,
            n_samples=1024,
            capture_duration_s=0.01,
        )
        assert snap.snr_db == 40.0
        assert snap.n_samples == 1024
        assert snap.detection is None


# ── LiveMonitor ────────────────────────────────────────────────────────

class TestLiveMonitor:
    def test_init(self):
        cfg = _make_config()
        mon = LiveMonitor(cfg)
        assert mon.latest() is None
        assert mon.history() == []

    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_start_stop(self, mock_cap):
        mock_cap.return_value = _fake_capture_result()
        cfg = _make_config(update_interval_s=0.02, enable_waterfall=False,
                           enable_detection=False)
        mon = LiveMonitor(cfg)
        mon.start()
        import time
        time.sleep(0.15)
        mon.stop()
        assert mon.latest() is not None
        assert len(mon.history()) >= 1

    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_history_size_limit(self, mock_cap):
        mock_cap.return_value = _fake_capture_result()
        cfg = _make_config(update_interval_s=0.01, history_size=3,
                           enable_waterfall=False, enable_detection=False)
        mon = LiveMonitor(cfg)
        mon.start()
        import time
        time.sleep(0.2)
        mon.stop()
        assert len(mon.history()) <= 3

    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_snapshot_fields(self, mock_cap):
        mock_cap.return_value = _fake_capture_result()
        cfg = _make_config(update_interval_s=0.02, enable_waterfall=False,
                           enable_detection=False)
        mon = LiveMonitor(cfg)
        mon.start()
        import time
        time.sleep(0.1)
        mon.stop()
        snap = mon.latest()
        assert snap is not None
        assert isinstance(snap.psd_freqs_hz, np.ndarray)
        assert isinstance(snap.psd_power_dbfs, np.ndarray)
        assert snap.noise_floor_db < 0
        assert snap.n_samples > 0

    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_stats(self, mock_cap):
        mock_cap.return_value = _fake_capture_result()
        cfg = _make_config(update_interval_s=0.02, enable_waterfall=False,
                           enable_detection=False)
        mon = LiveMonitor(cfg)
        mon.start()
        import time
        time.sleep(0.1)
        mon.stop()
        stats = mon.stats()
        assert "history_size" in stats
        assert "total_captures" in stats
        assert stats["history_size"] >= 1

    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_with_detection(self, mock_cap):
        mock_cap.return_value = _fake_capture_result()
        cfg = _make_config(update_interval_s=0.02, enable_detection=True,
                           enable_waterfall=False)
        mon = LiveMonitor(cfg)
        mon.start()
        import time
        time.sleep(0.1)
        mon.stop()
        snap = mon.latest()
        assert snap is not None
        # detection may or may not find anything

    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_with_waterfall(self, mock_cap):
        mock_cap.return_value = _fake_capture_result(16384)
        cfg = _make_config(update_interval_s=0.02, enable_waterfall=True,
                           enable_detection=False)
        mon = LiveMonitor(cfg)
        mon.start()
        import time
        time.sleep(0.1)
        mon.stop()
        snap = mon.latest()
        assert snap is not None
        assert snap.waterfall_power_dbfs is not None

    def test_double_start(self):
        cfg = _make_config()
        mon = LiveMonitor(cfg)
        # should not crash on double start
        with patch("starlink_pnt.signal.monitor.capture_iq", return_value=_fake_capture_result()):
            mon.start()
            mon.start()  # second start should be no-op or safe
            import time
            time.sleep(0.05)
            mon.stop()

    def test_stop_without_start(self):
        cfg = _make_config()
        mon = LiveMonitor(cfg)
        mon.stop()  # should not crash


# ── run_monitor_cli ────────────────────────────────────────────────────

class TestRunMonitorCli:
    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_finite_duration(self, mock_cap):
        mock_cap.return_value = _fake_capture_result()
        cfg = _make_config(update_interval_s=0.02, enable_waterfall=False,
                           enable_detection=False)
        snaps = run_monitor_cli(cfg, duration_s=0.1, quiet=True)
        assert isinstance(snaps, list)
        assert len(snaps) >= 1

    @patch("starlink_pnt.signal.monitor.capture_iq")
    def test_returns_snapshots(self, mock_cap):
        mock_cap.return_value = _fake_capture_result()
        cfg = _make_config(update_interval_s=0.02, enable_waterfall=False,
                           enable_detection=False)
        snaps = run_monitor_cli(cfg, duration_s=0.08, quiet=True)
        for s in snaps:
            assert isinstance(s, MonitorSnapshot)
