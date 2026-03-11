"""Tests for signal.detector — Starlink signal identification."""

import numpy as np
import pytest

from starlink_pnt.signal.detector import (
    DetectedSignal,
    DetectionResult,
    detect_signals,
    track_signals_over_time,
    classify_starlink,
    scan_for_starlink,
)


def _make_tone(freq_offset_hz: float, sample_rate: float = 2.4e6,
               n_samples: int = 131072, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(n_samples) / sample_rate
    return amplitude * np.exp(2j * np.pi * freq_offset_hz * t).astype(np.complex64)


def _make_noise(n_samples: int = 131072, power: float = 0.01) -> np.ndarray:
    sigma = np.sqrt(power / 2)
    return (sigma * np.random.randn(n_samples) + 1j * sigma * np.random.randn(n_samples)).astype(np.complex64)


def _make_drifting_tone(start_freq: float, drift_rate: float,
                        sample_rate: float = 2.4e6,
                        n_samples: int = 262144) -> np.ndarray:
    """Generate a tone with linear frequency drift (like a satellite Doppler)."""
    t = np.arange(n_samples) / sample_rate
    phase = 2 * np.pi * (start_freq * t + 0.5 * drift_rate * t**2)
    return np.exp(1j * phase).astype(np.complex64)


# ── detect_signals ─────────────────────────────────────────────────────

class TestDetectSignals:
    def test_finds_signal(self):
        s = _make_tone(300e3) + _make_noise()
        result = detect_signals(s, sample_rate=2.4e6, min_snr_db=10)
        assert len(result.signals) >= 1
        freqs = [sig.center_freq_hz for sig in result.signals]
        assert any(abs(f - 300e3) < 20e3 for f in freqs)

    def test_multiple_signals(self):
        s = _make_tone(200e3) + _make_tone(-400e3) + _make_noise()
        result = detect_signals(s, sample_rate=2.4e6, min_snr_db=10)
        assert len(result.signals) >= 2

    def test_no_false_detections_noise(self):
        noise = _make_noise(131072, 0.01)
        result = detect_signals(noise, sample_rate=2.4e6, min_snr_db=20)
        assert len(result.signals) == 0

    def test_detected_signal_fields(self):
        s = _make_tone(100e3) + _make_noise()
        result = detect_signals(s, sample_rate=2.4e6, min_snr_db=10)
        sig = result.signals[0]
        assert isinstance(sig, DetectedSignal)
        assert sig.center_freq_hz != 0
        assert sig.snr_db > 0
        assert sig.power_db is not None

    def test_noise_floor_reported(self):
        s = _make_tone(100e3) + _make_noise()
        result = detect_signals(s, sample_rate=2.4e6)
        assert result.noise_floor_db < 0
        assert result.scan_bandwidth_hz == 2.4e6


# ── track_signals_over_time ───────────────────────────────────────────

class TestTrackSignals:
    def test_stationary_tone_tracking(self):
        s = _make_tone(200e3, n_samples=262144) + _make_noise(262144)
        tracks = track_signals_over_time(s, sample_rate=2.4e6, min_snr_db=10)
        assert len(tracks) >= 1
        # Stationary tone → drift rate ≈ 0
        best = max(tracks, key=lambda t: np.mean(t["power_trace"]))
        assert abs(best["drift_hz_s"]) < 5e3

    def test_track_has_required_keys(self):
        s = _make_tone(200e3, n_samples=262144) + _make_noise(262144, 0.001)
        tracks = track_signals_over_time(s, sample_rate=2.4e6, min_snr_db=6)
        if len(tracks) > 0:
            track = tracks[0]
            assert "freq_trace" in track
            assert "time_trace" in track
            assert "power_trace" in track
            assert "drift_hz_s" in track


# ── classify_starlink ─────────────────────────────────────────────────

class TestClassifyStarlink:
    def test_high_drift_classified(self):
        """Track with Starlink-like drift rate should get positive classification."""
        track = {
            "freq_trace": [200e3, 210e3, 220e3, 230e3, 240e3],
            "time_trace": [0.0, 0.1, 0.2, 0.3, 0.4],
            "power_trace": [-20, -19, -18, -19, -20],
            "drift_hz_s": 100e3,  # 100 kHz/s — within Starlink range
        }
        result = classify_starlink([track])
        assert len(result.signals) == 1
        assert result.signals[0].confidence > 0

    def test_no_drift_low_confidence(self):
        """Stationary track with weak power should have low confidence."""
        track = {
            "freq_trace": [200e3, 200e3, 200e3],
            "time_trace": [0.0, 0.1, 0.2],
            "power_trace": [-80, -80, -80],
            "drift_hz_s": 0.1,
        }
        result = classify_starlink([track])
        # Stationary + weak + short → low confidence
        assert result.signals[0].confidence < 0.5

    def test_multiple_tracks(self):
        tracks = [
            {
                "freq_trace": [100e3, 120e3, 140e3, 160e3, 180e3],
                "time_trace": [0.0, 0.1, 0.2, 0.3, 0.4],
                "power_trace": [-20, -19, -18, -19, -20],
                "drift_hz_s": 200e3,  # Very high drift
            },
            {
                "freq_trace": [-300e3, -300e3, -300e3],
                "time_trace": [0.0, 0.1, 0.2],
                "power_trace": [-40, -40, -40],
                "drift_hz_s": 0.5,
            },
        ]
        result = classify_starlink(tracks)
        assert len(result.signals) == 2


# ── DetectionResult ───────────────────────────────────────────────────

class TestDetectionResult:
    def test_starlink_candidates_filter(self):
        sigs = [
            DetectedSignal(center_freq_hz=100e3, bandwidth_hz=10e3,
                           power_db=-20, snr_db=20, doppler_rate_hz_s=50e3,
                           is_starlink_candidate=True, confidence=0.8),
            DetectedSignal(center_freq_hz=-100e3, bandwidth_hz=10e3,
                           power_db=-30, snr_db=10, doppler_rate_hz_s=0,
                           is_starlink_candidate=False, confidence=0.1),
        ]
        dr = DetectionResult(signals=sigs)
        candidates = dr.starlink_candidates
        assert len(candidates) == 1
        assert candidates[0].confidence == 0.8

    def test_empty_result(self):
        dr = DetectionResult(signals=[])
        assert dr.starlink_candidates == []


# ── scan_for_starlink (integration) ──────────────────────────────────

class TestScanForStarlink:
    def test_pipeline_runs(self):
        """End-to-end: scan noisy data with a tone."""
        s = _make_tone(200e3, n_samples=131072) + _make_noise(131072, 0.001)
        result = scan_for_starlink(s, sample_rate=2.4e6)
        assert isinstance(result, DetectionResult)

    def test_pure_noise(self):
        """Pure noise should yield 0 or very few candidates."""
        noise = _make_noise(131072, 0.01)
        result = scan_for_starlink(noise, sample_rate=2.4e6, min_snr_db=20)
        for sig in result.signals:
            if sig.is_starlink_candidate:
                assert sig.confidence < 0.9

    def test_drifting_signal_pipeline(self):
        """Drifting tone should be processed without error."""
        drift = _make_drifting_tone(150e3, 40e3, n_samples=262144)
        s = drift + _make_noise(262144, 0.001)
        result = scan_for_starlink(s, sample_rate=2.4e6, min_snr_db=5)
        assert isinstance(result, DetectionResult)
