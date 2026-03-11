"""Tests for signal.spectrum — spectrum analysis engine."""

import numpy as np
import pytest

from starlink_pnt.signal.spectrum import (
    SpectrumResult,
    WaterfallResult,
    PeakInfo,
    compute_psd,
    compute_waterfall,
    find_peaks,
    measure_channel_power,
    estimate_occupied_bandwidth,
)


def _make_tone(freq_offset_hz: float, sample_rate: float = 1e6,
               n_samples: int = 65536, amplitude: float = 1.0) -> np.ndarray:
    """Generate a single complex tone at offset from center."""
    t = np.arange(n_samples) / sample_rate
    return amplitude * np.exp(2j * np.pi * freq_offset_hz * t).astype(np.complex64)


def _make_noise(n_samples: int = 65536, power: float = 0.01) -> np.ndarray:
    """Generate complex Gaussian noise."""
    sigma = np.sqrt(power / 2)
    return (sigma * np.random.randn(n_samples) + 1j * sigma * np.random.randn(n_samples)).astype(np.complex64)


# ── PSD ────────────────────────────────────────────────────────────────

class TestComputePsd:
    def test_output_shape(self):
        samples = _make_noise(65536)
        result = compute_psd(samples, sample_rate=1e6, nfft=1024)
        assert isinstance(result, SpectrumResult)
        assert len(result.freqs_hz) == 1024
        assert len(result.power_dbfs) == 1024

    def test_noise_floor_reasonable(self):
        samples = _make_noise(65536, power=0.01)
        result = compute_psd(samples, sample_rate=1e6, nfft=1024)
        assert result.noise_floor_db < 0

    def test_tone_shows_peak(self):
        tone = _make_tone(100e3, n_samples=65536) + _make_noise(65536, 0.001)
        result = compute_psd(tone, sample_rate=1e6, nfft=1024)
        peak_idx = np.argmax(result.power_dbfs)
        assert abs(result.freqs_hz[peak_idx] - 100e3) < 5e3

    def test_peak_freq_property(self):
        tone = _make_tone(200e3, n_samples=65536)
        result = compute_psd(tone, sample_rate=1e6, nfft=4096)
        assert abs(result.peak_freq_hz - 200e3) < 2e3

    def test_snr_property(self):
        tone = _make_tone(50e3, amplitude=1.0) + _make_noise(65536, 0.001)
        result = compute_psd(tone, sample_rate=1e6)
        assert result.snr_db > 10

    def test_center_freq_offset(self):
        tone = _make_tone(100e3, n_samples=65536)
        result = compute_psd(tone, sample_rate=1e6, center_freq=1e9, nfft=1024)
        assert result.freqs_hz[0] > 0.9e9
        assert result.freqs_hz[-1] < 1.1e9

    def test_rbw(self):
        result = compute_psd(_make_noise(65536), sample_rate=1e6, nfft=1024)
        expected_rbw = 1e6 / 1024
        assert abs(result.rbw_hz - expected_rbw) < 50


# ── Waterfall ──────────────────────────────────────────────────────────

class TestComputeWaterfall:
    def test_output_shape(self):
        samples = _make_noise(65536)
        result = compute_waterfall(samples, sample_rate=1e6, nfft=256)
        assert isinstance(result, WaterfallResult)
        assert result.power_dbfs.ndim == 2
        # shape is (n_freq, n_time) — n_freq = nfft = 256
        assert result.power_dbfs.shape[0] == 256

    def test_time_axis(self):
        sr = 1e6
        n = 100000
        samples = _make_noise(n)
        result = compute_waterfall(samples, sample_rate=sr, nfft=256)
        assert result.times_s[0] >= 0
        assert result.times_s[-1] <= n / sr

    def test_max_time_bins(self):
        samples = _make_noise(262144)
        result_default = compute_waterfall(samples, sample_rate=1e6, nfft=256)
        result_limited = compute_waterfall(samples, sample_rate=1e6, nfft=256, max_time_bins=50)
        # Limited should have fewer or equal time bins vs default
        assert result_limited.n_time_bins <= result_default.n_time_bins

    def test_freq_axis(self):
        result = compute_waterfall(_make_noise(65536), sample_rate=1e6, nfft=256)
        assert len(result.freqs_hz) == 256
        assert result.freqs_hz[0] < result.freqs_hz[-1]


# ── Peak finding ───────────────────────────────────────────────────────

class TestFindPeaks:
    def test_single_tone(self):
        tone = _make_tone(150e3, n_samples=65536) + _make_noise(65536, 0.001)
        psd = compute_psd(tone, sample_rate=1e6, nfft=4096)
        peaks = find_peaks(psd, min_snr_db=10)
        assert len(peaks) >= 1
        best = max(peaks, key=lambda p: p.power_db)
        assert abs(best.freq_hz - 150e3) < 5e3
        assert best.snr_db > 10

    def test_two_tones(self):
        s = (_make_tone(100e3, n_samples=65536) +
             _make_tone(-200e3, n_samples=65536) +
             _make_noise(65536, 0.001))
        psd = compute_psd(s, sample_rate=1e6, nfft=4096)
        peaks = find_peaks(psd, min_snr_db=10)
        freqs = sorted(p.freq_hz for p in peaks)
        assert any(abs(f - 100e3) < 10e3 for f in freqs)
        assert any(abs(f + 200e3) < 10e3 for f in freqs)

    def test_no_peaks_in_noise(self):
        noise = _make_noise(65536, 0.01)
        psd = compute_psd(noise, sample_rate=1e6, nfft=1024)
        peaks = find_peaks(psd, min_snr_db=20)
        assert len(peaks) == 0

    def test_peak_has_bandwidth(self):
        tone = _make_tone(100e3, n_samples=65536) + _make_noise(65536, 0.001)
        psd = compute_psd(tone, sample_rate=1e6, nfft=4096)
        peaks = find_peaks(psd, min_snr_db=10)
        best = max(peaks, key=lambda p: p.power_db)
        assert best.bandwidth_hz > 0

    def test_peak_info_dataclass(self):
        p = PeakInfo(freq_hz=1e6, power_db=-10.0, snr_db=30.0, bandwidth_hz=5e3)
        assert p.freq_hz == 1e6
        assert p.power_db == -10.0


# ── Channel power ──────────────────────────────────────────────────────

class TestMeasureChannelPower:
    def test_tone_in_channel(self):
        tone = _make_tone(100e3, n_samples=65536, amplitude=1.0)
        result = measure_channel_power(tone, sample_rate=1e6,
                                       channel_freq=100e3, channel_bw=50e3)
        # Channel with tone should have measurable power
        assert result["channel_power_db"] > -60
        assert result["snr_db"] > 5

    def test_no_signal_channel(self):
        tone = _make_tone(100e3, n_samples=65536) + _make_noise(65536, 0.001)
        on = measure_channel_power(tone, sample_rate=1e6,
                                   channel_freq=100e3, channel_bw=50e3)
        off = measure_channel_power(tone, sample_rate=1e6,
                                    channel_freq=-300e3, channel_bw=50e3)
        assert on["channel_power_db"] > off["channel_power_db"] + 10


# ── Occupied bandwidth ─────────────────────────────────────────────────

class TestEstimateOBW:
    def test_narrowband_vs_wideband(self):
        # A tone concentrated at one frequency should have smaller OBW
        # than white noise spread across the whole band
        tone = _make_tone(0, n_samples=65536, amplitude=10.0) + _make_noise(65536, 0.0001)
        noise = _make_noise(65536, 0.01)
        psd_tone = compute_psd(tone, sample_rate=1e6, nfft=4096)
        psd_noise = compute_psd(noise, sample_rate=1e6, nfft=4096)
        obw_tone = estimate_occupied_bandwidth(psd_tone, fraction=0.99)
        obw_noise = estimate_occupied_bandwidth(psd_noise, fraction=0.99)
        assert obw_tone < obw_noise

    def test_full_noise(self):
        noise = _make_noise(65536, 0.01)
        psd = compute_psd(noise, sample_rate=1e6, nfft=1024)
        obw = estimate_occupied_bandwidth(psd, fraction=0.99)
        assert obw > 500e3
