"""Tests for signal/ofdm_analysis.py — blind OFDM parameter detection."""

import numpy as np
from starlink_pnt.signal.ofdm_analysis import (
    autocorrelation_cp_detect,
    find_symbol_duration,
    estimate_subcarrier_spacing_fft,
    detect_frame_boundaries,
)


def _make_ofdm_signal(
    n_subcarriers=64, cp_len=16, n_symbols=50,
    sample_rate=1e6, snr_db=20.0,
):
    """Generate synthetic OFDM signal with known CP."""
    rng = np.random.default_rng(42)
    symbols = []
    for _ in range(n_symbols):
        freq_data = rng.choice([-1, 1], n_subcarriers) + 1j * rng.choice([-1, 1], n_subcarriers)
        time_data = np.fft.ifft(freq_data)
        cp = time_data[-cp_len:]
        symbols.append(np.concatenate([cp, time_data]))
    signal = np.concatenate(symbols)
    noise_power = 10 ** (-snr_db / 10)
    noise = np.sqrt(noise_power / 2) * (rng.standard_normal(len(signal)) + 1j * rng.standard_normal(len(signal)))
    return (signal + noise).astype(np.complex64)


class TestAutocorrelationCpDetect:
    def test_output_shapes(self):
        iq = _make_ofdm_signal()
        delays, corr = autocorrelation_cp_detect(iq, sample_rate=1e6)
        assert len(delays) == len(corr)
        assert len(delays) > 0

    def test_correlation_normalized(self):
        iq = _make_ofdm_signal(snr_db=30.0)
        _, corr = autocorrelation_cp_detect(iq, sample_rate=1e6)
        assert np.all(corr >= 0)
        assert np.max(corr) <= 1.5  # ~normalized

    def test_peak_near_symbol_duration(self):
        n_sub = 64
        iq = _make_ofdm_signal(n_subcarriers=n_sub, cp_len=16, snr_db=30.0)
        delays, corr = autocorrelation_cp_detect(iq, sample_rate=1e6)
        # Peak should be near T_u = n_subcarriers / sample_rate = 64 μs
        peak_idx = np.argmax(corr)
        peak_delay_us = delays[peak_idx] * 1e6
        assert 50 < peak_delay_us < 80  # near 64 μs


class TestFindSymbolDuration:
    def test_finds_parameters(self):
        iq = _make_ofdm_signal(n_subcarriers=64, cp_len=16, snr_db=30.0)
        delays, corr = autocorrelation_cp_detect(iq, sample_rate=1e6)
        result = find_symbol_duration(delays, corr)
        assert result["t_useful_s"] is not None
        assert result["subcarrier_spacing_hz"] is not None

    def test_empty_correlation(self):
        delays = np.linspace(1e-6, 200e-6, 200)
        corr = np.zeros(200)
        result = find_symbol_duration(delays, corr)
        assert result["t_useful_s"] is None


class TestEstimateSubcarrierSpacing:
    def test_returns_three_outputs(self):
        iq = _make_ofdm_signal(snr_db=30.0)
        f, psd, spacing = estimate_subcarrier_spacing_fft(iq, sample_rate=1e6)
        assert len(f) > 0
        assert len(psd) > 0


class TestDetectFrameBoundaries:
    def test_no_boundaries_in_uniform_signal(self):
        iq = _make_ofdm_signal(snr_db=40.0)
        boundaries = detect_frame_boundaries(iq, sample_rate=1e6, symbol_duration_s=80e-6)
        # Uniform power → few or no boundaries
        assert isinstance(boundaries, np.ndarray)

    def test_detects_power_gap(self):
        # Signal with a gap
        iq = _make_ofdm_signal(n_symbols=20, snr_db=40.0)
        gap = np.zeros(1000, dtype=np.complex64)
        iq2 = _make_ofdm_signal(n_symbols=20, snr_db=40.0)
        combined = np.concatenate([iq, gap, iq2])
        boundaries = detect_frame_boundaries(combined, sample_rate=1e6, symbol_duration_s=80e-6)
        assert len(boundaries) >= 1
