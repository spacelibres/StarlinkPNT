"""Tests for signal/doppler_extract.py — Doppler extraction from IQ."""

import numpy as np
from starlink_pnt.signal.doppler_extract import (
    extract_doppler_fft,
    extract_doppler_pll,
    compute_spectrogram,
)


def _make_tone(freq_hz=5000.0, sample_rate=1e6, duration_s=0.05, snr_db=30.0):
    """Helper: generate complex tone at freq_hz."""
    n = int(duration_s * sample_rate)
    t = np.arange(n) / sample_rate
    signal = np.exp(1j * 2 * np.pi * freq_hz * t)
    noise_power = 10 ** (-snr_db / 10)
    noise = np.sqrt(noise_power / 2) * (np.random.randn(n) + 1j * np.random.randn(n))
    return (signal + noise).astype(np.complex64)


class TestExtractDopplerFFT:
    def test_output_shape(self):
        iq = _make_tone()
        times, freqs = extract_doppler_fft(iq, sample_rate=1e6, window_samples=4096)
        assert len(times) == len(freqs)
        assert len(times) > 0

    def test_detects_known_tone(self):
        iq = _make_tone(freq_hz=3000.0, snr_db=40.0)
        _, freqs = extract_doppler_fft(iq, sample_rate=1e6, window_samples=4096)
        # Mean detected frequency should be close to 3 kHz
        assert abs(np.mean(freqs) - 3000.0) < 500

    def test_times_increase(self):
        iq = _make_tone()
        times, _ = extract_doppler_fft(iq, sample_rate=1e6, window_samples=4096)
        assert np.all(np.diff(times) > 0)


class TestExtractDopplerPLL:
    def test_output_shape(self):
        iq = _make_tone(duration_s=0.01)
        times, freqs = extract_doppler_pll(iq, sample_rate=1e6)
        assert len(times) == len(freqs) == len(iq)

    def test_tracks_constant_frequency(self):
        iq = _make_tone(freq_hz=1000.0, snr_db=40.0, duration_s=0.02)
        _, freqs = extract_doppler_pll(iq, sample_rate=1e6, initial_freq_hz=900.0)
        # PLL should converge: last 20% of estimates near 1 kHz
        tail = freqs[int(0.8 * len(freqs)):]
        assert abs(np.mean(tail) - 1000.0) < 200


class TestComputeSpectrogram:
    def test_output_shapes(self):
        iq = _make_tone()
        f, t, pdb = compute_spectrogram(iq, sample_rate=1e6, nfft=1024)
        assert len(f) == 1024
        assert pdb.shape[0] == 1024
        assert pdb.shape[1] == len(t)

    def test_power_in_db(self):
        iq = _make_tone(snr_db=40.0)
        _, _, pdb = compute_spectrogram(iq, sample_rate=1e6, nfft=1024)
        # dB values should all be finite
        assert np.all(np.isfinite(pdb))
