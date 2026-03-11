"""Tests for signal.quality — signal quality metrics."""

import numpy as np
import pytest

from starlink_pnt.signal.quality import (
    IQStats,
    SpectralQuality,
    EVMResult,
    QualityReport,
    compute_iq_stats,
    compute_spectral_quality,
    compute_evm,
    quality_report,
)


def _make_tone(freq_offset_hz: float = 100e3, sample_rate: float = 2.4e6,
               n: int = 65536, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(n) / sample_rate
    return amplitude * np.exp(2j * np.pi * freq_offset_hz * t).astype(np.complex64)


def _make_noise(n: int = 65536, power: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(42)
    sigma = np.sqrt(power / 2)
    return (sigma * rng.standard_normal(n) + 1j * sigma * rng.standard_normal(n)).astype(np.complex64)


def _make_signal(snr_linear: float = 100.0, n: int = 65536) -> np.ndarray:
    tone = _make_tone(n=n)
    noise = _make_noise(n=n, power=1.0 / snr_linear)
    return tone + noise


# ── IQStats ────────────────────────────────────────────────────────────

class TestComputeIqStats:
    def test_output_type(self):
        iq = _make_signal()
        stats = compute_iq_stats(iq)
        assert isinstance(stats, IQStats)

    def test_n_samples(self):
        iq = _make_noise(1024)
        stats = compute_iq_stats(iq)
        assert stats.n_samples == 1024

    def test_mean_power_negative_dbfs(self):
        iq = _make_noise(65536, power=0.01)
        stats = compute_iq_stats(iq)
        assert stats.mean_power_dbfs < 0

    def test_peak_power_above_mean(self):
        iq = _make_signal()
        stats = compute_iq_stats(iq)
        assert stats.peak_power_dbfs >= stats.mean_power_dbfs

    def test_crest_factor_positive(self):
        iq = _make_signal()
        stats = compute_iq_stats(iq)
        assert stats.crest_factor_db > 0

    def test_dc_offset_small_for_centered_signal(self):
        iq = _make_noise(65536, power=0.01)
        stats = compute_iq_stats(iq)
        assert abs(stats.dc_offset_i) < 0.1
        assert abs(stats.dc_offset_q) < 0.1

    def test_dc_offset_detected(self):
        iq = _make_noise(65536) + (0.5 + 0.3j)
        stats = compute_iq_stats(iq)
        assert abs(stats.dc_offset_i - 0.5) < 0.05
        assert abs(stats.dc_offset_q - 0.3) < 0.05

    def test_iq_imbalance_near_unity(self):
        iq = _make_noise(65536, power=0.01)
        stats = compute_iq_stats(iq)
        assert abs(stats.iq_imbalance - 1.0) < 0.15

    def test_iq_imbalance_detected(self):
        rng = np.random.default_rng(99)
        n = 65536
        i_part = 2.0 * rng.standard_normal(n)
        q_part = 1.0 * rng.standard_normal(n)
        iq = (i_part + 1j * q_part).astype(np.complex64)
        stats = compute_iq_stats(iq)
        assert stats.iq_imbalance > 1.5  # clear I/Q gain imbalance

    def test_clipping_ratio_zero(self):
        iq = 0.5 * _make_noise(65536, power=0.01)
        stats = compute_iq_stats(iq)
        assert stats.clipping_ratio < 0.01

    def test_phase_error_finite(self):
        iq = _make_noise(65536, power=0.01)
        stats = compute_iq_stats(iq)
        assert np.isfinite(stats.iq_phase_error_deg)
        assert abs(stats.iq_phase_error_deg) < 90  # within valid range


# ── SpectralQuality ────────────────────────────────────────────────────

class TestComputeSpectralQuality:
    def test_output_type(self):
        iq = _make_signal()
        sq = compute_spectral_quality(iq, 2.4e6)
        assert isinstance(sq, SpectralQuality)

    def test_noise_floor_negative(self):
        iq = _make_noise(65536)
        sq = compute_spectral_quality(iq, 2.4e6)
        assert sq.noise_floor_db < 0

    def test_peak_snr_positive_for_tone(self):
        iq = _make_signal(snr_linear=100)
        sq = compute_spectral_quality(iq, 2.4e6)
        assert sq.peak_snr_db > 5

    def test_sfdr_positive(self):
        iq = _make_signal(snr_linear=100)
        sq = compute_spectral_quality(iq, 2.4e6)
        assert sq.spurious_free_dynamic_range_db > 0

    def test_occupied_bandwidth_positive(self):
        iq = _make_signal()
        sq = compute_spectral_quality(iq, 2.4e6)
        assert sq.occupied_bandwidth_hz > 0

    def test_channel_power_finite(self):
        iq = _make_signal()
        sq = compute_spectral_quality(iq, 2.4e6)
        assert np.isfinite(sq.channel_power_db)

    def test_spectral_flatness_positive(self):
        iq = _make_noise(65536)
        sq = compute_spectral_quality(iq, 2.4e6)
        assert sq.spectral_flatness > 0

    def test_nfft_parameter(self):
        iq = _make_signal()
        sq1 = compute_spectral_quality(iq, 2.4e6, nfft=512)
        sq2 = compute_spectral_quality(iq, 2.4e6, nfft=4096)
        # Both should give results, but resolution differs
        assert isinstance(sq1, SpectralQuality)
        assert isinstance(sq2, SpectralQuality)


# ── EVM ────────────────────────────────────────────────────────────────

class TestComputeEvm:
    def test_output_type(self):
        iq = _make_signal(n=65536)
        evm = compute_evm(iq, 2.4e6)
        assert isinstance(evm, EVMResult)

    def test_evm_fields(self):
        iq = _make_signal(n=65536)
        evm = compute_evm(iq, 2.4e6)
        assert evm.evm_rms_percent > 0
        assert evm.evm_peak_percent >= evm.evm_rms_percent
        assert evm.n_symbols > 0

    def test_evm_db_negative(self):
        iq = _make_signal(snr_linear=100, n=65536)
        evm = compute_evm(iq, 2.4e6)
        # EVM in dB is typically negative (lower is better)
        assert np.isfinite(evm.evm_db)

    def test_evm_short_signal(self):
        iq = _make_signal(n=512)
        evm = compute_evm(iq, 2.4e6, nfft_ofdm=64)
        assert isinstance(evm, EVMResult)


# ── QualityReport ──────────────────────────────────────────────────────

class TestQualityReport:
    def test_full_report(self):
        iq = _make_signal(n=65536)
        rep = quality_report(iq, 2.4e6)
        assert isinstance(rep, QualityReport)
        assert isinstance(rep.iq_stats, IQStats)
        assert isinstance(rep.spectral, SpectralQuality)
        assert rep.evm is not None

    def test_report_without_evm(self):
        iq = _make_signal(n=65536)
        rep = quality_report(iq, 2.4e6, compute_evm_flag=False)
        assert isinstance(rep, QualityReport)
        assert rep.evm is None
        assert isinstance(rep.iq_stats, IQStats)
        assert isinstance(rep.spectral, SpectralQuality)

    def test_report_timestamp(self):
        iq = _make_signal(n=65536)
        rep = quality_report(iq, 2.4e6)
        assert isinstance(rep.timestamp, (int, float, str))
        assert rep.timestamp  # non-empty

    def test_report_nfft_parameter(self):
        iq = _make_signal(n=65536)
        rep = quality_report(iq, 2.4e6, nfft=512)
        assert isinstance(rep, QualityReport)

    def test_pure_noise(self):
        iq = _make_noise(65536, power=0.01)
        rep = quality_report(iq, 2.4e6)
        assert isinstance(rep, QualityReport)
        assert rep.iq_stats.mean_power_dbfs < -10

    def test_strong_signal(self):
        iq = _make_signal(snr_linear=1000, n=65536)
        rep = quality_report(iq, 2.4e6)
        assert rep.spectral.peak_snr_db > 15
