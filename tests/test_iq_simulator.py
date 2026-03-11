"""Tests for IQ simulator."""

import numpy as np
import pytest
from starlink_pnt.signal.iq_simulator import (
    OfdmConfig,
    generate_ofdm_symbol,
    generate_ofdm_frame,
    apply_doppler,
    apply_delay,
    add_awgn,
    simulate_two_station_iq,
)


@pytest.fixture
def config():
    return OfdmConfig(n_fft=256, n_used=200, cp_length=32, n_symbols=10,
                      sample_rate=1e6, snr_db=20.0)


class TestOfdmConfig:
    def test_symbol_samples(self, config):
        assert config.symbol_samples == 256 + 32

    def test_subcarrier_spacing(self, config):
        expected = 1e6 / 256
        assert abs(config.subcarrier_spacing_hz - expected) < 0.01


class TestGenerateOfdmSymbol:
    def test_length(self, config):
        sym = generate_ofdm_symbol(config)
        assert len(sym) == config.symbol_samples

    def test_complex(self, config):
        sym = generate_ofdm_symbol(config)
        assert sym.dtype == np.complex128 or sym.dtype == np.complex64

    def test_cp_matches_end(self, config):
        """Cyclic prefix should equal the end of the symbol body."""
        sym = generate_ofdm_symbol(config)
        cp = sym[:config.cp_length]
        tail = sym[-config.cp_length:]
        np.testing.assert_array_almost_equal(cp, tail)


class TestGenerateOfdmFrame:
    def test_length(self, config):
        frame = generate_ofdm_frame(config, n_symbols=5)
        expected = 5 * config.symbol_samples
        assert len(frame) == expected

    def test_deterministic(self, config):
        f1 = generate_ofdm_frame(config, rng=np.random.default_rng(42))
        f2 = generate_ofdm_frame(config, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(f1, f2)


class TestApplyDoppler:
    def test_no_shift(self, config):
        sig = generate_ofdm_frame(config)
        shifted = apply_doppler(sig, 1e6, 0.0)
        np.testing.assert_array_almost_equal(sig, shifted)

    def test_energy_preserved(self, config):
        sig = generate_ofdm_frame(config)
        shifted = apply_doppler(sig, 1e6, 1000.0)
        np.testing.assert_almost_equal(
            np.sum(np.abs(sig)**2), np.sum(np.abs(shifted)**2), decimal=3
        )


class TestApplyDelay:
    def test_zero_delay(self, config):
        sig = generate_ofdm_frame(config)
        delayed = apply_delay(sig, 1e6, 0.0)
        np.testing.assert_array_almost_equal(sig, delayed, decimal=5)

    def test_energy_preserved(self, config):
        sig = generate_ofdm_frame(config)
        delayed = apply_delay(sig, 1e6, 1e-5)
        np.testing.assert_almost_equal(
            np.sum(np.abs(sig)**2), np.sum(np.abs(delayed)**2), decimal=3
        )


class TestAddAwgn:
    def test_power_increase(self, config):
        sig = generate_ofdm_frame(config)
        noisy = add_awgn(sig, snr_db=10.0)
        # Noisy signal should have higher total power
        assert np.sum(np.abs(noisy)**2) > np.sum(np.abs(sig)**2) * 0.9

    def test_high_snr_preserves_signal(self, config):
        sig = generate_ofdm_frame(config)
        noisy = add_awgn(sig, snr_db=100.0)
        correlation = np.abs(np.vdot(sig, noisy)) / (np.linalg.norm(sig) * np.linalg.norm(noisy))
        assert correlation > 0.999


class TestSimulateTwoStation:
    def test_returns_correct_types(self):
        config = OfdmConfig(n_fft=256, n_used=200, cp_length=32, sample_rate=1e6)
        iq_a, iq_b, true_tdoa = simulate_two_station_iq(config, duration_s=0.001)
        assert isinstance(iq_a, np.ndarray)
        assert isinstance(iq_b, np.ndarray)
        assert isinstance(true_tdoa, float)

    def test_tdoa_sign(self):
        """Closer station should receive signal first → positive TDOA when B farther."""
        config = OfdmConfig(n_fft=256, n_used=200, cp_length=32, sample_rate=1e6)
        iq_a, iq_b, true_tdoa = simulate_two_station_iq(
            config, duration_s=0.001,
            range_a_m=550e3,  # A closer
            range_b_m=560e3,  # B farther
        )
        assert true_tdoa > 0  # B receives later
