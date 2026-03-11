"""Tests for TDOA cross-correlation and simulation."""

import numpy as np
from starlink_pnt.tdoa.correlator import (
    cross_correlate_tdoa,
    tdoa_to_range_difference,
    simulate_tdoa,
)
from starlink_pnt.core import C


class TestCrossCorrelateTdoa:
    """Test FFT cross-correlation TDOA extraction."""

    def test_zero_delay(self):
        """Identical signals should give TDOA ≈ 0."""
        rng = np.random.default_rng(42)
        sig = rng.standard_normal(8192) + 1j * rng.standard_normal(8192)
        tdoa_s, snr, _, _ = cross_correlate_tdoa(sig, sig, sample_rate=1e6)
        assert abs(tdoa_s) < 1e-6  # << 1 sample at 1 MHz

    def test_known_delay(self):
        """Delayed signal should give correct TDOA magnitude."""
        rng = np.random.default_rng(42)
        sig = rng.standard_normal(16384) + 1j * rng.standard_normal(16384)
        fs = 10e6
        delay_samples = 50
        delayed = np.zeros_like(sig)
        delayed[delay_samples:] = sig[:-delay_samples]

        tdoa_s, snr, _, _ = cross_correlate_tdoa(sig, delayed, sample_rate=fs)
        expected_tdoa = delay_samples / fs
        assert abs(abs(tdoa_s) - expected_tdoa) < 2.0 / fs  # Within 2 samples

    def test_snr_positive_for_correlated(self):
        """Correlated signals should have positive SNR."""
        rng = np.random.default_rng(42)
        sig = rng.standard_normal(4096) + 1j * rng.standard_normal(4096)
        _, snr, _, _ = cross_correlate_tdoa(sig, sig, sample_rate=1e6)
        assert snr > 5.0


class TestTdoaToRange:
    """Test TDOA → range difference conversion."""

    def test_positive(self):
        diff = tdoa_to_range_difference(1e-6)
        assert abs(diff - C * 1e-6) < 0.01

    def test_zero(self):
        assert tdoa_to_range_difference(0.0) == 0.0

    def test_negative(self):
        diff = tdoa_to_range_difference(-1e-6)
        assert diff < 0


class TestSimulateTdoa:
    """Test TDOA simulation."""

    def test_collinear_zero(self, oslo_ecef, ref_station_ecef, overhead_satellite_ecef):
        """Same station should give TDOA = 0."""
        tdoa = simulate_tdoa(oslo_ecef, oslo_ecef, overhead_satellite_ecef,
                             clock_noise_s=0.0, measurement_noise_s=0.0)
        assert abs(tdoa) < 1e-12

    def test_sign_convention(self, oslo_ecef, ref_station_ecef, overhead_satellite_ecef):
        """TDOA sign should be consistent: positive if sat closer to station_a."""
        # Satellite overhead oslo → closer to oslo than to ref
        tdoa = simulate_tdoa(oslo_ecef, ref_station_ecef, overhead_satellite_ecef,
                             clock_noise_s=0.0, measurement_noise_s=0.0)
        range_a = np.linalg.norm(overhead_satellite_ecef - oslo_ecef)
        range_b = np.linalg.norm(overhead_satellite_ecef - ref_station_ecef)
        expected_sign = np.sign(range_a - range_b)
        assert np.sign(tdoa) == expected_sign or abs(tdoa) < 1e-12

    def test_noise_adds_variability(self, oslo_ecef, ref_station_ecef, overhead_satellite_ecef):
        """With noise, repeated measurements should differ."""
        measurements = [
            simulate_tdoa(oslo_ecef, ref_station_ecef, overhead_satellite_ecef,
                          clock_noise_s=5e-9)
            for _ in range(50)
        ]
        assert np.std(measurements) > 1e-10  # Non-zero variability

    def test_noise_free_geometric(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Without noise, TDOA should match geometric range difference exactly."""
        for sat_pos in satellite_constellation:
            tdoa = simulate_tdoa(oslo_ecef, ref_station_ecef, sat_pos,
                                 clock_noise_s=0.0, measurement_noise_s=0.0)
            range_a = np.linalg.norm(sat_pos - oslo_ecef)
            range_b = np.linalg.norm(sat_pos - ref_station_ecef)
            expected = (range_a - range_b) / C
            assert abs(tdoa - expected) < 1e-15
