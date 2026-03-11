"""Tests for constellation clock estimation."""

import numpy as np
from starlink_pnt.clock.estimator import (
    ConstellationClockState,
    fit_satellite_clock,
    estimate_ensemble_clock,
    update_constellation_state,
    simulate_constellation_clocks,
)


class TestFitSatelliteClock:
    """Test single-satellite clock fitting."""

    def test_constant_offset(self):
        """Fit should recover constant clock offset."""
        times = np.linspace(0, 3600, 100)
        offset = 50e-9  # 50 ns
        offsets = np.full_like(times, offset)
        clock = fit_satellite_clock(60001, times, offsets)
        assert abs(clock.a0 - offset) < 1e-9
        assert abs(clock.a1) < 1e-15  # No drift

    def test_linear_drift(self):
        """Fit should recover linear drift."""
        times = np.linspace(0, 3600, 200)
        drift = 1e-12  # 1 ps/s
        offsets = 10e-9 + drift * times
        clock = fit_satellite_clock(60002, times, offsets)
        assert abs(clock.a1 - drift) < 1e-14

    def test_predict_matches_data(self):
        """Predicted values should match fitted data within noise."""
        rng = np.random.default_rng(42)
        times = np.linspace(0, 7200, 300)
        true_offset = 20e-9 + 5e-13 * times
        noise = rng.standard_normal(300) * 1e-9
        offsets = true_offset + noise

        clock = fit_satellite_clock(60003, times, offsets)
        predicted = clock.predict_array(times)
        residuals = offsets - predicted
        assert np.std(residuals) < 5e-9  # Residuals < 5 ns

    def test_sigma_positive(self):
        times = np.linspace(0, 3600, 100)
        offsets = np.random.default_rng(42).standard_normal(100) * 20e-9
        clock = fit_satellite_clock(60004, times, offsets)
        assert clock.sigma > 0


class TestEnsembleClock:
    """Test constellation ensemble estimation."""

    def test_ensemble_reduces_noise(self):
        """Ensemble of N clocks should have σ ≈ σ_individual / √N."""
        times, all_offsets = simulate_constellation_clocks(
            n_satellites=100, duration_s=3600, individual_sigma_s=20e-9,
        )
        state = ConstellationClockState()
        for i, offsets in enumerate(all_offsets):
            state = update_constellation_state(state, 60000 + i, times, offsets, times[-1])

        _, ens_sigma = estimate_ensemble_clock(state, times[-1])
        individual_sigma = np.mean([c.sigma for c in state.clocks.values()])
        theoretical = individual_sigma / np.sqrt(100)
        # Allow 3× tolerance for statistical variation
        assert ens_sigma < theoretical * 3

    def test_ensemble_n_satellites(self):
        """State should track correct number of satellites."""
        state = ConstellationClockState()
        times = np.linspace(0, 100, 50)
        for i in range(10):
            offsets = np.random.default_rng(i).standard_normal(50) * 10e-9
            state = update_constellation_state(state, 60000 + i, times, offsets, times[-1])
        assert state.n_satellites == 10


class TestSimulateConstellationClocks:
    """Test clock simulation."""

    def test_output_shapes(self):
        times, all_offsets = simulate_constellation_clocks(
            n_satellites=20, duration_s=1000, dt_s=10,
        )
        assert len(all_offsets) == 20
        assert len(times) == len(all_offsets[0])

    def test_offsets_realistic_scale(self):
        """Offsets should be on ns scale (< 1 μs)."""
        times, all_offsets = simulate_constellation_clocks(
            n_satellites=5, duration_s=3600,
        )
        for offsets in all_offsets:
            assert np.max(np.abs(offsets)) < 1e-6  # < 1 μs
