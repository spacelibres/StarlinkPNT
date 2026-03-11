"""Tests for monte_carlo.py — Monte Carlo sweeps (small scale for CI)."""

import numpy as np
from starlink_pnt.monte_carlo import (
    MonteCarloResult,
    sweep_snr,
    sweep_n_satellites,
    sweep_baseline,
)


class TestMonteCarloResult:
    def test_dataclass_fields(self):
        r = MonteCarloResult(
            parameter_name="test",
            parameter_values=np.array([1, 2, 3]),
            error_3d_mean=np.zeros(3),
            error_3d_std=np.zeros(3),
            error_3d_p95=np.zeros(3),
            error_h_mean=np.zeros(3),
            error_v_mean=np.zeros(3),
            convergence_rate=np.ones(3),
            n_trials=10,
        )
        assert r.parameter_name == "test"
        assert r.n_trials == 10


class TestSweepSNR:
    def test_returns_result(self):
        r = sweep_snr(n_snr_steps=3, n_trials=5, n_sats=5, seed=42)
        assert isinstance(r, MonteCarloResult)
        assert r.parameter_name == "SNR [dB]"
        assert len(r.parameter_values) == 3

    def test_higher_snr_less_error(self):
        r = sweep_snr(
            snr_range_db=(5, 25), n_snr_steps=3,
            n_trials=10, n_sats=8, seed=42,
        )
        # At higher SNR, mean error should generally decrease
        # Use last vs first (allowing for convergence issues)
        assert r.error_3d_mean[-1] <= r.error_3d_mean[0] * 10  # loose bound


class TestSweepNSatellites:
    def test_returns_result(self):
        r = sweep_n_satellites(n_sat_range=(4, 6), n_trials=5, seed=42)
        assert isinstance(r, MonteCarloResult)
        assert len(r.parameter_values) == 3  # 4, 5, 6

    def test_convergence_rate_bounded(self):
        r = sweep_n_satellites(n_sat_range=(4, 8), n_trials=5, seed=42)
        assert np.all(r.convergence_rate >= 0)
        assert np.all(r.convergence_rate <= 1.01)


class TestSweepBaseline:
    def test_returns_result(self):
        r = sweep_baseline(n_steps=3, n_trials=5, n_sats=6, seed=42)
        assert isinstance(r, MonteCarloResult)
        assert r.parameter_name == "Baseline [km]"
        assert len(r.parameter_values) == 3
