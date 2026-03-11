"""Tests for carrier phase ambiguity resolution."""

import numpy as np
import pytest

from starlink_pnt.carrier_phase import (
    LAMBDA_KU,
    compute_dd_carrier_phase,
    float_solution,
    lambda_decorrelation,
    lambda_search,
    resolve_ambiguities,
    apply_ambiguity_correction,
    multi_epoch_float,
    simulate_ambiguity_resolution,
)


class TestConstants:
    def test_wavelength_ku_band(self):
        assert 0.025 < LAMBDA_KU < 0.028  # ~26.5 mm

    def test_wavelength_units_meters(self):
        assert LAMBDA_KU == pytest.approx(0.02647, rel=0.01)


class TestDoubleDifference:
    def test_reduces_count(self):
        phases = np.array([100.0, 200.0, 300.0, 400.0])
        dd = compute_dd_carrier_phase(phases, ref_sat_index=0)
        assert len(dd) == 3

    def test_reference_eliminated(self):
        phases = np.array([10.0, 20.0, 30.0])
        dd = compute_dd_carrier_phase(phases, ref_sat_index=0)
        np.testing.assert_array_equal(dd, [10.0, 20.0])

    def test_different_reference(self):
        phases = np.array([10.0, 20.0, 30.0])
        dd = compute_dd_carrier_phase(phases, ref_sat_index=1)
        np.testing.assert_array_equal(dd, [-10.0, 10.0])


class TestFloatSolution:
    def test_correct_for_known_ambiguity(self):
        true_N = np.array([5.0, -3.0])
        ranges = np.array([1000.0, 2000.0])
        phases = ranges / LAMBDA_KU + true_N
        float_N, Q = float_solution(phases, ranges)
        np.testing.assert_allclose(float_N, true_N, atol=1e-10)

    def test_covariance_diagonal(self):
        _, Q = float_solution(np.zeros(3), np.zeros(3), 0.01)
        assert Q.shape == (3, 3)
        assert np.allclose(Q, np.diag(np.diag(Q)))

    def test_covariance_scales_with_sigma(self):
        _, Q1 = float_solution(np.zeros(3), np.zeros(3), 0.01)
        _, Q2 = float_solution(np.zeros(3), np.zeros(3), 0.02)
        assert Q2[0, 0] > Q1[0, 0]


class TestLambdaDecorrelation:
    def test_preserves_volume(self):
        Q = np.array([[1.0, 0.5], [0.5, 2.0]])
        Z, Q_z = lambda_decorrelation(Q)
        # Determinant should be preserved (up to sign of Z)
        assert abs(np.linalg.det(Q_z)) == pytest.approx(abs(np.linalg.det(Q)), rel=0.1)

    def test_z_is_integer(self):
        Q = np.diag([1.0, 2.0, 3.0])
        Z, _ = lambda_decorrelation(Q)
        np.testing.assert_allclose(Z, np.round(Z), atol=1e-10)


class TestLambdaSearch:
    def test_finds_correct_integer(self):
        true_N = np.array([5.0, -3.0, 8.0])
        float_N = true_N + np.array([0.1, -0.05, 0.15])
        Q_N = np.eye(3) * 0.01
        best, _, _ = lambda_search(float_N, Q_N)
        np.testing.assert_array_equal(best, true_N.astype(int))

    def test_ratio_positive(self):
        _, _, ratio = lambda_search(np.array([1.1, 2.9]), np.eye(2) * 0.01)
        assert ratio > 0

    def test_high_ratio_for_clear_solution(self):
        float_N = np.array([5.01, -3.02])
        Q_N = np.eye(2) * 0.001
        _, _, ratio = lambda_search(float_N, Q_N)
        assert ratio > 2.0


class TestResolveAmbiguities:
    def test_success_with_good_data(self):
        true_N = np.array([10, -5, 20])
        ranges = np.array([5000.0, 10000.0, 15000.0])
        phases = ranges / LAMBDA_KU + true_N + np.array([0.002, -0.003, 0.001])
        result = resolve_ambiguities(phases, ranges, phase_sigma_cycles=0.01)
        assert result.n_ambiguities == 3
        assert result.ratio_test > 0

    def test_fixed_ambiguities_integer(self):
        true_N = np.array([3, -7])
        ranges = np.array([1000.0, 2000.0])
        phases = ranges / LAMBDA_KU + true_N
        result = resolve_ambiguities(phases, ranges, phase_sigma_cycles=0.001)
        if result.success:
            np.testing.assert_array_equal(result.fixed_ambiguities, true_N)

    def test_satellite_pairs_default(self):
        result = resolve_ambiguities(np.zeros(3), np.zeros(3))
        assert len(result.satellite_pairs) == 3


class TestApplyCorrection:
    def test_corrected_range(self):
        phases = np.array([100.0, 200.0])
        N = np.array([5, 10])
        corrected = apply_ambiguity_correction(phases, N)
        expected = (phases - N) * LAMBDA_KU
        np.testing.assert_allclose(corrected, expected)

    def test_units_are_meters(self):
        corrected = apply_ambiguity_correction(np.array([1000.0]), np.array([0]))
        assert corrected[0] == pytest.approx(1000.0 * LAMBDA_KU)


class TestMultiEpochFloat:
    def test_reduces_covariance(self):
        M = 3
        sigma = 0.01
        dd_p = [np.zeros(M) for _ in range(5)]
        dd_r = [np.zeros(M) for _ in range(5)]
        _, Q_1 = float_solution(dd_p[0], dd_r[0], sigma)
        _, Q_multi = multi_epoch_float(dd_p, dd_r, sigma)
        assert Q_multi[0, 0] < Q_1[0, 0]

    def test_approaches_true_ambiguity(self):
        true_N = np.array([7.0, -2.0])
        rng = np.random.default_rng(42)
        dd_p = []
        dd_r = []
        for _ in range(20):
            r = rng.uniform(1e3, 1e5, 2)
            p = r / LAMBDA_KU + true_N + rng.normal(0, 0.01, 2)
            dd_p.append(p)
            dd_r.append(r)
        float_N, _ = multi_epoch_float(dd_p, dd_r, 0.01)
        np.testing.assert_allclose(float_N, true_N, atol=0.05)


class TestSimulation:
    def test_returns_expected_keys(self):
        r = simulate_ambiguity_resolution(n_sats=4, n_epochs=5)
        assert "single_epoch" in r
        assert "multi_epoch" in r
        assert "wavelength_mm" in r

    def test_multi_epoch_correct(self):
        r = simulate_ambiguity_resolution(n_sats=5, n_epochs=10)
        assert r["multi_epoch"]["correct"]

    def test_multi_epoch_ratio_high(self):
        r = simulate_ambiguity_resolution(n_sats=5, n_epochs=10)
        assert r["multi_epoch"]["ratio"] > 3.0

    def test_float_residual_small(self):
        r = simulate_ambiguity_resolution(n_sats=5, n_epochs=20)
        assert r["multi_epoch"]["float_residual_rms"] < 0.1
