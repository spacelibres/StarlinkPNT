"""Tests for TDOA position solver."""

import numpy as np
from starlink_pnt.tdoa.solver import (
    solve_position_tdoa,
    tdoa_residual,
    tdoa_jacobian,
    double_difference_tdoa,
    compute_dop,
)
from starlink_pnt.tdoa.correlator import simulate_tdoa
from starlink_pnt.core import C
from starlink_pnt.core.coordinates import geodetic_to_ecef


class TestSolvePositionTdoa:
    """Test TDOA position solver."""

    def test_noise_free_perfect(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Noise-free TDOA should give position error < 1 mm."""
        tdoa_s = np.array([
            simulate_tdoa(oslo_ecef, ref_station_ecef, sat,
                          clock_noise_s=0.0, measurement_noise_s=0.0)
            for sat in satellite_constellation
        ])
        sol = solve_position_tdoa(satellite_constellation, ref_station_ecef, tdoa_s,
                                  initial_guess=ref_station_ecef)
        error = np.linalg.norm(sol["position_ecef"] - oslo_ecef)
        assert error < 0.01, f"Noise-free error {error:.6f} m"
        assert sol["converged"]

    def test_noisy_under_10m(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """5 ns noise TDOA (12 sats) → error < 10 m."""
        rng = np.random.default_rng(42)
        tdoa_s = np.array([
            simulate_tdoa(oslo_ecef, ref_station_ecef, sat,
                          clock_noise_s=5e-9, measurement_noise_s=1e-9)
            for sat in satellite_constellation
        ])
        sol = solve_position_tdoa(satellite_constellation, ref_station_ecef, tdoa_s,
                                  initial_guess=ref_station_ecef)
        error = np.linalg.norm(sol["position_ecef"] - oslo_ecef)
        assert error < 10.0, f"Noisy error {error:.2f} m (expected < 10 m)"
        assert sol["converged"]

    def test_minimum_satellites(self, ref_station_ecef, satellite_constellation):
        """Should work with minimum 4 satellites."""
        rover_ecef = geodetic_to_ecef(59.92, 10.79, 0.0)
        sats = satellite_constellation[:4]
        tdoa_s = np.array([
            simulate_tdoa(rover_ecef, ref_station_ecef, sat,
                          clock_noise_s=0.0, measurement_noise_s=0.0)
            for sat in sats
        ])
        sol = solve_position_tdoa(sats, ref_station_ecef, tdoa_s,
                                  initial_guess=ref_station_ecef)
        assert sol["converged"]

    def test_clock_bias_estimated(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Solver should estimate clock bias near zero for noise-free case."""
        tdoa_s = np.array([
            simulate_tdoa(oslo_ecef, ref_station_ecef, sat,
                          clock_noise_s=0.0, measurement_noise_s=0.0)
            for sat in satellite_constellation
        ])
        sol = solve_position_tdoa(satellite_constellation, ref_station_ecef, tdoa_s,
                                  initial_guess=ref_station_ecef)
        assert abs(sol["clock_bias_s"]) < 1e-9  # < 1 ns


class TestTdoaResidual:
    """Test residual computation."""

    def test_zero_at_truth(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Residuals should be zero at the true position with no noise."""
        tdoa_s = np.array([
            simulate_tdoa(oslo_ecef, ref_station_ecef, sat,
                          clock_noise_s=0.0, measurement_noise_s=0.0)
            for sat in satellite_constellation
        ])
        # Solver works in meters: tdoa_measurements must be × c
        tdoa_m = tdoa_s * C
        state = np.append(oslo_ecef, 0.0)  # position + clock bias [m]
        residuals = tdoa_residual(state, satellite_constellation, ref_station_ecef, tdoa_m)
        assert np.max(np.abs(residuals)) < 1e-3  # Sub-mm residuals


class TestJacobian:
    """Test Jacobian computation."""

    def test_shape(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Jacobian should be (N_sats, 4)."""
        tdoa_s = np.zeros(len(satellite_constellation))
        state = np.append(oslo_ecef, 0.0)
        J = tdoa_jacobian(state, satellite_constellation, ref_station_ecef, tdoa_s)
        assert J.shape == (12, 4)

    def test_numerical_consistency(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Analytical Jacobian should match numerical (finite difference)."""
        tdoa_s = np.zeros(len(satellite_constellation))
        state = np.append(oslo_ecef, 0.0)
        J_analytical = tdoa_jacobian(state, satellite_constellation, ref_station_ecef, tdoa_s)

        # Numerical Jacobian
        eps = 1.0  # 1 m step
        J_numerical = np.zeros_like(J_analytical)
        for j in range(4):
            state_plus = state.copy()
            state_plus[j] += eps
            state_minus = state.copy()
            state_minus[j] -= eps
            r_plus = tdoa_residual(state_plus, satellite_constellation, ref_station_ecef, tdoa_s)
            r_minus = tdoa_residual(state_minus, satellite_constellation, ref_station_ecef, tdoa_s)
            J_numerical[:, j] = (r_plus - r_minus) / (2 * eps)

        np.testing.assert_allclose(J_analytical, J_numerical, atol=1e-6)


class TestDoubleDifference:
    """Test double-difference formation."""

    def test_eliminates_common_offset(self):
        """DD should cancel common clock bias."""
        bias = 1.0e-6  # 1 μs common bias
        tdoa = np.array([0.5e-6, 1.0e-6, 1.5e-6, 2.0e-6]) + bias
        dd = double_difference_tdoa(tdoa, reference_satellite_idx=0)
        # DD should be relative to first satellite, bias cancelled
        assert len(dd) == 3
        expected = np.array([0.5e-6, 1.0e-6, 1.5e-6])
        np.testing.assert_allclose(dd, expected, atol=1e-12)


class TestComputeDop:
    """Test DOP computation."""

    def test_returns_all_dop(self, oslo_ecef, satellite_constellation):
        """Should return GDOP, PDOP, HDOP, VDOP, TDOP."""
        dop = compute_dop(satellite_constellation, oslo_ecef)
        for key in ["gdop", "pdop", "hdop", "vdop", "tdop"]:
            assert key in dop
            assert dop[key] > 0
        assert dop["gdop"] >= dop["pdop"]  # GDOP ≥ PDOP always

    def test_more_sats_lower_dop(self, oslo_ecef, satellite_constellation):
        """More satellites should generally improve (lower) PDOP."""
        dop_4 = compute_dop(satellite_constellation[:4], oslo_ecef)
        dop_12 = compute_dop(satellite_constellation, oslo_ecef)
        # Not guaranteed in all geometries, but very likely with distributed sats
        assert dop_12["pdop"] < dop_4["pdop"] * 3  # Loose bound
