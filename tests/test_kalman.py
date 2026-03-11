"""Tests for Extended Kalman Filter."""

import numpy as np
from starlink_pnt.kalman import (
    create_ekf,
    predict,
    update_tdoa,
    update_doppler,
    run_ekf_simulation,
)
from starlink_pnt.tdoa.correlator import simulate_tdoa
from starlink_pnt.core import C


class TestCreateEkf:
    """Test EKF initialization."""

    def test_state_shape(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        assert state.x.shape == (7,)
        assert state.P.shape == (7, 7)

    def test_initial_position(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        np.testing.assert_array_equal(state.position_ecef, oslo_ecef)

    def test_initial_velocity_zero(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        np.testing.assert_array_equal(state.velocity_ecef, np.zeros(3))

    def test_initial_clock_zero(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        assert state.clock_bias_m == 0.0

    def test_covariance_symmetric(self, oslo_ecef):
        state = create_ekf(oslo_ecef, position_sigma_m=50.0)
        np.testing.assert_array_equal(state.P, state.P.T)

    def test_covariance_positive_definite(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        eigenvalues = np.linalg.eigvalsh(state.P)
        assert np.all(eigenvalues > 0)


class TestPredict:
    """Test EKF prediction step."""

    def test_position_propagates_with_velocity(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        state.x[3:6] = [1.0, 2.0, 3.0]  # Set velocity
        predicted = predict(state, dt_s=1.0)
        expected_pos = oslo_ecef + np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(predicted.position_ecef, expected_pos, atol=1e-10)

    def test_covariance_grows(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        predicted = predict(state, dt_s=1.0)
        # Position uncertainty should grow after prediction
        assert np.trace(predicted.P[:3, :3]) > np.trace(state.P[:3, :3])

    def test_timestamp_advances(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        state.timestamp = 100.0
        predicted = predict(state, dt_s=5.0)
        assert predicted.timestamp == 105.0

    def test_covariance_stays_symmetric(self, oslo_ecef):
        state = create_ekf(oslo_ecef)
        for _ in range(100):
            state = predict(state, dt_s=1.0)
        np.testing.assert_allclose(state.P, state.P.T, atol=1e-10)


class TestUpdateTdoa:
    """Test TDOA measurement update."""

    def test_reduces_uncertainty(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Update should reduce position covariance."""
        state = create_ekf(oslo_ecef, position_sigma_m=100.0)
        trace_before = np.trace(state.P[:3, :3])

        tdoa_m = np.array([
            (np.linalg.norm(sat - oslo_ecef) - np.linalg.norm(sat - ref_station_ecef))
            for sat in satellite_constellation
        ])

        updated = update_tdoa(state, satellite_constellation, ref_station_ecef,
                               tdoa_m, measurement_sigma_m=3.0)
        trace_after = np.trace(updated.P[:3, :3])
        assert trace_after < trace_before

    def test_position_improves(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """Update with perfect measurements should pull position toward truth."""
        offset_pos = oslo_ecef + np.array([50, 30, -20.0])
        state = create_ekf(offset_pos, position_sigma_m=100.0)

        tdoa_m = np.array([
            (np.linalg.norm(sat - oslo_ecef) - np.linalg.norm(sat - ref_station_ecef))
            for sat in satellite_constellation
        ])

        updated = update_tdoa(state, satellite_constellation, ref_station_ecef,
                               tdoa_m, measurement_sigma_m=1.0)
        error_before = np.linalg.norm(offset_pos - oslo_ecef)
        error_after = np.linalg.norm(updated.position_ecef - oslo_ecef)
        assert error_after < error_before

    def test_n_updates_increments(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        state = create_ekf(oslo_ecef)
        tdoa_m = np.zeros(len(satellite_constellation))
        updated = update_tdoa(state, satellite_constellation, ref_station_ecef,
                               tdoa_m, measurement_sigma_m=3.0)
        assert updated.n_updates == 1

    def test_innovation_stored(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        state = create_ekf(oslo_ecef)
        tdoa_m = np.zeros(len(satellite_constellation))
        updated = update_tdoa(state, satellite_constellation, ref_station_ecef,
                               tdoa_m, measurement_sigma_m=3.0)
        assert len(updated.innovation_history) == 1


class TestUpdateDoppler:
    """Test Doppler measurement update."""

    def test_reduces_velocity_uncertainty(self, oslo_ecef, satellite_constellation):
        state = create_ekf(oslo_ecef, velocity_sigma_ms=10.0)
        trace_before = np.trace(state.P[3:6, 3:6])

        sat_vels = np.random.default_rng(42).standard_normal((12, 3)) * 7500
        doppler_ms = np.zeros(12)  # Zero range-rate → stationary receiver

        updated = update_doppler(state, satellite_constellation, sat_vels,
                                  doppler_ms, measurement_sigma_ms=0.5)
        trace_after = np.trace(updated.P[3:6, 3:6])
        assert trace_after < trace_before


class TestRunEkfSimulation:
    """Test full EKF simulation."""

    def test_convergence(self, oslo_ecef, ref_station_ecef, satellite_constellation):
        """EKF should converge to reasonable accuracy over multiple epochs."""
        n_epochs = 30
        sat_series = [satellite_constellation for _ in range(n_epochs)]
        tdoa_series = []
        for _ in range(n_epochs):
            tdoa_m = np.array([
                simulate_tdoa(oslo_ecef, ref_station_ecef, sat,
                              clock_noise_s=3e-9, measurement_noise_s=0.0) * C
                for sat in satellite_constellation
            ])
            tdoa_series.append(tdoa_m)

        states = run_ekf_simulation(oslo_ecef, ref_station_ecef,
                                     sat_series, tdoa_series,
                                     measurement_sigma_m=3e-9 * C)

        final_error = np.linalg.norm(states[-1].position_ecef - oslo_ecef)
        # With 12 sats, 3 ns noise → should converge to < 5 m
        assert final_error < 5.0, f"Final error {final_error:.2f} m"
        assert states[-1].n_updates == n_epochs
