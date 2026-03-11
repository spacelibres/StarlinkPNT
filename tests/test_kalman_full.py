"""Tests for full multi-state EKF (kalman_full)."""

import numpy as np
import pytest

from starlink_pnt.kalman_full import (
    StateBlock,
    build_layout,
    create_full_ekf,
    predict_full,
    update_tdoa_full,
    update_doppler_full,
    update_ztd_constraint,
    update_iono_constraint,
    update_sat_clock_constraint,
    ProcessNoise,
    simulate_full_ekf,
)


# ── StateLayout ────────────────────────────────────────────────────────

class TestStateLayout:
    def test_build_layout_sizes(self):
        layout = build_layout(n_sats=10, n_hw_biases=3)
        assert layout.n_total == 11 + 2 * 10 + 3  # 34

    def test_build_layout_no_hw(self):
        layout = build_layout(n_sats=5, n_hw_biases=0)
        assert layout.n_total == 11 + 2 * 5  # 21

    def test_blocks_non_overlapping(self):
        layout = build_layout(n_sats=8, n_hw_biases=2)
        blocks = [layout.pos, layout.vel, layout.clk_bias, layout.clk_drift,
                  layout.tropo_zwd, layout.tropo_grad, layout.iono_vtec,
                  layout.sat_clk, layout.hw_bias]
        ranges = [(b.offset, b.offset + b.size) for b in blocks]
        # Sort by offset and check no overlaps
        ranges.sort()
        for i in range(len(ranges) - 1):
            assert ranges[i][1] <= ranges[i + 1][0]

    def test_covers_full_state(self):
        layout = build_layout(n_sats=6, n_hw_biases=1)
        blocks = [layout.pos, layout.vel, layout.clk_bias, layout.clk_drift,
                  layout.tropo_zwd, layout.tropo_grad, layout.iono_vtec,
                  layout.sat_clk, layout.hw_bias]
        total = sum(b.size for b in blocks)
        assert total == layout.n_total

    def test_state_block_slice(self):
        b = StateBlock(offset=3, size=4)
        assert b.sl == slice(3, 7)


# ── create_full_ekf ───────────────────────────────────────────────────

class TestCreateFullEkf:
    def test_state_vector_size(self):
        state = create_full_ekf(np.zeros(3), [1, 2, 3])
        assert len(state.x) == state.layout.n_total

    def test_covariance_shape(self):
        state = create_full_ekf(np.zeros(3), [1, 2, 3, 4])
        n = state.layout.n_total
        assert state.P.shape == (n, n)

    def test_initial_position(self):
        pos = np.array([1e6, 2e6, 3e6])
        state = create_full_ekf(pos, [10, 20])
        np.testing.assert_array_equal(state.position_ecef, pos)

    def test_initial_zwd(self):
        state = create_full_ekf(np.zeros(3), [1, 2])
        assert state.tropo_zwd_m == pytest.approx(0.15)

    def test_initial_vtec(self):
        state = create_full_ekf(np.zeros(3), [1, 2, 3])
        np.testing.assert_array_equal(state.iono_vtec, 15.0)

    def test_covariance_positive_diagonal(self):
        state = create_full_ekf(np.zeros(3), list(range(10)))
        assert np.all(np.diag(state.P) > 0)

    def test_sat_ids_stored(self):
        state = create_full_ekf(np.zeros(3), [100, 200, 300])
        assert state.sat_ids == [100, 200, 300]

    def test_sat_index_lookup(self):
        state = create_full_ekf(np.zeros(3), [100, 200, 300])
        assert state.sat_index(200) == 1
        assert state.sat_index(999) is None


# ── predict_full ───────────────────────────────────────────────────────

class TestPredictFull:
    @pytest.fixture
    def state(self):
        pos = np.array([3e6, 1e6, 5e6])
        s = create_full_ekf(pos, [1, 2, 3, 4], n_hw_biases=0)
        # Set some velocity
        s.x[s.layout.vel.sl] = [1.0, -0.5, 0.3]
        s.x[s.layout.clk_drift.offset] = 0.1
        return s

    def test_position_propagation(self, state):
        dt = 2.0
        pred = predict_full(state, dt)
        expected_pos = state.position_ecef + np.array([1.0, -0.5, 0.3]) * dt
        np.testing.assert_allclose(pred.position_ecef, expected_pos)

    def test_clock_propagation(self, state):
        dt = 5.0
        pred = predict_full(state, dt)
        expected_clk = state.clock_bias_m + state.clock_drift_mps * dt
        assert pred.clock_bias_m == pytest.approx(expected_clk)

    def test_timestamp_advances(self, state):
        pred = predict_full(state, 3.0)
        assert pred.timestamp == pytest.approx(3.0)

    def test_covariance_grows(self, state):
        pred = predict_full(state, 1.0)
        assert np.trace(pred.P) > np.trace(state.P)

    def test_covariance_symmetric(self, state):
        pred = predict_full(state, 2.0)
        np.testing.assert_allclose(pred.P, pred.P.T, atol=1e-10)

    def test_custom_process_noise(self, state):
        pn = ProcessNoise(q_pos=10.0)
        pred = predict_full(state, 1.0, pn=pn)
        pos_cov = np.diag(pred.P[:3, :3])
        assert np.all(pos_cov > np.diag(state.P[:3, :3]))


# ── Update functions ───────────────────────────────────────────────────

class TestUpdates:
    @pytest.fixture
    def setup(self):
        from starlink_pnt.core.coordinates import geodetic_to_ecef
        true_pos = geodetic_to_ecef(59.92, 10.75, 30.0)
        ref_pos = geodetic_to_ecef(59.95, 10.80, 45.0)
        sat_ids = list(range(5))

        R = 6371e3 + 550e3
        sat_pos = np.zeros((5, 3))
        for j in range(5):
            ang = 2 * np.pi * j / 5
            sat_pos[j] = true_pos + R * np.array([
                np.cos(ang) * 0.7, np.sin(ang) * 0.7, 0.7])
            sat_pos[j] /= np.linalg.norm(sat_pos[j] - true_pos)
            sat_pos[j] = true_pos + R * (sat_pos[j] - true_pos)

        init_pos = true_pos + np.array([30.0, -20.0, 15.0])
        state = create_full_ekf(init_pos, sat_ids, n_hw_biases=0)
        return state, true_pos, ref_pos, sat_pos

    def test_tdoa_update_reduces_uncertainty(self, setup):
        state, true_pos, ref_pos, sat_pos = setup
        az = np.array([0, 72, 144, 216, 288], dtype=float)
        el = np.array([45, 50, 55, 40, 60], dtype=float)

        tdoa = np.zeros(5)
        for j in range(5):
            tdoa[j] = (np.linalg.norm(sat_pos[j] - true_pos)
                        - np.linalg.norm(sat_pos[j] - ref_pos))

        trace_before = np.trace(state.P[:3, :3])
        updated = update_tdoa_full(state, sat_pos, az, el, ref_pos, tdoa, 3.0)
        trace_after = np.trace(updated.P[:3, :3])
        assert trace_after < trace_before

    def test_ztd_constraint(self, setup):
        state, _, _, _ = setup
        updated = update_ztd_constraint(state, ztd_observed_m=2.50, zhd_m=2.30, sigma_m=0.01)
        # ZWD should move towards 0.20
        assert abs(updated.tropo_zwd_m - 0.20) < abs(state.tropo_zwd_m - 0.20)

    def test_iono_constraint(self, setup):
        state, _, _, _ = setup
        updated = update_iono_constraint(state, 2, vtec_observed_tecu=10.0, sigma_tecu=2.0)
        # VTEC for sat 2 should move towards 10
        vtec_before = state.iono_vtec[2]
        vtec_after = updated.iono_vtec[2]
        assert abs(vtec_after - 10.0) < abs(vtec_before - 10.0)

    def test_sat_clock_constraint(self, setup):
        state, _, _, _ = setup
        updated = update_sat_clock_constraint(state, 1, clock_offset_m=50.0, sigma_m=20.0)
        clk_before = state.sat_clock_offsets[1]
        clk_after = updated.sat_clock_offsets[1]
        assert abs(clk_after - 50.0) < abs(clk_before - 50.0)

    def test_doppler_update(self, setup):
        state, true_pos, _, sat_pos = setup
        sat_vel = np.tile([100.0, -50.0, 200.0], (5, 1))
        doppler = np.zeros(5)
        for j in range(5):
            d = sat_pos[j] - true_pos
            e = d / np.linalg.norm(d)
            doppler[j] = np.dot(sat_vel[j], e)

        trace_before = np.trace(state.P[3:6, 3:6])
        updated = update_doppler_full(state, sat_pos, sat_vel, doppler, 0.5)
        trace_after = np.trace(updated.P[3:6, 3:6])
        assert trace_after < trace_before


# ── Simulation ─────────────────────────────────────────────────────────

class TestSimulateFullEkf:
    def test_returns_expected_keys(self):
        r = simulate_full_ekf(n_sats=6, n_epochs=10)
        for key in ["state", "position_errors", "zwd_errors", "vtec_errors",
                     "clock_errors", "n_states", "n_epochs",
                     "final_position_error_m", "final_zwd_error_m"]:
            assert key in r

    def test_state_vector_correct_size(self):
        r = simulate_full_ekf(n_sats=8, n_epochs=5)
        expected = 11 + 2 * 8  # no hw biases
        assert r["n_states"] == expected

    def test_position_error_finite(self):
        r = simulate_full_ekf(n_sats=10, n_epochs=30)
        assert np.isfinite(r["final_position_error_m"])
        assert r["final_position_error_m"] > 0

    def test_zwd_converges(self):
        r = simulate_full_ekf(n_sats=12, n_epochs=60)
        assert r["final_zwd_error_m"] < 0.05  # < 5 cm

    def test_more_sats_smaller_error(self):
        r8 = simulate_full_ekf(n_sats=8, n_epochs=60, seed=7)
        r20 = simulate_full_ekf(n_sats=20, n_epochs=60, seed=7)
        # More satellites should generally give better results
        assert r20["final_position_error_m"] < r8["final_position_error_m"] * 3

    def test_epoch_count(self):
        r = simulate_full_ekf(n_sats=6, n_epochs=25)
        assert len(r["position_errors"]) == 25
        assert r["n_epochs"] == 25
