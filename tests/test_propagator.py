"""Tests for orbit/propagator.py — SGP4 propagation."""

import numpy as np
from datetime import datetime, timezone
from starlink_pnt.orbit.propagator import (
    create_satellite,
    propagate,
    propagate_range,
    _gmst,
    _teme_to_ecef,
)

# ISS TLE (well-known, stable for testing)
SAMPLE_L1 = "1 25544U 98067A   24068.54791667  .00016717  00000-0  10270-3 0  9005"
SAMPLE_L2 = "2 25544  51.6400  10.1280 0005820 130.5200 229.6300 15.49560730999990"


class TestCreateSatellite:
    def test_returns_satrec(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        assert sat is not None
        assert hasattr(sat, "sgp4")

    def test_norad_id(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        assert sat.satnum == 25544


class TestPropagate:
    def test_position_shape(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        dt = datetime(2024, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
        pos, vel = propagate(sat, dt)
        assert pos.shape == (3,)
        assert vel.shape == (3,)

    def test_position_near_earth(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        dt = datetime(2024, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
        pos, _ = propagate(sat, dt)
        r = np.linalg.norm(pos)
        # ISS orbit ~ 408 km alt → ~6780 km radius
        assert 6300e3 < r < 7200e3

    def test_velocity_reasonable(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        dt = datetime(2024, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
        _, vel = propagate(sat, dt)
        speed = np.linalg.norm(vel)
        # ISS speed ~ 7.66 km/s
        assert 6000 < speed < 9000

    def test_naive_datetime_treated_as_utc(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        dt = datetime(2024, 3, 8, 12, 0, 0)
        pos, vel = propagate(sat, dt)
        assert np.linalg.norm(pos) > 0


class TestPropagateRange:
    def test_output_shape(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        t0 = datetime(2024, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
        t1 = datetime(2024, 3, 8, 12, 5, 0, tzinfo=timezone.utc)
        times, positions, velocities = propagate_range(sat, t0, t1, step_s=60.0)
        assert len(times) == len(positions) == len(velocities)
        assert positions.shape[1] == 3
        assert len(times) >= 5

    def test_positions_vary(self):
        sat = create_satellite(SAMPLE_L1, SAMPLE_L2)
        t0 = datetime(2024, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
        t1 = datetime(2024, 3, 8, 12, 5, 0, tzinfo=timezone.utc)
        _, positions, _ = propagate_range(sat, t0, t1, step_s=60.0)
        # Satellite moves → positions differ
        assert np.linalg.norm(positions[-1] - positions[0]) > 1000


class TestGMST:
    def test_j2000_gmst(self):
        # At J2000.0 epoch, GMST ≈ 4.894961... rad (known value)
        gmst = _gmst(2451545.0)
        assert 4.0 < gmst < 6.0

    def test_gmst_range(self):
        gmst = _gmst(2460000.0)
        assert 0.0 <= gmst < 2 * np.pi


class TestTEMEtoECEF:
    def test_preserves_magnitude(self):
        vec = np.array([7000e3, 0.0, 0.0])
        result = _teme_to_ecef(vec, 2451545.0)
        assert abs(np.linalg.norm(result) - np.linalg.norm(vec)) < 0.01

    def test_z_unchanged(self):
        vec = np.array([0.0, 0.0, 5000e3])
        result = _teme_to_ecef(vec, 2451545.0)
        assert abs(result[2] - 5000e3) < 0.01
