"""Tests for coordinate transformations."""

import numpy as np
import pytest
from starlink_pnt.core.coordinates import (
    geodetic_to_ecef,
    ecef_to_geodetic,
    ecef_to_enu,
    elevation_azimuth,
    distance,
)


class TestGeodeticToEcef:
    """Test geodetic → ECEF conversion."""

    def test_equator_prime_meridian(self):
        """0°N 0°E should be on +X axis near Earth radius."""
        ecef = geodetic_to_ecef(0.0, 0.0, 0.0)
        assert ecef[0] > 6.3e6  # X ~ Earth radius
        assert abs(ecef[1]) < 1.0  # Y ≈ 0
        assert abs(ecef[2]) < 1.0  # Z ≈ 0

    def test_north_pole(self):
        """90°N should be on +Z axis."""
        ecef = geodetic_to_ecef(90.0, 0.0, 0.0)
        assert abs(ecef[0]) < 1.0
        assert abs(ecef[1]) < 1.0
        assert ecef[2] > 6.3e6  # Z ~ polar radius

    def test_altitude(self):
        """Adding altitude should increase distance from center."""
        ecef_0 = geodetic_to_ecef(59.9, 10.7, 0.0)
        ecef_100 = geodetic_to_ecef(59.9, 10.7, 100.0)
        assert np.linalg.norm(ecef_100) > np.linalg.norm(ecef_0)
        assert abs(np.linalg.norm(ecef_100) - np.linalg.norm(ecef_0) - 100.0) < 1.0

    def test_oslo_approximate(self):
        """Oslo should be in positive X, positive Y, positive Z."""
        ecef = geodetic_to_ecef(59.9139, 10.7522, 0.0)
        assert ecef[0] > 0  # Northern Europe: +X
        assert ecef[1] > 0  # East of prime meridian: +Y
        assert ecef[2] > 0  # North of equator: +Z


class TestEcefToGeodetic:
    """Test ECEF → geodetic conversion."""

    @pytest.mark.parametrize("lat,lon,alt", [
        (0.0, 0.0, 0.0),
        (90.0, 0.0, 0.0),
        (-90.0, 0.0, 0.0),
        (59.9139, 10.7522, 50.0),
        (-33.8688, 151.2093, 100.0),  # Sydney
        (45.0, 180.0, 1000.0),
        (0.0, -90.0, 550000.0),  # Starlink altitude
    ])
    def test_roundtrip(self, lat, lon, alt):
        """geodetic → ECEF → geodetic should be identity."""
        ecef = geodetic_to_ecef(lat, lon, alt)
        lat2, lon2, alt2 = ecef_to_geodetic(ecef[0], ecef[1], ecef[2])
        assert abs(lat2 - lat) < 1e-8, f"lat: {lat2} vs {lat}"
        assert abs(lon2 - lon) < 1e-8, f"lon: {lon2} vs {lon}"
        assert abs(alt2 - alt) < 0.01, f"alt: {alt2} vs {alt}"


class TestEcefToEnu:
    """Test ECEF → ENU conversion."""

    def test_up_is_radial(self):
        """A radial displacement at the equator should map to U."""
        ecef_origin = geodetic_to_ecef(0.0, 0.0, 0.0)
        ecef_up = geodetic_to_ecef(0.0, 0.0, 100.0)
        dx = ecef_up - ecef_origin
        enu = ecef_to_enu(dx, 0.0, 0.0)
        assert abs(enu[0]) < 0.01  # E ≈ 0
        assert abs(enu[1]) < 0.01  # N ≈ 0
        assert abs(enu[2] - 100.0) < 0.1  # U ≈ 100m

    def test_north_at_equator(self):
        """Moving north at equator should give +N component."""
        ecef_a = geodetic_to_ecef(0.0, 0.0, 0.0)
        ecef_b = geodetic_to_ecef(0.001, 0.0, 0.0)  # ~111m north
        dx = ecef_b - ecef_a
        enu = ecef_to_enu(dx, 0.0, 0.0)
        assert enu[1] > 50  # N > 0
        assert abs(enu[0]) < 1.0  # E ≈ 0


class TestElevationAzimuth:
    """Test elevation/azimuth computation."""

    def test_overhead_satellite(self, oslo_ecef, overhead_satellite_ecef, oslo_geodetic):
        """Satellite directly overhead should have elevation ~90°."""
        el, az = elevation_azimuth(oslo_ecef, overhead_satellite_ecef,
                                   oslo_geodetic[0], oslo_geodetic[1])
        assert el > 85.0  # Nearly overhead

    def test_below_horizon(self, oslo_ecef, oslo_geodetic):
        """Satellite on opposite side of Earth."""
        anti_ecef = geodetic_to_ecef(-oslo_geodetic[0], oslo_geodetic[1] + 180.0, 550e3)
        el, _ = elevation_azimuth(oslo_ecef, anti_ecef,
                                  oslo_geodetic[0], oslo_geodetic[1])
        assert el < 0.0


class TestDistance:
    """Test Euclidean distance."""

    def test_zero(self):
        assert distance(np.array([0, 0, 0.0]), np.array([0, 0, 0.0])) == 0.0

    def test_unit(self):
        assert abs(distance(np.array([0, 0, 0.0]), np.array([1, 0, 0.0])) - 1.0) < 1e-12

    def test_3d(self):
        assert abs(distance(np.array([1, 2, 3.0]), np.array([4, 6, 3.0])) - 5.0) < 1e-12
