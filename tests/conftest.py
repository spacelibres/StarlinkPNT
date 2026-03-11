"""Shared test fixtures."""

import numpy as np
import pytest


# --- Norwegian reference positions ---

@pytest.fixture
def oslo_geodetic():
    """Oslo center: lat, lon, alt."""
    return 59.9139, 10.7522, 50.0


@pytest.fixture
def oslo_ecef(oslo_geodetic):
    from starlink_pnt.core.coordinates import geodetic_to_ecef
    return geodetic_to_ecef(*oslo_geodetic)


@pytest.fixture
def ref_station_geodetic():
    """Reference station south of Oslo."""
    return 59.66, 10.77, 40.0


@pytest.fixture
def ref_station_ecef(ref_station_geodetic):
    from starlink_pnt.core.coordinates import geodetic_to_ecef
    return geodetic_to_ecef(*ref_station_geodetic)


# --- Satellite geometry ---

@pytest.fixture
def overhead_satellite_ecef(oslo_geodetic):
    """Satellite directly overhead Oslo at Starlink altitude."""
    from starlink_pnt.core.coordinates import geodetic_to_ecef
    from starlink_pnt.core import STARLINK_ALTITUDE_M
    lat, lon, _ = oslo_geodetic
    return geodetic_to_ecef(lat, lon, STARLINK_ALTITUDE_M)


@pytest.fixture
def satellite_constellation(oslo_geodetic):
    """12 synthetic satellites distributed around Oslo overhead."""
    from starlink_pnt.core import EARTH_RADIUS_M, STARLINK_ALTITUDE_M
    lat, lon, _ = oslo_geodetic
    rng = np.random.default_rng(42)
    r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M
    sats = []
    for i in range(12):
        theta = 2 * np.pi * i / 12
        phi = rng.uniform(-0.3, 0.3) + np.radians(lat)
        x = r_orbit * np.cos(phi) * np.cos(theta + np.radians(lon))
        y = r_orbit * np.cos(phi) * np.sin(theta + np.radians(lon))
        z = r_orbit * np.sin(phi)
        sats.append([x, y, z])
    return np.array(sats)


@pytest.fixture
def rng():
    """Deterministic RNG."""
    return np.random.default_rng(12345)
