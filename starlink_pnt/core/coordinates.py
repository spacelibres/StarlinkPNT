"""Coordinate transformations: geodetic ↔ ECEF ↔ ENU."""

import math
import numpy as np


# WGS84 parameters
WGS84_A = 6_378_137.0  # Semi-major axis [m]
WGS84_F = 1 / 298.257223563  # Flattening
WGS84_E2 = 2 * WGS84_F - WGS84_F**2  # First eccentricity squared


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    """Convert geodetic (WGS84) to ECEF coordinates.

    Returns [X, Y, Z] in meters.
    """
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat**2)

    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1 - WGS84_E2) + alt_m) * sin_lat

    return np.array([x, y, z])


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert ECEF to geodetic (WGS84). Returns (lat_deg, lon_deg, alt_m)."""
    lon = math.atan2(y, x)
    p = math.sqrt(x**2 + y**2)

    # Iterative solution (Bowring)
    lat = math.atan2(z, p * (1 - WGS84_E2))
    for _ in range(10):
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat**2)
        lat_new = math.atan2(z + WGS84_E2 * N * sin_lat, p)
        if abs(lat_new - lat) < 1e-12:
            break
        lat = lat_new

    sin_lat = math.sin(lat)
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat**2)
    alt = p / math.cos(lat) - N if abs(math.cos(lat)) > 1e-10 else abs(z) - N * (1 - WGS84_E2)

    return math.degrees(lat), math.degrees(lon), alt


def ecef_to_enu(
    dx: np.ndarray, ref_lat_deg: float, ref_lon_deg: float
) -> np.ndarray:
    """Convert ECEF difference vector to ENU at reference point."""
    lat = math.radians(ref_lat_deg)
    lon = math.radians(ref_lon_deg)

    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    R = np.array([
        [-sin_lon, cos_lon, 0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ])

    return R @ dx


def elevation_azimuth(
    station_ecef: np.ndarray, sat_ecef: np.ndarray, station_lat_deg: float, station_lon_deg: float
) -> tuple[float, float]:
    """Compute elevation and azimuth [deg] from station to satellite."""
    dx = sat_ecef - station_ecef
    enu = ecef_to_enu(dx, station_lat_deg, station_lon_deg)
    e, n, u = enu

    horizontal = math.sqrt(e**2 + n**2)
    elevation = math.degrees(math.atan2(u, horizontal))
    azimuth = math.degrees(math.atan2(e, n)) % 360

    return elevation, azimuth


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 3D points."""
    return float(np.linalg.norm(a - b))
