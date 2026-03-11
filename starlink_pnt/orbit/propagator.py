"""SGP4 propagation and satellite position/velocity computation."""

from datetime import datetime, timezone

import numpy as np
from sgp4.api import Satrec, WGS84
from sgp4.api import jday



def create_satellite(line1: str, line2: str) -> Satrec:
    """Create SGP4 satellite object from TLE lines."""
    return Satrec.twoline2rv(line1, line2, WGS84)


def propagate(sat: Satrec, dt: datetime) -> tuple[np.ndarray, np.ndarray]:
    """Propagate satellite to datetime. Returns (position_ecef_m, velocity_ecef_ms)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)

    jd, fr = jday(
        dt_utc.year, dt_utc.month, dt_utc.day,
        dt_utc.hour, dt_utc.minute, dt_utc.second + dt_utc.microsecond / 1e6,
    )

    e, r_teme, v_teme = sat.sgp4(jd, fr)
    if e != 0:
        raise RuntimeError(f"SGP4 propagation error code {e}")

    # TEME → ECEF (simplified: ignoring polar motion, using GMST rotation)
    r_ecef = _teme_to_ecef(np.array(r_teme) * 1000.0, jd + fr)  # km → m
    v_ecef = _teme_to_ecef(np.array(v_teme) * 1000.0, jd + fr)  # km/s → m/s

    return r_ecef, v_ecef


def propagate_range(
    sat: Satrec,
    t_start: datetime,
    t_end: datetime,
    step_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate satellite over time range.

    Returns (times_unix, positions_ecef [N,3], velocities_ecef [N,3]).
    """
    if t_start.tzinfo is None:
        t_start = t_start.replace(tzinfo=timezone.utc)
    if t_end.tzinfo is None:
        t_end = t_end.replace(tzinfo=timezone.utc)

    t0_unix = t_start.timestamp()
    t1_unix = t_end.timestamp()
    n_steps = int((t1_unix - t0_unix) / step_s) + 1

    times = np.linspace(t0_unix, t1_unix, n_steps)
    positions = np.zeros((n_steps, 3))
    velocities = np.zeros((n_steps, 3))

    for i, t_unix in enumerate(times):
        dt = datetime.fromtimestamp(t_unix, tz=timezone.utc)
        positions[i], velocities[i] = propagate(sat, dt)

    return times, positions, velocities


def _gmst(jd_ut1: float) -> float:
    """Greenwich Mean Sidereal Time [rad] from Julian Date."""
    T = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600 + 8640184.812866) * T
        + 0.093104 * T**2
        - 6.2e-6 * T**3
    )
    gmst_rad = (gmst_sec % 86400) / 86400.0 * 2.0 * np.pi
    return gmst_rad


def _teme_to_ecef(vec_teme: np.ndarray, jd_ut1: float) -> np.ndarray:
    """Rotate TEME vector to ECEF using GMST (simplified, no polar motion)."""
    theta = _gmst(jd_ut1)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    R = np.array([
        [cos_t, sin_t, 0],
        [-sin_t, cos_t, 0],
        [0, 0, 1],
    ])
    return R @ vec_teme
