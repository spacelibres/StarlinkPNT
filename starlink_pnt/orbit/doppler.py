"""Doppler prediction model for Starlink signals."""

from datetime import datetime, timedelta, timezone

import numpy as np

from ..core import C, KU_BAND_CENTER_HZ
from ..core.coordinates import geodetic_to_ecef
from .propagator import create_satellite, propagate


def predict_doppler(
    line1: str,
    line2: str,
    lat_deg: float,
    lon_deg: float,
    alt_m: float = 0.0,
    t_start: datetime | None = None,
    duration_s: float = 600.0,
    step_s: float = 0.1,
    freq_hz: float = KU_BAND_CENTER_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict Doppler shift for a Starlink satellite pass.

    Returns:
        times: Unix timestamps [N]
        doppler_hz: Doppler shift [Hz] (negative = approaching) [N]
        range_m: Range to satellite [m] [N]
        range_rate_ms: Range rate [m/s] (positive = receding) [N]
    """
    if t_start is None:
        t_start = datetime.now(timezone.utc)

    sat = create_satellite(line1, line2)
    station_ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m)

    n_steps = int(duration_s / step_s) + 1
    times = np.zeros(n_steps)
    doppler_hz = np.zeros(n_steps)
    range_m = np.zeros(n_steps)
    range_rate_ms = np.zeros(n_steps)

    for i in range(n_steps):
        dt = t_start + timedelta(seconds=i * step_s)
        times[i] = dt.timestamp()

        pos_ecef, vel_ecef = propagate(sat, dt)

        dx = pos_ecef - station_ecef
        r = np.linalg.norm(dx)
        unit_vec = dx / r

        # Range rate (radial velocity): positive = satellite moving away
        rr = float(np.dot(vel_ecef, unit_vec))

        range_m[i] = r
        range_rate_ms[i] = rr
        # Doppler: fd = -f * v_radial / c
        doppler_hz[i] = -freq_hz * rr / C

    return times, doppler_hz, range_m, range_rate_ms


def doppler_to_range_rate(doppler_hz: float, freq_hz: float = KU_BAND_CENTER_HZ) -> float:
    """Convert observed Doppler shift to range rate [m/s]."""
    return -doppler_hz * C / freq_hz


def range_rate_to_doppler(range_rate_ms: float, freq_hz: float = KU_BAND_CENTER_HZ) -> float:
    """Convert range rate [m/s] to Doppler shift [Hz]."""
    return -freq_hz * range_rate_ms / C


def max_doppler_starlink(freq_hz: float = KU_BAND_CENTER_HZ) -> float:
    """Maximum expected Doppler shift from Starlink at zenith pass [Hz].

    At ~7.59 km/s orbital velocity, max radial velocity ≈ ±7.59 km/s at horizon.
    """
    from ..core import STARLINK_VELOCITY_MS
    return freq_hz * STARLINK_VELOCITY_MS / C
