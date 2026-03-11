"""Starlink pass prediction: find visible satellites above minimum elevation."""

from datetime import datetime, timedelta, timezone
from dataclasses import dataclass

import numpy as np

from ..core.coordinates import geodetic_to_ecef, elevation_azimuth
from .propagator import create_satellite, propagate
from .tle import parse_tle_file, get_latest_tle, extract_norad_id


@dataclass
class SatellitePass:
    """A single satellite pass over a station."""

    norad_id: int
    name: str
    rise_time: datetime
    peak_time: datetime
    set_time: datetime
    peak_elevation_deg: float
    peak_azimuth_deg: float
    duration_s: float


@dataclass
class VisibleSatellite:
    """Satellite currently visible from a station."""

    norad_id: int
    name: str
    elevation_deg: float
    azimuth_deg: float
    range_m: float
    range_rate_ms: float  # Doppler-relevant: positive = receding
    position_ecef: np.ndarray
    velocity_ecef: np.ndarray


def find_visible_satellites(
    lat_deg: float,
    lon_deg: float,
    alt_m: float = 0.0,
    dt: datetime | None = None,
    min_elevation_deg: float = 10.0,
    tle_path=None,
) -> list[VisibleSatellite]:
    """Find all Starlink satellites visible from a station at a given time."""
    if dt is None:
        dt = datetime.now(timezone.utc)
    if tle_path is None:
        tle_path = get_latest_tle()
        if tle_path is None:
            raise FileNotFoundError("No TLE file found. Run 'slpnt fetch-tle' first.")

    station_ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    entries = parse_tle_file(tle_path)
    visible = []

    for name, line1, line2 in entries:
        try:
            sat = create_satellite(line1, line2)
            pos_ecef, vel_ecef = propagate(sat, dt)
        except (RuntimeError, ValueError):
            continue

        elev, azim = elevation_azimuth(station_ecef, pos_ecef, lat_deg, lon_deg)

        if elev >= min_elevation_deg:
            # Range and range rate
            dx = pos_ecef - station_ecef
            range_m = float(np.linalg.norm(dx))
            unit_vec = dx / range_m
            range_rate = float(np.dot(vel_ecef, unit_vec))  # radial velocity

            visible.append(VisibleSatellite(
                norad_id=extract_norad_id(line1),
                name=name,
                elevation_deg=elev,
                azimuth_deg=azim,
                range_m=range_m,
                range_rate_ms=range_rate,
                position_ecef=pos_ecef,
                velocity_ecef=vel_ecef,
            ))

    visible.sort(key=lambda s: s.elevation_deg, reverse=True)
    return visible


def predict_passes(
    lat_deg: float,
    lon_deg: float,
    alt_m: float = 0.0,
    t_start: datetime | None = None,
    hours: float = 6.0,
    min_elevation_deg: float = 10.0,
    step_s: float = 10.0,
    tle_path=None,
) -> list[SatellitePass]:
    """Predict satellite passes over a station for a time window.

    Uses coarse search (step_s) to find passes, then refines peak.
    """
    if t_start is None:
        t_start = datetime.now(timezone.utc)
    if tle_path is None:
        tle_path = get_latest_tle()
        if tle_path is None:
            raise FileNotFoundError("No TLE file found. Run 'slpnt fetch-tle' first.")

    station_ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    entries = parse_tle_file(tle_path)
    t_end = t_start + timedelta(hours=hours)

    n_steps = int((t_end - t_start).total_seconds() / step_s) + 1
    passes = []

    for name, line1, line2 in entries:
        try:
            sat = create_satellite(line1, line2)
        except ValueError:
            continue

        norad_id = extract_norad_id(line1)
        was_visible = False
        rise_time = None
        peak_elev = 0.0
        peak_azim = 0.0
        peak_time = t_start

        for i in range(n_steps):
            dt = t_start + timedelta(seconds=i * step_s)
            try:
                pos_ecef, _ = propagate(sat, dt)
            except RuntimeError:
                continue

            elev, azim = elevation_azimuth(station_ecef, pos_ecef, lat_deg, lon_deg)

            if elev >= min_elevation_deg:
                if not was_visible:
                    rise_time = dt
                    peak_elev = elev
                    peak_azim = azim
                    peak_time = dt
                    was_visible = True
                elif elev > peak_elev:
                    peak_elev = elev
                    peak_azim = azim
                    peak_time = dt
            else:
                if was_visible and rise_time is not None:
                    set_time = dt
                    duration = (set_time - rise_time).total_seconds()
                    if peak_elev >= min_elevation_deg:
                        passes.append(SatellitePass(
                            norad_id=norad_id,
                            name=name,
                            rise_time=rise_time,
                            peak_time=peak_time,
                            set_time=set_time,
                            peak_elevation_deg=peak_elev,
                            peak_azimuth_deg=peak_azim,
                            duration_s=duration,
                        ))
                    was_visible = False
                    rise_time = None
                    peak_elev = 0.0

    passes.sort(key=lambda p: p.rise_time)
    return passes
