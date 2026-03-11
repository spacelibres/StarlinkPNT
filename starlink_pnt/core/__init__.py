"""Physical constants and system configuration."""

import math
from dataclasses import dataclass, field
from pathlib import Path

# --- Physical constants ---
C = 299_792_458.0  # Speed of light [m/s]
EARTH_RADIUS_M = 6_371_000.0  # Mean Earth radius [m]
EARTH_MU = 3.986004418e14  # Earth gravitational parameter [m³/s²]
EARTH_J2 = 1.08263e-3  # Earth J2 oblateness coefficient
EARTH_ROTATION_RATE = 7.2921159e-5  # Earth rotation rate [rad/s]

# --- Starlink constellation ---
STARLINK_ALTITUDE_M = 550_000.0  # Nominal orbit altitude [m]
STARLINK_ORBIT_RADIUS_M = EARTH_RADIUS_M + STARLINK_ALTITUDE_M
STARLINK_ORBITAL_PERIOD_S = 2 * math.pi * math.sqrt(STARLINK_ORBIT_RADIUS_M**3 / EARTH_MU)
STARLINK_VELOCITY_MS = math.sqrt(EARTH_MU / STARLINK_ORBIT_RADIUS_M)  # ~7.59 km/s

# --- RF parameters ---
KU_BAND_MIN_HZ = 10.7e9  # Ku-band downlink minimum [Hz]
KU_BAND_MAX_HZ = 12.75e9  # Ku-band downlink maximum [Hz]
KU_BAND_CENTER_HZ = 11.7e9  # Typical center frequency [Hz]
KU_WAVELENGTH_M = C / KU_BAND_CENTER_HZ  # ~2.56 cm

# LNB parameters (Universal Ku-band LNB)
LNB_LO_LOW_HZ = 9.75e9  # Local oscillator for low band
LNB_LO_HIGH_HZ = 10.6e9  # Local oscillator for high band
LNB_IF_MIN_HZ = 950e6  # IF output minimum
LNB_IF_MAX_HZ = 2150e6  # IF output maximum

# --- USRP B210 parameters ---
USRP_B210_BW_HZ = 56e6  # Max instantaneous bandwidth
USRP_B210_SAMPLE_RATE = 61.44e6  # Max sample rate [S/s]
USRP_B210_FREQ_MIN_HZ = 70e6
USRP_B210_FREQ_MAX_HZ = 6e9

# --- TLE sources ---
TLE_CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle"
TLE_SPACETRACK_URL = "https://www.space-track.org"

# --- Paths ---
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TLE_DIR = DATA_DIR / "tle"
IQ_DIR = DATA_DIR / "iq"
RESULTS_DIR = DATA_DIR / "results"


@dataclass
class StationConfig:
    """Reference station configuration."""

    name: str
    lat_deg: float  # WGS84 latitude [deg]
    lon_deg: float  # WGS84 longitude [deg]
    alt_m: float = 0.0  # Height above ellipsoid [m]
    has_gpsdo: bool = True
    has_rtk: bool = True
    usrp_center_freq_hz: float = 1.55e9  # IF center after LNB
    usrp_sample_rate: float = 56e6  # [S/s]
    usrp_gain_db: float = 40.0


@dataclass
class SystemConfig:
    """Overall system configuration."""

    stations: list[StationConfig] = field(default_factory=list)
    min_elevation_deg: float = 10.0  # Minimum satellite elevation for observation
    tdoa_correlation_window_s: float = 0.001  # 1 ms cross-correlation window
    doppler_integration_s: float = 1.0  # Doppler measurement interval
    tle_max_age_hours: float = 24.0  # Maximum TLE age before re-fetch
