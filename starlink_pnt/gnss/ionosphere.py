"""Ionosphere model: IGS GIM (Global Ionosphere Maps) IONEX parser.

Provides vertical TEC (vTEC) from IGS rapid/final products and converts
to ionospheric delay at Starlink Ku-band frequencies.

Key equations:
  - Ionospheric delay: Δρ_iono = 40.3 × TEC / f²   [m]
  - At L1 (1.575 GHz):  1 TECU → 0.162 m
  - At Ku (11.325 GHz): 1 TECU → 0.000314 m  (negligible for code, matters for phase)
  - Obliquity factor: M(z) = 1/cos(z') where z' is at IPP (~450 km)

Data sources:
  - IGS rapid GIM: ftp://cddis.gsfc.nasa.gov/gnss/products/ionex/
  - CODE GIM: ftp://ftp.aiub.unibe.ch/CODE/
  - Jason GIM (ESA): via HTTP
"""

import logging
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests

from ..core import C, DATA_DIR

logger = logging.getLogger(__name__)

# IONEX grid typically: lat 87.5 to -87.5 (step 2.5°), lon -180 to 180 (step 5°)

IONEX_BASE_URL = "https://cddis.nasa.gov/archive/gnss/products/ionex"
CODE_IONEX_URL = "https://ftp.aiub.unibe.ch/CODE"
IONEX_DIR = DATA_DIR / "ionex"

# Physical constant for ionospheric delay
K_IONO = 40.3  # m³/s² (TEC constant: delay = K × TEC / f²)
IPP_HEIGHT_KM = 450.0  # Ionospheric Pierce Point shell height


@dataclass
class IonexMap:
    """Single epoch TEC map from IONEX file."""
    epoch: datetime
    lat_grid: np.ndarray      # (n_lat,) typically 87.5 to -87.5
    lon_grid: np.ndarray      # (n_lon,) typically -180 to 180
    tec: np.ndarray           # (n_lat, n_lon) vertical TEC [TECU]
    rms: np.ndarray | None    # (n_lat, n_lon) RMS if available


@dataclass
class IonexProduct:
    """Parsed IONEX file containing multiple epoch TEC maps."""
    maps: list[IonexMap] = field(default_factory=list)
    epoch_of_first_map: datetime | None = None
    epoch_of_last_map: datetime | None = None
    interval_s: float = 7200.0  # typically 2h
    description: str = ""
    mapping_function: str = ""
    elevation_cutoff: float = 0.0
    base_radius_km: float = 6371.0
    map_dimension: int = 2

    @property
    def n_maps(self) -> int:
        return len(self.maps)


def fetch_ionex(date: datetime | None = None, source: str = "code",
                output_dir: Path | None = None) -> Path | None:
    """Download IGS/CODE IONEX file for a given date.

    Args:
        date: Target date (default: yesterday for rapid availability).
        source: 'igs' or 'code'.
        output_dir: Output directory.

    Returns:
        Path to downloaded file or None.
    """
    if date is None:
        date = datetime.now(timezone.utc) - timedelta(days=1)

    out_dir = output_dir or IONEX_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    doy = date.timetuple().tm_yday
    year = date.year
    yy = year % 100

    if source == "code":
        # CODE rapid: CODGddd0.yyI  or  CODGddd0.yyI.Z
        filename = f"CODG{doy:03d}0.{yy:02d}I"
        url = f"{CODE_IONEX_URL}/{filename}.Z"
    else:
        # IGS final: igsg{ddd}0.{yy}i
        filename = f"igsg{doy:03d}0.{yy:02d}i"
        url = f"{IONEX_BASE_URL}/{year}/{doy:03d}/{filename}.Z"

    filepath = out_dir / filename

    if filepath.exists():
        logger.info(f"IONEX file already cached: {filepath}")
        return filepath

    try:
        logger.info(f"Downloading IONEX: {url}")
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200:
            # Try decompressing Unix .Z format
            try:
                import unlzw3
                data = unlzw3.unlzw(resp.content)
                filepath.write_bytes(data)
            except ImportError:
                # Save compressed, or try without .Z
                url_uncompressed = url[:-2]
                resp2 = requests.get(url_uncompressed, timeout=60)
                if resp2.status_code == 200:
                    filepath.write_text(resp2.text, encoding="utf-8")
                else:
                    filepath.write_bytes(resp.content)
            logger.info(f"Saved: {filepath}")
            return filepath
        else:
            logger.warning(f"IONEX download failed: HTTP {resp.status_code}")
            return None
    except Exception as e:
        logger.error(f"IONEX download error: {e}")
        return None


def parse_ionex(filepath: Path) -> IonexProduct:
    """Parse IONEX file into TEC maps.

    IONEX format: fixed-width text with header, then epoch blocks.
    Each epoch has lat-banded rows of TEC values (0.1 TECU units).
    """
    product = IonexProduct()
    current_map = None
    in_tec_map = False
    in_rms_map = False
    tec_rows = []
    lat_values = []
    lon_start = lon_end = lon_step = 0.0
    lat_start = lat_end = lat_step = 0.0
    exponent = -1  # IONEX stores TEC × 10^exponent

    text = filepath.read_text(encoding="utf-8", errors="replace")

    for line in text.splitlines():
        label = line[60:].strip() if len(line) > 60 else ""

        # Header parsing
        if label == "EPOCH OF FIRST MAP":
            parts = line[:60].split()
            if len(parts) >= 6:
                product.epoch_of_first_map = datetime(
                    int(parts[0]), int(parts[1]), int(parts[2]),
                    int(parts[3]), int(parts[4]), int(parts[5]),
                    tzinfo=timezone.utc,
                )
        elif label == "EPOCH OF LAST MAP":
            parts = line[:60].split()
            if len(parts) >= 6:
                product.epoch_of_last_map = datetime(
                    int(parts[0]), int(parts[1]), int(parts[2]),
                    int(parts[3]), int(parts[4]), int(parts[5]),
                    tzinfo=timezone.utc,
                )
        elif label == "INTERVAL":
            product.interval_s = float(line[:60].strip())
        elif label == "EXPONENT":
            exponent = int(line[:60].strip())
        elif label == "DESCRIPTION":
            product.description += line[:60].strip() + " "
        elif "HGT1 / HGT2 / DHGT" in label:
            pass  # single-layer height info
        elif "LAT1 / LAT2 / DLAT" in label:
            parts = line[:60].split()
            if len(parts) >= 3:
                lat_start, lat_end, lat_step = float(parts[0]), float(parts[1]), float(parts[2])
        elif "LON1 / LON2 / DLON" in label:
            parts = line[:60].split()
            if len(parts) >= 3:
                lon_start, lon_end, lon_step = float(parts[0]), float(parts[1]), float(parts[2])

        # Map parsing
        elif label == "START OF TEC MAP":
            in_tec_map = True
            in_rms_map = False
            tec_rows = []
            lat_values = []
        elif label == "END OF TEC MAP":
            in_tec_map = False
            if current_map is not None and tec_rows:
                current_map.tec = np.array(tec_rows) * (10.0 ** exponent)
                current_map.lat_grid = np.array(lat_values)
                if lon_step != 0:
                    current_map.lon_grid = np.arange(lon_start, lon_end + lon_step / 2, lon_step)
                product.maps.append(current_map)
            current_map = None
        elif label == "START OF RMS MAP":
            in_rms_map = True
            in_tec_map = False
        elif label == "END OF RMS MAP":
            in_rms_map = False

        elif in_tec_map:
            if "EPOCH OF CURRENT MAP" in label:
                parts = line[:60].split()
                if len(parts) >= 6:
                    epoch = datetime(
                        int(parts[0]), int(parts[1]), int(parts[2]),
                        int(parts[3]), int(parts[4]), int(parts[5]),
                        tzinfo=timezone.utc,
                    )
                    current_map = IonexMap(
                        epoch=epoch,
                        lat_grid=np.array([]),
                        lon_grid=np.array([]),
                        tec=np.array([]),
                        rms=None,
                    )
            elif line.strip().startswith("LAT/LON1/LON2/DLON/H"):
                # This is a latitude header row
                pass
            elif len(line) >= 8 and ("LAT" in line[:10] or _is_lat_header(line)):
                # Latitude band header: "   87.5-180.0 180.0   5.0 450.0"
                parts = line.split()
                if parts:
                    try:
                        lat_val = float(parts[0])
                        lat_values.append(lat_val)
                        tec_rows.append([])  # Start new row
                    except ValueError:
                        pass
            else:
                # Data row with TEC values (space-separated integers)
                try:
                    values = [int(v) for v in line.split()]
                    if values and tec_rows:
                        tec_rows[-1].extend(values)
                except ValueError:
                    pass

    # Clean up: ensure all rows have same length
    if product.maps:
        for m in product.maps:
            if m.tec.ndim == 1:
                # Need to reshape
                n_lon = len(m.lon_grid) if len(m.lon_grid) > 0 else 73
                n_lat = len(m.lat_grid) if len(m.lat_grid) > 0 else 71
                if len(m.tec) == n_lat * n_lon:
                    m.tec = m.tec.reshape(n_lat, n_lon)

    return product


def _is_lat_header(line: str) -> bool:
    """Check if a line is a latitude band header in IONEX."""
    parts = line.split()
    if len(parts) >= 4:
        try:
            lat = float(parts[0])
            return -90 <= lat <= 90
        except ValueError:
            return False
    return False


def interpolate_tec(product: IonexProduct, lat_deg: float, lon_deg: float,
                    target_time: datetime) -> float:
    """Interpolate vertical TEC at a given position and time.

    Uses bilinear spatial interpolation + linear temporal interpolation
    between the two nearest epoch maps.

    Args:
        product: Parsed IONEX product.
        lat_deg: Latitude [deg].
        lon_deg: Longitude [deg].
        target_time: Target UTC time.

    Returns:
        Vertical TEC [TECU].
    """
    if not product.maps:
        return 0.0

    # Find bracketing epochs
    epochs = [m.epoch for m in product.maps]
    target_ts = target_time.timestamp()
    epoch_ts = [e.timestamp() for e in epochs]

    # Find nearest two
    idx = np.searchsorted(epoch_ts, target_ts)
    if idx == 0:
        return _spatial_interp(product.maps[0], lat_deg, lon_deg)
    elif idx >= len(epochs):
        return _spatial_interp(product.maps[-1], lat_deg, lon_deg)
    else:
        # Linear interpolation in time
        t0 = epoch_ts[idx - 1]
        t1 = epoch_ts[idx]
        w = (target_ts - t0) / (t1 - t0) if t1 != t0 else 0.5
        tec0 = _spatial_interp(product.maps[idx - 1], lat_deg, lon_deg)
        tec1 = _spatial_interp(product.maps[idx], lat_deg, lon_deg)
        return tec0 * (1 - w) + tec1 * w


def _spatial_interp(ionex_map: IonexMap, lat_deg: float, lon_deg: float) -> float:
    """Bilinear spatial interpolation on a TEC map."""
    if ionex_map.tec.size == 0:
        return 0.0

    lat_grid = ionex_map.lat_grid
    lon_grid = ionex_map.lon_grid

    # Clamp to grid bounds
    lat_deg = np.clip(lat_deg, lat_grid.min(), lat_grid.max())
    lon_deg = np.clip(lon_deg, lon_grid.min(), lon_grid.max())

    # Find indices (lat_grid might be decreasing)
    if lat_grid[0] > lat_grid[-1]:
        # Decreasing lat (87.5 → -87.5)
        ilat = np.searchsorted(-lat_grid, -lat_deg) - 1
    else:
        ilat = np.searchsorted(lat_grid, lat_deg) - 1
    ilon = np.searchsorted(lon_grid, lon_deg) - 1

    ilat = np.clip(ilat, 0, len(lat_grid) - 2)
    ilon = np.clip(ilon, 0, len(lon_grid) - 2)

    # Bilinear weights
    lat0, lat1 = lat_grid[ilat], lat_grid[ilat + 1]
    lon0, lon1 = lon_grid[ilon], lon_grid[ilon + 1]

    dlat = lat1 - lat0
    dlon = lon1 - lon0
    wlat = (lat_deg - lat0) / dlat if abs(dlat) > 1e-10 else 0.5
    wlon = (lon_deg - lon0) / dlon if abs(dlon) > 1e-10 else 0.5

    # Handle potential shape mismatch
    try:
        tec00 = ionex_map.tec[ilat, ilon]
        tec01 = ionex_map.tec[ilat, ilon + 1]
        tec10 = ionex_map.tec[ilat + 1, ilon]
        tec11 = ionex_map.tec[ilat + 1, ilon + 1]
    except (IndexError, ValueError):
        return 0.0

    tec = (tec00 * (1 - wlat) * (1 - wlon)
           + tec01 * (1 - wlat) * wlon
           + tec10 * wlat * (1 - wlon)
           + tec11 * wlat * wlon)

    return max(float(tec), 0.0)


def iono_delay_m(tec_tecu: float, freq_hz: float) -> float:
    """Compute ionospheric delay from vertical TEC.

    delay = 40.3 × VTEC / f²  [m]

    Args:
        tec_tecu: Vertical TEC [TECU] (1 TECU = 10¹⁶ el/m²).
        freq_hz: Signal frequency [Hz].

    Returns:
        Ionospheric delay [m] (positive = signal delayed).
    """
    tec_el_m2 = tec_tecu * 1e16
    return K_IONO * tec_el_m2 / freq_hz**2


def obliquity_factor(elevation_deg: float, ipp_height_km: float = IPP_HEIGHT_KM,
                     earth_radius_km: float = 6371.0) -> float:
    """Compute ionospheric obliquity (mapping) factor.

    Converts vertical TEC to slant TEC:
        STEC = M(z) × VTEC

    Uses single-layer model at IPP height:
        M = 1 / sqrt(1 - (R·cos(e) / (R + h))²)

    Args:
        elevation_deg: Satellite elevation angle [deg].
        ipp_height_km: IPP shell height [km].
        earth_radius_km: Earth radius [km].

    Returns:
        Obliquity factor M ≥ 1.0.
    """
    elev_rad = np.radians(elevation_deg)
    sin_z_prime = earth_radius_km * np.cos(elev_rad) / (earth_radius_km + ipp_height_km)
    sin_z_prime = min(sin_z_prime, 0.9999)  # Clamp for very low elevations
    return 1.0 / np.sqrt(1.0 - sin_z_prime**2)


def slant_iono_delay_m(tec_tecu: float, elevation_deg: float,
                       freq_hz: float) -> float:
    """Compute slant ionospheric delay.

    Args:
        tec_tecu: Vertical TEC [TECU].
        elevation_deg: Satellite elevation [deg].
        freq_hz: Signal frequency [Hz].

    Returns:
        Slant ionospheric delay [m].
    """
    vtec_delay = iono_delay_m(tec_tecu, freq_hz)
    M = obliquity_factor(elevation_deg)
    return vtec_delay * M


def iono_delay_difference(tec_tecu: float, elevation_deg: float,
                          freq1_hz: float, freq2_hz: float) -> float:
    """Ionospheric delay difference between two frequencies.

    Useful for dual-frequency ionosphere estimation.

    Returns:
        Delay_f1 - Delay_f2 [m].
    """
    d1 = slant_iono_delay_m(tec_tecu, elevation_deg, freq1_hz)
    d2 = slant_iono_delay_m(tec_tecu, elevation_deg, freq2_hz)
    return d1 - d2


# Typical values for reference
def typical_ku_iono_delay(tec_tecu: float = 20.0, elevation_deg: float = 30.0) -> dict:
    """Compute typical ionospheric delay at Ku-band for reference.

    Args:
        tec_tecu: Typical daytime mid-latitude TEC [TECU].
        elevation_deg: Elevation angle [deg].

    Returns:
        Dict with delays at various frequencies.
    """
    from ..core import KU_BAND_CENTER_HZ

    l1_freq = 1575.42e6  # GPS L1
    ku_freq = KU_BAND_CENTER_HZ

    M = obliquity_factor(elevation_deg)
    vtec_l1 = iono_delay_m(tec_tecu, l1_freq)
    vtec_ku = iono_delay_m(tec_tecu, ku_freq)

    return {
        "vtec_tecu": tec_tecu,
        "elevation_deg": elevation_deg,
        "obliquity_factor": M,
        "l1_vertical_m": vtec_l1,
        "l1_slant_m": vtec_l1 * M,
        "ku_vertical_m": vtec_ku,
        "ku_slant_m": vtec_ku * M,
        "ku_phase_cycles": vtec_ku * M / (C / ku_freq),
    }
