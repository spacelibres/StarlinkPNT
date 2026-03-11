"""Kartverket SATREF RINEX data + IGS troposphere products.

SATREF (SATellitt REFeranseramme):
  - Post-processing RINEX data from Norwegian CORS stations
  - RINEX 3.x, 30s/1s sampling
  - FTP: ftp.statkart.no or https://nedlasting.kartverket.no

IGS Troposphere Products:
  - ZTD (Zenith Total Delay) from global stations, 5-min resolution
  - Available from: https://cddis.nasa.gov/archive/gnss/products/troposphere/
  - Also via EUREF: https://epncb.oma.be/ftp/station/coord/

For our Starlink PNT system:
  - ZTD gives wet+dry tropospheric delay at each station
  - Critical for correcting Ku-band signal propagation delay
  - Mapping function (e.g., VMF3) converts ZTD to slant delay
"""

import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests
import numpy as np

from ..core import DATA_DIR

logger = logging.getLogger(__name__)

TROPO_DIR = DATA_DIR / "tropo"

# Norwegian IGS/EUREF stations with troposphere products
NORWEGIAN_IGS_STATIONS = {
    "OSLS": {"lat": 59.9209, "lon": 10.7862, "name": "Oslo (Solemskogen)"},
    "TRDS": {"lat": 63.3714, "lon": 10.1935, "name": "Trondheim"},
    "TROM": {"lat": 69.6634, "lon": 18.9398, "name": "Tromsø"},
    "NYAL": {"lat": 78.9298, "lon": 11.8654, "name": "Ny-Ålesund (Svalbard)"},
    "HONS": {"lat": 70.9773, "lon": 25.9649, "name": "Honningsvåg"},
    "VARS": {"lat": 70.3364, "lon": 31.0311, "name": "Vardø"},
}

# IGS ZTD product URL templates
IGS_ZTD_URL = "https://cddis.nasa.gov/archive/gnss/products/troposphere/zpd/{year}/{doy}/"
EUREF_ZTD_URL = "https://epncb.oma.be/ftp/station/tropo/{year}/{doy}/"


def fetch_igs_ztd(
    station: str = "OSLS",
    date: datetime | None = None,
    output_dir: Path | None = None,
) -> Path | None:
    """Download IGS ZTD file for a station.

    Args:
        station: 4-char station code (e.g., OSLS, TRDS, TROM).
        date: Date to fetch. None = yesterday (latest available).
        output_dir: Output directory.

    Returns:
        Path to downloaded .zpd file, or None on failure.
    """
    output_dir = output_dir or TROPO_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if date is None:
        date = datetime.now(timezone.utc) - timedelta(days=1)

    year = date.strftime("%Y")
    doy = date.strftime("%j")
    station_lower = station.lower()

    # Try IGS product first
    filename = f"{station_lower}{doy}0.{year[-2:]}zpd"
    url = f"{IGS_ZTD_URL.format(year=year, doy=doy)}{filename}.gz"

    filepath = output_dir / filename

    try:
        logger.info(f"Fetching ZTD for {station} from IGS ({date.date()})...")
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            import gzip
            data = gzip.decompress(resp.content)
            filepath.write_bytes(data)
            logger.info(f"Saved ZTD to {filepath}")
            return filepath
    except Exception as e:
        logger.debug(f"IGS download failed: {e}")

    # Fallback: try EUREF
    url_euref = f"{EUREF_ZTD_URL.format(year=year, doy=doy)}{filename}.gz"
    try:
        logger.info(f"Trying EUREF for {station}...")
        resp = requests.get(url_euref, timeout=30)
        if resp.status_code == 200:
            import gzip
            data = gzip.decompress(resp.content)
            filepath.write_bytes(data)
            logger.info(f"Saved ZTD to {filepath}")
            return filepath
    except Exception as e:
        logger.debug(f"EUREF download failed: {e}")

    logger.warning(f"Could not download ZTD for {station} on {date.date()}")
    return None


def parse_ztd_file(filepath: Path) -> list[dict]:
    """Parse IGS ZTD (.zpd) file.

    Returns list of dicts with: epoch, ztd_m, sigma_m, zhd_m, zwd_m
    """
    records = []
    text = filepath.read_text(encoding="utf-8", errors="replace")

    in_data = False
    for line in text.splitlines():
        if line.startswith("+TROP/SOLUTION"):
            in_data = True
            continue
        if line.startswith("-TROP/SOLUTION"):
            break
        if not in_data or line.startswith("*"):
            continue

        # Format: SITE EPOCH(YY:DOY:SOD) TROTOT STDDEV [TGNTOT STDDEV TGETOT STDDEV]
        parts = line.split()
        if len(parts) >= 4:
            try:
                station = parts[0]
                epoch_parts = parts[1].split(":")
                yy = int(epoch_parts[0])
                year = yy + 2000 if yy < 80 else yy + 1900
                doy = int(epoch_parts[1])
                sod = int(epoch_parts[2])

                epoch = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
                    days=doy - 1, seconds=sod
                )

                ztd_mm = float(parts[2])
                sigma_mm = float(parts[3])

                records.append({
                    "station": station,
                    "epoch": epoch,
                    "ztd_m": ztd_mm / 1000.0,
                    "sigma_m": sigma_mm / 1000.0,
                })
            except (ValueError, IndexError):
                continue

    return records


def interpolate_ztd(
    records: list[dict], target_time: datetime
) -> tuple[float, float]:
    """Interpolate ZTD value at target time from parsed records.

    Returns:
        (ztd_m, sigma_m): Interpolated ZTD and uncertainty [m].
    """
    if not records:
        raise ValueError("No ZTD records to interpolate")

    epochs = np.array([(r["epoch"] - datetime(2000, 1, 1, tzinfo=timezone.utc)).total_seconds()
                        for r in records])
    ztds = np.array([r["ztd_m"] for r in records])
    sigmas = np.array([r["sigma_m"] for r in records])

    target_s = (target_time - datetime(2000, 1, 1, tzinfo=timezone.utc)).total_seconds()

    ztd_interp = float(np.interp(target_s, epochs, ztds))
    sigma_interp = float(np.interp(target_s, epochs, sigmas))

    return ztd_interp, sigma_interp


# ---------------------------------------------------------------------------
# Troposphere mapping functions
# ---------------------------------------------------------------------------


def niell_dry_mapping(elevation_deg: float, lat_deg: float, doy: int) -> float:
    """Niell (1996) dry/hydrostatic mapping function.

    Maps zenith delay to slant delay at given elevation.

    Returns:
        m_h: Hydrostatic mapping factor (multiply by ZHD to get slant).
    """
    elev_rad = np.radians(max(elevation_deg, 3.0))
    lat_rad = np.radians(abs(lat_deg))

    # Niell coefficients (simplified — average latitude)
    a = 1.2769934e-3
    b = 2.9153695e-3
    c = 62.610505e-3

    # Marini continued fraction
    sin_e = np.sin(elev_rad)
    m = (1 + a / (1 + b / (1 + c))) / (sin_e + a / (sin_e + b / (sin_e + c)))

    return float(m)


def niell_wet_mapping(elevation_deg: float, lat_deg: float) -> float:
    """Niell (1996) wet mapping function.

    Returns:
        m_w: Wet mapping factor (multiply by ZWD to get slant wet delay).
    """
    elev_rad = np.radians(max(elevation_deg, 3.0))

    # Wet mapping coefficients (average latitude)
    a = 5.8021897e-4
    b = 1.4275268e-3
    c = 4.3472961e-2

    sin_e = np.sin(elev_rad)
    m = (1 + a / (1 + b / (1 + c))) / (sin_e + a / (sin_e + b / (sin_e + c)))

    return float(m)


def compute_slant_delay(
    ztd_m: float,
    elevation_deg: float,
    lat_deg: float,
    doy: int = 1,
    zhd_fraction: float = 0.9,
) -> float:
    """Compute slant tropospheric delay from ZTD.

    Args:
        ztd_m: Zenith total delay [m].
        elevation_deg: Satellite elevation [deg].
        lat_deg: Station latitude [deg].
        doy: Day of year.
        zhd_fraction: Fraction of ZTD that is hydrostatic (typical 0.85-0.95).

    Returns:
        slant_delay_m: Total slant tropospheric delay [m].
    """
    zhd = ztd_m * zhd_fraction
    zwd = ztd_m * (1 - zhd_fraction)

    m_h = niell_dry_mapping(elevation_deg, lat_deg, doy)
    m_w = niell_wet_mapping(elevation_deg, lat_deg)

    return zhd * m_h + zwd * m_w


def scale_ztd_gnss_to_ku(ztd_gnss_m: float) -> float:
    """Scale GNSS-derived ZTD (L-band) to Ku-band.

    Tropospheric delay is essentially non-dispersive at microwave
    frequencies, so GNSS ZTD applies directly to Ku-band.
    The main frequency-dependent effect is ionospheric, not tropospheric.

    For ionosphere: Ku-band delay is ~100x smaller than L-band
    (proportional to 1/f²).

    Returns:
        ztd_ku_m: ZTD applicable to Ku-band signals [m].
    """
    # Troposphere: same delay at all microwave frequencies
    return ztd_gnss_m
