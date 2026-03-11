"""TLE fetching and management for Starlink constellation."""

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import requests

from ..core import TLE_CELESTRAK_URL, TLE_DIR

logger = logging.getLogger(__name__)


def fetch_tle_celestrak(output_dir: Path | None = None) -> Path:
    """Fetch current Starlink TLE from CelesTrak. Returns path to saved file."""
    output_dir = output_dir or TLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching Starlink TLE from CelesTrak...")
    resp = requests.get(TLE_CELESTRAK_URL, timeout=60)
    resp.raise_for_status()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"starlink_{timestamp}.tle"
    filepath.write_text(resp.text, encoding="utf-8")

    n_sats = resp.text.count("\n1 ")
    logger.info(f"Saved {n_sats} Starlink TLE entries to {filepath}")
    return filepath


def parse_tle_file(filepath: Path) -> list[tuple[str, str, str]]:
    """Parse 3-line TLE file. Returns list of (name, line1, line2) tuples."""
    text = filepath.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    entries = []
    i = 0
    while i < len(lines) - 2:
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name = lines[i].strip()
            line1 = lines[i + 1].strip()
            line2 = lines[i + 2].strip()
            entries.append((name, line1, line2))
            i += 3
        else:
            i += 1

    return entries


def get_latest_tle(tle_dir: Path | None = None) -> Path | None:
    """Find the most recent TLE file in the TLE directory."""
    tle_dir = tle_dir or TLE_DIR
    if not tle_dir.exists():
        return None

    tle_files = sorted(tle_dir.glob("starlink_*.tle"), reverse=True)
    return tle_files[0] if tle_files else None


def extract_norad_id(line1: str) -> int:
    """Extract NORAD catalog ID from TLE line 1."""
    return int(line1[2:7].strip())


def extract_starlink_number(name: str) -> int | None:
    """Extract Starlink satellite number from name (e.g., 'STARLINK-1234' → 1234)."""
    match = re.search(r"STARLINK-(\d+)", name, re.IGNORECASE)
    return int(match.group(1)) if match else None
