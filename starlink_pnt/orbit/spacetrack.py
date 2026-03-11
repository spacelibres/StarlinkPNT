"""Space-Track.org API client for high-precision Starlink TLE/OMM data.

Space-Track provides:
- More precise TLE than CelesTrak (same source, but with supplemental data)
- Historical TLE for orbit determination studies
- Conjunction data (CDM)
- GP (General Perturbations) data in JSON/XML/CSV

Registration: https://www.space-track.org/auth/createAccount
API docs: https://www.space-track.org/documentation

Usage:
    client = SpaceTrackClient("user@email.com", "password")
    client.authenticate()
    tles = client.fetch_starlink_tle()
    history = client.fetch_tle_history(norad_id=53106, days=30)
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from ..core import TLE_DIR

logger = logging.getLogger(__name__)

SPACETRACK_BASE = "https://www.space-track.org"
SPACETRACK_AUTH = f"{SPACETRACK_BASE}/ajaxauth/login"
SPACETRACK_QUERY = f"{SPACETRACK_BASE}/basicspacedata/query"


class SpaceTrackClient:
    """Client for Space-Track.org REST API."""

    def __init__(self, identity: str = "", password: str = ""):
        """Initialize with Space-Track credentials.

        Credentials can also be loaded from environment variables:
        SPACETRACK_USER, SPACETRACK_PASS
        """
        import os
        self.identity = identity or os.environ.get("SPACETRACK_USER", "")
        self.password = password or os.environ.get("SPACETRACK_PASS", "")
        self._session = requests.Session()
        self._authenticated = False

    def authenticate(self) -> bool:
        """Authenticate with Space-Track. Must be called before queries."""
        if not self.identity or not self.password:
            raise ValueError(
                "Space-Track credentials required. Set SPACETRACK_USER/SPACETRACK_PASS "
                "environment variables or pass identity/password to constructor."
            )

        resp = self._session.post(
            SPACETRACK_AUTH,
            data={"identity": self.identity, "password": self.password},
            timeout=30,
        )
        resp.raise_for_status()

        if "Login Failed" in resp.text:
            raise PermissionError("Space-Track authentication failed. Check credentials.")

        self._authenticated = True
        logger.info("Authenticated with Space-Track.org")
        return True

    def _query(self, url: str) -> str:
        """Execute authenticated query."""
        if not self._authenticated:
            self.authenticate()

        resp = self._session.get(url, timeout=120)
        resp.raise_for_status()
        return resp.text

    def fetch_starlink_tle(self, output_dir: Path | None = None) -> Path:
        """Fetch latest Starlink TLE from Space-Track (3LE format).

        Returns path to saved file.
        """
        output_dir = output_dir or TLE_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        url = (
            f"{SPACETRACK_QUERY}/class/gp/OBJECT_NAME/STARLINK~/"
            f"orderby/NORAD_CAT_ID asc/format/3le"
        )

        logger.info("Fetching Starlink TLE from Space-Track...")
        data = self._query(url)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filepath = output_dir / f"starlink_spacetrack_{timestamp}.tle"
        filepath.write_text(data, encoding="utf-8")

        n_sats = data.count("\n1 ")
        logger.info(f"Saved {n_sats} Starlink entries to {filepath}")
        return filepath

    def fetch_tle_history(
        self,
        norad_id: int,
        days: int = 30,
        output_dir: Path | None = None,
    ) -> list[dict]:
        """Fetch historical TLE for a specific satellite.

        Returns list of GP records (JSON) with epoch, TLE lines, etc.
        Useful for orbit determination accuracy assessment.
        """
        epoch_start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        epoch_end = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        url = (
            f"{SPACETRACK_QUERY}/class/gp_history/NORAD_CAT_ID/{norad_id}/"
            f"EPOCH/{epoch_start}--{epoch_end}/orderby/EPOCH asc/format/json"
        )

        logger.info(f"Fetching TLE history for NORAD {norad_id} ({days} days)...")
        data = self._query(url)
        records = json.loads(data)

        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            filepath = output_dir / f"history_{norad_id}_{days}d.json"
            filepath.write_text(data, encoding="utf-8")
            logger.info(f"Saved {len(records)} records to {filepath}")

        return records

    def fetch_omm_starlink(self) -> list[dict]:
        """Fetch Starlink OMM (Orbit Mean-Elements Message) in JSON.

        OMM is the modern replacement for TLE with higher precision fields.
        """
        url = (
            f"{SPACETRACK_QUERY}/class/gp/OBJECT_NAME/STARLINK~/"
            f"orderby/NORAD_CAT_ID asc/format/json"
        )

        data = self._query(url)
        return json.loads(data)

    def fetch_decay_data(self, norad_id: int) -> list[dict]:
        """Fetch decay/reentry data for deorbited Starlink satellites."""
        url = (
            f"{SPACETRACK_QUERY}/class/decay/NORAD_CAT_ID/{norad_id}/format/json"
        )
        data = self._query(url)
        return json.loads(data)

    def close(self):
        """Close session."""
        self._session.close()
        self._authenticated = False


def tle_history_to_ephemeris(records: list[dict]) -> list[tuple[datetime, str, str]]:
    """Convert Space-Track GP history records to (epoch, line1, line2) tuples.

    Useful for tracking orbit accuracy over time.
    """
    result = []
    for rec in records:
        epoch_str = rec.get("EPOCH", "")
        tle1 = rec.get("TLE_LINE1", "")
        tle2 = rec.get("TLE_LINE2", "")
        if epoch_str and tle1 and tle2:
            epoch = datetime.fromisoformat(epoch_str.replace("Z", "+00:00"))
            result.append((epoch, tle1, tle2))
    return result
