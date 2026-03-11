"""Signal database — SQLite storage for detected signals and analysis results.

Stores detection results from scan_for_starlink / detect_signals with
file provenance, timestamps, and query support for historical analysis.
"""

import json
import logging
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from starlink_pnt.signal.detector import DetectedSignal, DetectionResult

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("recordings") / "signals.db"

# Schema version — bump when changing table structure
SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS recordings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL,
    sample_rate_hz REAL,
    center_freq_hz REAL,
    n_samples INTEGER,
    duration_s REAL,
    noise_floor_db REAL,
    scan_bandwidth_hz REAL,
    n_signals INTEGER DEFAULT 0,
    n_starlink INTEGER DEFAULT 0,
    analyzed_at TEXT NOT NULL,
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id INTEGER NOT NULL,
    center_freq_hz REAL NOT NULL,
    bandwidth_hz REAL,
    power_db REAL,
    snr_db REAL,
    doppler_rate_hz_s REAL,
    is_starlink_candidate INTEGER DEFAULT 0,
    confidence REAL DEFAULT 0.0,
    notes TEXT DEFAULT '',
    FOREIGN KEY (recording_id) REFERENCES recordings(id)
);

CREATE INDEX IF NOT EXISTS idx_signals_recording ON signals(recording_id);
CREATE INDEX IF NOT EXISTS idx_signals_starlink ON signals(is_starlink_candidate);
CREATE INDEX IF NOT EXISTS idx_recordings_time ON recordings(analyzed_at);
"""


class SignalDatabase:
    """SQLite database for storing and querying signal detections."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database tables if they don't exist."""
        conn = self._get_conn()
        conn.executescript(_SCHEMA_SQL)

        # Check/set schema version
        row = conn.execute(
            "SELECT version FROM schema_version LIMIT 1"
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO schema_version (version) VALUES (?)",
                (SCHEMA_VERSION,),
            )
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ── Insert ─────────────────────────────────────────────────────────

    def store_detection(
        self,
        result: DetectionResult,
        file_path: str = "",
        sample_rate_hz: float = 0.0,
        center_freq_hz: float = 0.0,
        n_samples: int = 0,
        duration_s: float = 0.0,
        notes: str = "",
    ) -> int:
        """Store a detection result in the database.

        Args:
            result: DetectionResult from detector.
            file_path: Source IQ file path.
            sample_rate_hz: Sample rate of the recording.
            center_freq_hz: Center frequency.
            n_samples: Number of samples.
            duration_s: Recording duration.
            notes: Additional notes.

        Returns:
            Recording ID.
        """
        conn = self._get_conn()

        n_starlink = sum(
            1 for s in result.signals if s.is_starlink_candidate
        )

        cursor = conn.execute(
            """INSERT INTO recordings
               (file_path, sample_rate_hz, center_freq_hz, n_samples,
                duration_s, noise_floor_db, scan_bandwidth_hz,
                n_signals, n_starlink, analyzed_at, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                str(file_path),
                sample_rate_hz,
                center_freq_hz,
                n_samples,
                duration_s,
                result.noise_floor_db,
                result.scan_bandwidth_hz,
                len(result.signals),
                n_starlink,
                datetime.now(timezone.utc).isoformat(),
                notes,
            ),
        )
        recording_id = cursor.lastrowid

        for sig in result.signals:
            conn.execute(
                """INSERT INTO signals
                   (recording_id, center_freq_hz, bandwidth_hz, power_db,
                    snr_db, doppler_rate_hz_s, is_starlink_candidate,
                    confidence, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    recording_id,
                    sig.center_freq_hz,
                    sig.bandwidth_hz,
                    sig.power_db,
                    sig.snr_db,
                    sig.doppler_rate_hz_s,
                    1 if sig.is_starlink_candidate else 0,
                    sig.confidence,
                    sig.notes,
                ),
            )

        conn.commit()

        logger.info(
            f"Stored recording #{recording_id}: {len(result.signals)} signals "
            f"({n_starlink} Starlink) from {file_path}"
        )
        return recording_id

    # ── Query ──────────────────────────────────────────────────────────

    def get_recordings(
        self,
        limit: int = 100,
        starlink_only: bool = False,
    ) -> list[dict]:
        """List recordings, newest first."""
        conn = self._get_conn()
        query = "SELECT * FROM recordings"
        if starlink_only:
            query += " WHERE n_starlink > 0"
        query += " ORDER BY analyzed_at DESC LIMIT ?"

        rows = conn.execute(query, (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_signals(
        self,
        recording_id: int | None = None,
        starlink_only: bool = False,
        min_confidence: float = 0.0,
        limit: int = 500,
    ) -> list[dict]:
        """Query detected signals."""
        conn = self._get_conn()
        conditions = []
        params: list = []

        if recording_id is not None:
            conditions.append("recording_id = ?")
            params.append(recording_id)
        if starlink_only:
            conditions.append("is_starlink_candidate = 1")
        if min_confidence > 0:
            conditions.append("confidence >= ?")
            params.append(min_confidence)

        query = "SELECT * FROM signals"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY confidence DESC LIMIT ?"
        params.append(limit)

        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict:
        """Get database statistics."""
        conn = self._get_conn()

        n_recordings = conn.execute(
            "SELECT COUNT(*) FROM recordings"
        ).fetchone()[0]
        n_signals = conn.execute(
            "SELECT COUNT(*) FROM signals"
        ).fetchone()[0]
        n_starlink = conn.execute(
            "SELECT COUNT(*) FROM signals WHERE is_starlink_candidate = 1"
        ).fetchone()[0]

        avg_confidence = conn.execute(
            "SELECT AVG(confidence) FROM signals WHERE is_starlink_candidate = 1"
        ).fetchone()[0]

        return {
            "n_recordings": n_recordings,
            "n_signals": n_signals,
            "n_starlink_candidates": n_starlink,
            "avg_starlink_confidence": round(avg_confidence or 0, 3),
            "db_path": str(self.db_path),
            "db_size_mb": round(self.db_path.stat().st_size / 1e6, 2)
            if self.db_path.exists()
            else 0,
        }

    def export_csv(self, output_path: Path) -> int:
        """Export all signals to CSV.

        Returns:
            Number of rows exported.
        """
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT r.file_path, r.sample_rate_hz, r.center_freq_hz,
                      r.analyzed_at, s.*
               FROM signals s
               JOIN recordings r ON s.recording_id = r.id
               ORDER BY r.analyzed_at DESC, s.confidence DESC"""
        ).fetchall()

        if not rows:
            return 0

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        headers = rows[0].keys()
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(",".join(headers) + "\n")
            for row in rows:
                values = [str(row[h]) for h in headers]
                f.write(",".join(values) + "\n")

        return len(rows)
