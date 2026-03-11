"""Tests for signal database (SQLite)."""

import sqlite3
from pathlib import Path

import pytest

from starlink_pnt.signal.signal_db import (
    SignalDatabase,
    DEFAULT_DB_PATH,
    SCHEMA_VERSION,
)
from starlink_pnt.signal.detector import DetectedSignal, DetectionResult


def _make_result(n_signals=3, n_starlink=1):
    """Create a DetectionResult with n_signals signals."""
    signals = []
    for i in range(n_signals):
        is_sl = i < n_starlink
        signals.append(DetectedSignal(
            center_freq_hz=1.55e9 + i * 1e6,
            bandwidth_hz=240e3,
            power_db=-40.0 + i,
            snr_db=15.0 + i,
            doppler_rate_hz_s=50e3 if is_sl else 0.0,
            is_starlink_candidate=is_sl,
            confidence=0.85 if is_sl else 0.2,
            notes=f"signal_{i}",
        ))
    return DetectionResult(
        signals=signals,
        noise_floor_db=-90.0,
        scan_bandwidth_hz=2.4e6,
        n_candidates=n_starlink,
    )


# ── Database init ─────────────────────────────────────────────────────

class TestSignalDatabaseInit:
    def test_creates_db(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = SignalDatabase(db_path)
        assert db_path.exists()
        db.close()

    def test_creates_parent_dirs(self, tmp_path):
        db_path = tmp_path / "a" / "b" / "test.db"
        db = SignalDatabase(db_path)
        assert db_path.exists()
        db.close()

    def test_schema_version(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = SignalDatabase(db_path)

        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT version FROM schema_version").fetchone()
        assert row[0] == SCHEMA_VERSION
        conn.close()
        db.close()

    def test_context_manager(self, tmp_path):
        db_path = tmp_path / "test.db"
        with SignalDatabase(db_path) as db:
            stats = db.get_stats()
            assert stats["n_recordings"] == 0

    def test_reopen(self, tmp_path):
        db_path = tmp_path / "test.db"

        db1 = SignalDatabase(db_path)
        db1.store_detection(_make_result(), file_path="file1.cf32")
        db1.close()

        db2 = SignalDatabase(db_path)
        recs = db2.get_recordings()
        assert len(recs) == 1
        db2.close()


# ── Store detection ───────────────────────────────────────────────────

class TestStoreDetection:
    def test_store_basic(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            rid = db.store_detection(
                _make_result(3, 1),
                file_path="test.cf32",
                sample_rate_hz=2.4e6,
                center_freq_hz=1.55e9,
                n_samples=100000,
                duration_s=0.5,
            )
            assert rid == 1

    def test_store_records_signals(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            db.store_detection(_make_result(5, 2), file_path="test.cf32")
            signals = db.get_signals(recording_id=1)
            assert len(signals) == 5

    def test_store_multiple(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            for i in range(5):
                db.store_detection(
                    _make_result(2, 1), file_path=f"file_{i}.cf32",
                )
            recs = db.get_recordings()
            assert len(recs) == 5

    def test_store_empty_result(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            result = DetectionResult()
            rid = db.store_detection(result, file_path="empty.cf32")
            assert rid == 1
            signals = db.get_signals(recording_id=rid)
            assert len(signals) == 0


# ── Queries ───────────────────────────────────────────────────────────

class TestQueries:
    @pytest.fixture
    def populated_db(self, tmp_path):
        db = SignalDatabase(tmp_path / "test.db")
        db.store_detection(_make_result(3, 2), file_path="has_starlink.cf32")
        db.store_detection(_make_result(3, 0), file_path="no_starlink.cf32")
        db.store_detection(_make_result(5, 3), file_path="many_starlink.cf32")
        return db

    def test_get_recordings(self, populated_db):
        recs = populated_db.get_recordings()
        assert len(recs) == 3
        populated_db.close()

    def test_get_recordings_starlink_only(self, populated_db):
        recs = populated_db.get_recordings(starlink_only=True)
        assert len(recs) == 2  # file 2 has 0 starlink
        populated_db.close()

    def test_get_recordings_limit(self, populated_db):
        recs = populated_db.get_recordings(limit=2)
        assert len(recs) == 2
        populated_db.close()

    def test_get_signals_all(self, populated_db):
        signals = populated_db.get_signals()
        assert len(signals) == 11  # 3 + 3 + 5
        populated_db.close()

    def test_get_signals_starlink_only(self, populated_db):
        signals = populated_db.get_signals(starlink_only=True)
        assert len(signals) == 5  # 2 + 0 + 3
        populated_db.close()

    def test_get_signals_min_confidence(self, populated_db):
        signals = populated_db.get_signals(min_confidence=0.5)
        # Only starlink candidates have confidence 0.85
        assert all(s["confidence"] >= 0.5 for s in signals)
        populated_db.close()

    def test_get_signals_by_recording(self, populated_db):
        signals = populated_db.get_signals(recording_id=1)
        assert len(signals) == 3
        populated_db.close()


# ── Statistics ────────────────────────────────────────────────────────

class TestStats:
    def test_empty_db(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            stats = db.get_stats()
            assert stats["n_recordings"] == 0
            assert stats["n_signals"] == 0
            assert stats["avg_starlink_confidence"] == 0

    def test_populated_stats(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            db.store_detection(_make_result(3, 2), file_path="f1.cf32")
            db.store_detection(_make_result(5, 1), file_path="f2.cf32")

            stats = db.get_stats()
            assert stats["n_recordings"] == 2
            assert stats["n_signals"] == 8
            assert stats["n_starlink_candidates"] == 3
            assert stats["avg_starlink_confidence"] == 0.85
            assert stats["db_size_mb"] > 0


# ── CSV Export ────────────────────────────────────────────────────────

class TestExportCsv:
    def test_empty_export(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            n = db.export_csv(tmp_path / "out.csv")
            assert n == 0

    def test_export_basic(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            db.store_detection(_make_result(3, 1), file_path="test.cf32")
            n = db.export_csv(tmp_path / "out.csv")
            assert n == 3

            content = (tmp_path / "out.csv").read_text()
            lines = content.strip().split("\n")
            assert len(lines) == 4  # header + 3 rows
            assert "center_freq_hz" in lines[0]

    def test_export_creates_parent(self, tmp_path):
        with SignalDatabase(tmp_path / "test.db") as db:
            db.store_detection(_make_result(1, 0), file_path="test.cf32")
            n = db.export_csv(tmp_path / "sub" / "dir" / "out.csv")
            assert n == 1
            assert (tmp_path / "sub" / "dir" / "out.csv").exists()
