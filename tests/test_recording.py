"""Tests for recording manager."""

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from starlink_pnt.signal.recording import (
    RecordingSession,
    RecordingResult,
    record_single,
    record_session,
    list_sessions,
    _generate_session_id,
    DEFAULT_OUTPUT_DIR,
)
from starlink_pnt.signal.sdr_capture import CaptureConfig, CaptureResult


# ── RecordingSession ──────────────────────────────────────────────────

class TestRecordingSession:
    def test_roundtrip_json(self, tmp_path):
        session = RecordingSession(
            session_id="test_001",
            start_time="2025-01-01T00:00:00+00:00",
            station_name="test_station",
            center_freq_hz=1.55e9,
            sample_rate_hz=2.4e6,
            gain_db=40.0,
            backend="SimulatedBackend",
            notes="unit test",
        )

        path = tmp_path / "session.json"
        session.save(path)

        loaded = RecordingSession.load(path)
        assert loaded.session_id == "test_001"
        assert loaded.station_name == "test_station"
        assert loaded.center_freq_hz == 1.55e9
        assert loaded.notes == "unit test"

    def test_save_creates_parent(self, tmp_path):
        session = RecordingSession(
            session_id="x", start_time="", station_name="s",
            center_freq_hz=0.0, sample_rate_hz=0.0, gain_db=0.0, backend="",
        )
        deep = tmp_path / "a" / "b" / "session.json"
        session.save(deep)
        assert deep.exists()


class TestRecordingResult:
    def test_fields(self, tmp_path):
        r = RecordingResult(
            sigmf_meta_path=tmp_path / "test.sigmf-meta",
            sigmf_data_path=tmp_path / "test.sigmf-data",
            n_samples=100_000,
            duration_s=1.0,
            timestamp="2025-01-01T00:00:00+00:00",
            file_size_mb=0.8,
        )
        assert r.n_samples == 100_000
        assert r.file_size_mb == 0.8


class TestGenerateSessionId:
    def test_format(self):
        sid = _generate_session_id()
        assert len(sid) == 15  # YYYYMMDD_HHMMSS
        assert "_" in sid


# ── record_single ─────────────────────────────────────────────────────

class TestRecordSingle:
    @patch("starlink_pnt.signal.recording.capture_iq")
    @patch("starlink_pnt.signal.recording.save_sigmf")
    def test_basic(self, mock_save, mock_capture, tmp_path):
        samples = np.zeros(1000, dtype=np.complex64)
        mock_capture.return_value = CaptureResult(
            samples=samples,
            config=CaptureConfig(),
            backend_name="Simulated",
            timestamp_unix=1735689600.0,
            duration_actual_s=0.5,
            n_samples=1000,
        )

        meta_path = tmp_path / "iq_station_a_20250101_000000.sigmf-meta"
        data_path = meta_path.with_suffix(".sigmf-data")
        meta_path.write_text("{}")
        data_path.write_bytes(b"\x00" * 8000)
        mock_save.return_value = meta_path

        result = record_single(CaptureConfig(), output_dir=tmp_path)

        assert result.n_samples == 1000
        assert result.duration_s == 0.5
        mock_capture.assert_called_once()
        mock_save.assert_called_once()


# ── record_session ────────────────────────────────────────────────────

class TestRecordSession:
    @patch("starlink_pnt.signal.recording.detect_backend")
    @patch("starlink_pnt.signal.recording.record_single")
    def test_multi_capture(self, mock_rec, mock_backend, tmp_path):
        mock_backend.return_value = MagicMock()
        mock_backend.return_value.__class__.__name__ = "SimulatedBackend"

        mock_rec.return_value = RecordingResult(
            sigmf_meta_path=tmp_path / "test.sigmf-meta",
            sigmf_data_path=tmp_path / "test.sigmf-data",
            n_samples=1000,
            duration_s=0.5,
            timestamp="2025-01-01T00:00:00+00:00",
            file_size_mb=0.008,
        )

        session = record_session(
            CaptureConfig(), n_captures=3, interval_s=0,
            output_dir=tmp_path,
        )

        assert len(session.recordings) == 3
        assert session.total_samples == 3000
        assert mock_rec.call_count == 3

    @patch("starlink_pnt.signal.recording.detect_backend")
    @patch("starlink_pnt.signal.recording.record_single")
    def test_max_size_limit(self, mock_rec, mock_backend, tmp_path):
        mock_backend.return_value = MagicMock()
        mock_backend.return_value.__class__.__name__ = "SimulatedBackend"

        mock_rec.return_value = RecordingResult(
            sigmf_meta_path=tmp_path / "test.sigmf-meta",
            sigmf_data_path=tmp_path / "test.sigmf-data",
            n_samples=1000,
            duration_s=0.5,
            timestamp="2025-01-01T00:00:00+00:00",
            file_size_mb=5.0,
        )

        session = record_session(
            CaptureConfig(), n_captures=10, interval_s=0,
            output_dir=tmp_path, max_file_size_mb=10.0,
        )

        # Should stop after 2 captures (5 MB + 5 MB = 10 MB)
        assert len(session.recordings) == 2


# ── list_sessions ─────────────────────────────────────────────────────

class TestListSessions:
    def test_empty_dir(self, tmp_path):
        assert list_sessions(tmp_path) == []

    def test_nonexistent_dir(self, tmp_path):
        assert list_sessions(tmp_path / "nope") == []

    def test_finds_sessions(self, tmp_path):
        for i in range(3):
            sd = tmp_path / f"session_{i}"
            sd.mkdir()
            session = RecordingSession(
                session_id=str(i), start_time="", station_name="s",
                center_freq_hz=0.0, sample_rate_hz=0.0, gain_db=0.0,
                backend="",
            )
            session.save(sd / "session.json")

        sessions = list_sessions(tmp_path)
        assert len(sessions) == 3

    def test_skips_invalid(self, tmp_path):
        sd = tmp_path / "session_bad"
        sd.mkdir()
        (sd / "session.json").write_text("not json", encoding="utf-8")

        sessions = list_sessions(tmp_path)
        assert len(sessions) == 0
