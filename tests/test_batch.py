"""Tests for batch processor."""

from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from starlink_pnt.signal.batch import (
    BatchResult,
    find_iq_files,
    batch_analyze,
    _IQ_EXTENSIONS,
)
from starlink_pnt.signal.detector import DetectedSignal, DetectionResult
from starlink_pnt.signal.iq_loader import IQFile
from starlink_pnt.signal.signal_db import SignalDatabase


# ── find_iq_files ─────────────────────────────────────────────────────

class TestFindIqFiles:
    def test_empty_dir(self, tmp_path):
        assert find_iq_files(tmp_path) == []

    def test_finds_cf32(self, tmp_path):
        (tmp_path / "test.cf32").write_bytes(b"\x00" * 100)
        files = find_iq_files(tmp_path)
        assert len(files) == 1

    def test_finds_multiple_formats(self, tmp_path):
        for ext in [".cf32", ".cu8", ".wav", ".npy"]:
            (tmp_path / f"test{ext}").write_bytes(b"\x00" * 100)
        files = find_iq_files(tmp_path)
        assert len(files) == 4

    def test_recursive(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "a.cf32").write_bytes(b"\x00")
        (sub / "b.cf32").write_bytes(b"\x00")
        files = find_iq_files(tmp_path)
        assert len(files) == 2

    def test_ignores_unknown_extensions(self, tmp_path):
        (tmp_path / "readme.txt").write_text("hello")
        (tmp_path / "data.json").write_text("{}")
        (tmp_path / "test.cf32").write_bytes(b"\x00")
        files = find_iq_files(tmp_path)
        assert len(files) == 1

    def test_sigmf_meta_preferred(self, tmp_path):
        (tmp_path / "test.sigmf-meta").write_text("{}")
        (tmp_path / "test.sigmf-data").write_bytes(b"\x00")
        files = find_iq_files(tmp_path)
        assert len(files) == 1
        assert files[0].suffix == ".sigmf-meta"


# ── batch_analyze ─────────────────────────────────────────────────────

class TestBatchAnalyze:
    def test_empty_dir(self, tmp_path):
        result = batch_analyze(tmp_path)
        assert result.total_files == 0
        assert result.processed == 0

    @patch("starlink_pnt.signal.batch.scan_for_starlink")
    @patch("starlink_pnt.signal.batch.load_iq_file")
    def test_processes_files(self, mock_load, mock_scan, tmp_path):
        # Create dummy IQ files
        (tmp_path / "a.cf32").write_bytes(b"\x00" * 100)
        (tmp_path / "b.cf32").write_bytes(b"\x00" * 100)

        mock_load.return_value = IQFile(
            samples=np.zeros(1000, dtype=np.complex64),
            sample_rate=2.4e6,
            center_freq=1.55e9,
            format_name="cf32",
        )
        mock_scan.return_value = DetectionResult(
            signals=[
                DetectedSignal(
                    center_freq_hz=1.55e9, bandwidth_hz=240e3,
                    power_db=-40, snr_db=15, doppler_rate_hz_s=50e3,
                    is_starlink_candidate=True, confidence=0.85,
                ),
            ],
            noise_floor_db=-90.0,
            scan_bandwidth_hz=2.4e6,
            n_candidates=1,
        )

        result = batch_analyze(tmp_path, sample_rate=2.4e6)

        assert result.processed == 2
        assert result.total_signals == 2
        assert result.total_starlink == 2
        assert len(result.results) == 2

    @patch("starlink_pnt.signal.batch.scan_for_starlink")
    @patch("starlink_pnt.signal.batch.load_iq_file")
    def test_stores_in_db(self, mock_load, mock_scan, tmp_path):
        (tmp_path / "a.cf32").write_bytes(b"\x00" * 100)

        mock_load.return_value = IQFile(
            samples=np.zeros(1000, dtype=np.complex64),
            sample_rate=2.4e6,
            center_freq=1.55e9,
            format_name="cf32",
        )
        mock_scan.return_value = DetectionResult(
            signals=[
                DetectedSignal(
                    center_freq_hz=1.55e9, bandwidth_hz=240e3,
                    power_db=-40, snr_db=15, doppler_rate_hz_s=0,
                    is_starlink_candidate=False, confidence=0.1,
                ),
            ],
            noise_floor_db=-90.0,
            scan_bandwidth_hz=2.4e6,
            n_candidates=0,
        )

        db = SignalDatabase(tmp_path / "test.db")
        result = batch_analyze(tmp_path, db=db, sample_rate=2.4e6)

        assert result.processed == 1
        assert result.results[0]["db_recording_id"] == 1

        recs = db.get_recordings()
        assert len(recs) == 1
        db.close()

    @patch("starlink_pnt.signal.batch.load_iq_file")
    def test_skips_unloadable(self, mock_load, tmp_path):
        (tmp_path / "bad.cf32").write_bytes(b"\x00")
        mock_load.side_effect = ValueError("corrupt file")

        result = batch_analyze(tmp_path, sample_rate=2.4e6)

        assert result.skipped == 1
        assert result.processed == 0

    @patch("starlink_pnt.signal.batch.load_iq_file")
    def test_skips_no_sample_rate(self, mock_load, tmp_path):
        (tmp_path / "test.cf32").write_bytes(b"\x00" * 100)
        mock_load.return_value = IQFile(
            samples=np.zeros(100, dtype=np.complex64),
            sample_rate=None,
            format_name="cf32",
        )

        result = batch_analyze(tmp_path)  # no default sample_rate either
        assert result.skipped == 1

    @patch("starlink_pnt.signal.batch.scan_for_starlink")
    @patch("starlink_pnt.signal.batch.load_iq_file")
    def test_handles_analysis_error(self, mock_load, mock_scan, tmp_path):
        (tmp_path / "test.cf32").write_bytes(b"\x00" * 100)

        mock_load.return_value = IQFile(
            samples=np.zeros(100, dtype=np.complex64),
            sample_rate=2.4e6,
            format_name="cf32",
        )
        mock_scan.side_effect = RuntimeError("analysis failed")

        result = batch_analyze(tmp_path, sample_rate=2.4e6)
        assert result.errors == 1
        assert result.processed == 0
