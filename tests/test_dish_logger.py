"""Tests for dish/logger.py — log file I/O and analysis."""

import json
from pathlib import Path
from starlink_pnt.dish.logger import load_dish_log, analyze_dish_log


def _write_sample_log(path: Path, n=5):
    """Write sample JSONL dish log."""
    from datetime import datetime, timezone, timedelta
    t0 = datetime(2024, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
    records = []
    for i in range(n):
        rec = {
            "timestamp": (t0 + timedelta(seconds=i)).isoformat(),
            "snr": 8.0 + i * 0.5,
            "pop_ping_latency_ms": 20 + i,
            "downlink_throughput_bps": 100e6 + i * 1e6,
            "pop_ping_drop_rate": 0.01,
        }
        records.append(rec)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return records


class TestLoadDishLog:
    def test_load_records(self, tmp_path):
        logfile = tmp_path / "dish.jsonl"
        original = _write_sample_log(logfile, n=3)
        loaded = load_dish_log(logfile)
        assert len(loaded) == 3
        assert loaded[0]["snr"] == original[0]["snr"]

    def test_empty_file(self, tmp_path):
        logfile = tmp_path / "empty.jsonl"
        logfile.write_text("", encoding="utf-8")
        assert load_dish_log(logfile) == []


class TestAnalyzeDishLog:
    def test_empty_records(self):
        result = analyze_dish_log([])
        assert result["n_samples"] == 0

    def test_basic_stats(self, tmp_path):
        logfile = tmp_path / "dish.jsonl"
        _write_sample_log(logfile, n=5)
        records = load_dish_log(logfile)
        stats = analyze_dish_log(records)
        assert stats["n_samples"] == 5
        assert stats["snr_mean"] > 0
        assert stats["latency_mean_ms"] > 0
        assert stats["duration_s"] == 4.0  # 5 samples, 1s apart

    def test_throughput_in_mbps(self, tmp_path):
        logfile = tmp_path / "dish.jsonl"
        _write_sample_log(logfile, n=3)
        records = load_dish_log(logfile)
        stats = analyze_dish_log(records)
        assert stats["throughput_mean_mbps"] > 90  # 100 Mbps base
