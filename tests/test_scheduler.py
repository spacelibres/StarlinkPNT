"""Tests for pass scheduler."""

from datetime import datetime, timezone, timedelta
from unittest.mock import patch, MagicMock

import pytest

from starlink_pnt.signal.scheduler import (
    ScheduleEntry,
    SchedulerConfig,
    plan_schedule,
    run_schedule,
    schedule_summary,
)
from starlink_pnt.signal.sdr_capture import CaptureConfig
from starlink_pnt.orbit.passes import SatellitePass


def _make_pass(rise_offset_s=0, duration_s=120, peak_elev=45.0, name="STARLINK-1234"):
    """Create a SatellitePass relative to a reference time."""
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return SatellitePass(
        norad_id=99999,
        name=name,
        rise_time=base + timedelta(seconds=rise_offset_s),
        peak_time=base + timedelta(seconds=rise_offset_s + duration_s / 2),
        set_time=base + timedelta(seconds=rise_offset_s + duration_s),
        peak_elevation_deg=peak_elev,
        peak_azimuth_deg=180.0,
        duration_s=duration_s,
    )


def _make_config(**kwargs):
    defaults = dict(
        lat_deg=52.0, lon_deg=21.0, alt_m=0.0,
        min_elevation_deg=20.0,
        capture_config=CaptureConfig(),
    )
    defaults.update(kwargs)
    return SchedulerConfig(**defaults)


# ── ScheduleEntry ─────────────────────────────────────────────────────

class TestScheduleEntry:
    def test_defaults(self):
        entry = ScheduleEntry(
            start_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2025, 1, 1, 0, 2, tzinfo=timezone.utc),
            duration_s=120,
        )
        assert entry.status == "pending"
        assert entry.result is None
        assert entry.error == ""


# ── plan_schedule ─────────────────────────────────────────────────────

class TestPlanSchedule:
    @patch("starlink_pnt.signal.scheduler.predict_passes")
    def test_no_passes(self, mock_predict):
        mock_predict.return_value = []
        config = _make_config()
        schedule = plan_schedule(config, hours=1)
        assert schedule == []

    @patch("starlink_pnt.signal.scheduler.predict_passes")
    def test_single_pass(self, mock_predict):
        mock_predict.return_value = [_make_pass(rise_offset_s=600, duration_s=120)]
        config = _make_config()

        schedule = plan_schedule(
            config, hours=1,
            t_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )

        assert len(schedule) == 1
        entry = schedule[0]
        assert entry.status == "pending"
        assert entry.duration_s > 0
        assert entry.trigger_pass is not None
        assert entry.trigger_pass.name == "STARLINK-1234"

    @patch("starlink_pnt.signal.scheduler.predict_passes")
    def test_merges_close_passes(self, mock_predict):
        # Two passes 15 seconds apart — should merge (merge_gap_s=30)
        mock_predict.return_value = [
            _make_pass(rise_offset_s=100, duration_s=60),
            _make_pass(rise_offset_s=175, duration_s=60, name="STARLINK-5678"),
        ]
        config = _make_config(merge_gap_s=30)

        schedule = plan_schedule(
            config, hours=1,
            t_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )

        assert len(schedule) == 1  # merged

    @patch("starlink_pnt.signal.scheduler.predict_passes")
    def test_keeps_separate_passes(self, mock_predict):
        # Two passes 600 seconds apart — should NOT merge
        mock_predict.return_value = [
            _make_pass(rise_offset_s=100, duration_s=60),
            _make_pass(rise_offset_s=800, duration_s=60, name="STARLINK-5678"),
        ]
        config = _make_config(merge_gap_s=30)

        schedule = plan_schedule(
            config, hours=1,
            t_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )

        assert len(schedule) == 2

    @patch("starlink_pnt.signal.scheduler.predict_passes")
    def test_max_duration_clamp(self, mock_predict):
        # Pass longer than max_duration_s → trimmed
        mock_predict.return_value = [_make_pass(rise_offset_s=100, duration_s=600)]
        config = _make_config(max_duration_s=120)

        schedule = plan_schedule(
            config, hours=1,
            t_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )

        assert len(schedule) == 1
        assert schedule[0].duration_s <= 120 + config.pre_pass_margin_s + config.post_pass_margin_s

    @patch("starlink_pnt.signal.scheduler.predict_passes")
    def test_skip_short_pass(self, mock_predict):
        # Very short pass below min_duration_s
        mock_predict.return_value = [_make_pass(rise_offset_s=100, duration_s=1)]
        config = _make_config(min_duration_s=30)

        schedule = plan_schedule(
            config, hours=1,
            t_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )

        # 1 second pass + 20 seconds margins = 21 seconds < 30 → skipped
        assert len(schedule) == 0


# ── run_schedule ──────────────────────────────────────────────────────

class TestRunSchedule:
    def test_skip_past_entries(self):
        past = datetime(2020, 1, 1, tzinfo=timezone.utc)
        entry = ScheduleEntry(
            start_time=past,
            end_time=past + timedelta(minutes=2),
            duration_s=120,
        )
        config = _make_config()

        result = run_schedule([entry], config, dry_run=False)
        assert result[0].status == "skipped"
        assert "passed" in result[0].error.lower()

    def test_dry_run(self):
        future = datetime(2099, 1, 1, tzinfo=timezone.utc)
        entry = ScheduleEntry(
            start_time=future,
            end_time=future + timedelta(minutes=2),
            duration_s=120,
        )
        config = _make_config()

        result = run_schedule([entry], config, dry_run=True)
        assert result[0].status == "skipped"
        assert "dry" in result[0].error.lower()

    def test_empty_schedule(self):
        config = _make_config()
        result = run_schedule([], config)
        assert result == []

    def test_already_completed(self):
        entry = ScheduleEntry(
            start_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2025, 1, 1, 0, 2, tzinfo=timezone.utc),
            duration_s=120,
            status="completed",
        )
        config = _make_config()
        result = run_schedule([entry], config)
        assert result[0].status == "completed"


# ── schedule_summary ──────────────────────────────────────────────────

class TestScheduleSummary:
    def test_empty(self):
        text = schedule_summary([])
        assert "no" in text.lower()

    def test_with_entries(self):
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        p = _make_pass(rise_offset_s=0)
        entry = ScheduleEntry(
            start_time=now,
            end_time=now + timedelta(minutes=2),
            duration_s=120,
            trigger_pass=p,
            status="pending",
        )
        text = schedule_summary([entry])
        assert "STARLINK-1234" in text
        assert "120" in text
        assert "pending" in text

    def test_summary_totals(self):
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        entries = [
            ScheduleEntry(
                start_time=now + timedelta(minutes=i * 10),
                end_time=now + timedelta(minutes=i * 10 + 2),
                duration_s=120,
                status="completed" if i < 2 else "pending",
            )
            for i in range(3)
        ]
        text = schedule_summary(entries)
        assert "2/3 completed" in text
