"""Pass scheduler — automatic recording triggered by Starlink pass predictions.

Combines orbit/passes.py predictions with signal/recording.py to schedule
IQ captures when satellites are overhead.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path

from starlink_pnt.orbit.passes import predict_passes, SatellitePass
from starlink_pnt.signal.sdr_capture import CaptureConfig
from starlink_pnt.signal.recording import record_single, RecordingResult

logger = logging.getLogger(__name__)


@dataclass
class ScheduleEntry:
    """A scheduled recording window."""

    start_time: datetime
    end_time: datetime
    duration_s: float
    trigger_pass: SatellitePass | None = None
    status: str = "pending"  # pending | recording | completed | skipped
    result: RecordingResult | None = None
    error: str = ""


@dataclass
class SchedulerConfig:
    """Configuration for the pass-based capture scheduler."""

    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0
    min_elevation_deg: float = 20.0
    pre_pass_margin_s: float = 10.0
    post_pass_margin_s: float = 10.0
    max_duration_s: float = 300.0
    min_duration_s: float = 5.0
    merge_gap_s: float = 30.0
    capture_config: CaptureConfig = field(default_factory=CaptureConfig)
    output_dir: Path = Path("recordings")


def plan_schedule(
    config: SchedulerConfig,
    hours: float = 6.0,
    t_start: datetime | None = None,
) -> list[ScheduleEntry]:
    """Plan recording windows based on predicted Starlink passes.

    Merges overlapping/close passes into single recording windows.

    Args:
        config: Scheduler configuration.
        hours: How far ahead to plan.
        t_start: Start time (default: now).

    Returns:
        List of ScheduleEntry sorted by start_time.
    """
    if t_start is None:
        t_start = datetime.now(timezone.utc)

    passes = predict_passes(
        lat_deg=config.lat_deg,
        lon_deg=config.lon_deg,
        alt_m=config.alt_m,
        t_start=t_start,
        hours=hours,
        min_elevation_deg=config.min_elevation_deg,
    )

    if not passes:
        logger.info("No passes found in the prediction window")
        return []

    logger.info(f"Found {len(passes)} passes in {hours}h window")

    # Convert passes to raw windows with margins
    windows: list[dict] = []
    for p in passes:
        start = p.rise_time - timedelta(seconds=config.pre_pass_margin_s)
        end = p.set_time + timedelta(seconds=config.post_pass_margin_s)
        dur = (end - start).total_seconds()

        if dur < config.min_duration_s:
            continue
        if dur > config.max_duration_s:
            # Trim to max duration centered on peak
            half = config.max_duration_s / 2
            start = p.peak_time - timedelta(seconds=half)
            end = p.peak_time + timedelta(seconds=half)
            dur = config.max_duration_s

        windows.append({"start": start, "end": end, "passes": [p]})

    if not windows:
        return []

    # Merge overlapping or close windows
    windows.sort(key=lambda w: w["start"])
    merged: list[dict] = [windows[0]]

    for w in windows[1:]:
        prev = merged[-1]
        gap = (w["start"] - prev["end"]).total_seconds()
        if gap <= config.merge_gap_s:
            # Merge
            prev["end"] = max(prev["end"], w["end"])
            prev["passes"].extend(w["passes"])
        else:
            merged.append(w)

    # Convert to ScheduleEntry
    schedule = []
    for w in merged:
        dur = (w["end"] - w["start"]).total_seconds()
        best_pass = max(w["passes"], key=lambda p: p.peak_elevation_deg)
        schedule.append(ScheduleEntry(
            start_time=w["start"],
            end_time=w["end"],
            duration_s=dur,
            trigger_pass=best_pass,
        ))

    logger.info(
        f"Schedule: {len(schedule)} recording windows "
        f"(merged from {len(passes)} passes)"
    )

    return schedule


def run_schedule(
    schedule: list[ScheduleEntry],
    config: SchedulerConfig,
    dry_run: bool = False,
) -> list[ScheduleEntry]:
    """Execute a recording schedule, waiting for each window.

    Args:
        schedule: Planned schedule entries.
        config: Scheduler config (for capture params).
        dry_run: If True, only log what would be recorded.

    Returns:
        Updated schedule entries with results.
    """
    pending = [e for e in schedule if e.status == "pending"]
    if not pending:
        logger.info("No pending entries in schedule")
        return schedule

    now = datetime.now(timezone.utc)

    for entry in pending:
        # Skip entries in the past
        if entry.end_time < now:
            entry.status = "skipped"
            entry.error = "Window already passed"
            logger.warning(
                f"Skipping window at {entry.start_time.isoformat()} (already past)"
            )
            continue

        # Wait for window start
        wait_s = (entry.start_time - datetime.now(timezone.utc)).total_seconds()
        if wait_s > 0:
            if dry_run:
                logger.info(
                    f"[DRY RUN] Would wait {wait_s:.0f}s then record {entry.duration_s:.0f}s"
                )
                entry.status = "skipped"
                entry.error = "Dry run"
                continue

            logger.info(f"Waiting {wait_s:.0f}s for next window...")
            time.sleep(max(0, wait_s))

        if dry_run:
            entry.status = "skipped"
            entry.error = "Dry run"
            continue

        # Record
        entry.status = "recording"
        cap_config = CaptureConfig(
            center_freq_hz=config.capture_config.center_freq_hz,
            sample_rate_hz=config.capture_config.sample_rate_hz,
            gain_db=config.capture_config.gain_db,
            duration_s=entry.duration_s,
            station_name=config.capture_config.station_name,
        )

        try:
            result = record_single(
                cap_config,
                output_dir=config.output_dir,
                description=(
                    f"Auto-capture: pass of {entry.trigger_pass.name} "
                    f"(el {entry.trigger_pass.peak_elevation_deg:.1f}°)"
                    if entry.trigger_pass
                    else "Scheduled recording"
                ),
            )
            entry.result = result
            entry.status = "completed"
            logger.info(
                f"Completed: {result.n_samples:,} samples, "
                f"{result.file_size_mb:.1f} MB"
            )
        except Exception as e:
            entry.status = "skipped"
            entry.error = str(e)
            logger.error(f"Recording failed: {e}")

    return schedule


def schedule_summary(schedule: list[ScheduleEntry]) -> str:
    """Human-readable summary of a schedule."""
    if not schedule:
        return "No recording windows planned."

    lines = [f"Schedule: {len(schedule)} windows\n"]
    for i, entry in enumerate(schedule):
        sat = entry.trigger_pass.name if entry.trigger_pass else "unknown"
        el = entry.trigger_pass.peak_elevation_deg if entry.trigger_pass else 0
        lines.append(
            f"  {i + 1}. {entry.start_time.strftime('%H:%M:%S')} – "
            f"{entry.end_time.strftime('%H:%M:%S')} UTC "
            f"({entry.duration_s:.0f}s) "
            f"[{sat}, el {el:.0f}°] "
            f"→ {entry.status}"
        )

    total_s = sum(e.duration_s for e in schedule)
    completed = sum(1 for e in schedule if e.status == "completed")
    lines.append(f"\nTotal: {total_s:.0f}s recording, {completed}/{len(schedule)} completed")
    return "\n".join(lines)
