"""Recording manager — automated IQ capture sessions with SigMF metadata.

Orchestrates SDR capture → SigMF save → session tracking.
Supports timed recording, file rotation, and session metadata.
"""

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from starlink_pnt.signal.iq_loader import save_sigmf
from starlink_pnt.signal.sdr_capture import CaptureConfig, capture_iq, detect_backend

logger = logging.getLogger(__name__)

# Default output directory
DEFAULT_OUTPUT_DIR = Path("recordings")


@dataclass
class RecordingSession:
    """Metadata for a recording session (one or more captures)."""

    session_id: str
    start_time: str  # ISO 8601
    station_name: str
    center_freq_hz: float
    sample_rate_hz: float
    gain_db: float
    backend: str
    recordings: list[dict] = field(default_factory=list)
    notes: str = ""
    end_time: str = ""
    total_samples: int = 0
    total_duration_s: float = 0.0

    def save(self, path: Path) -> Path:
        """Save session manifest as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "RecordingSession":
        """Load session manifest from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


@dataclass
class RecordingResult:
    """Result of a single recording within a session."""

    sigmf_meta_path: Path
    sigmf_data_path: Path
    n_samples: int
    duration_s: float
    timestamp: str
    file_size_mb: float


def _generate_session_id() -> str:
    """Generate a unique session ID from timestamp."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def record_single(
    config: CaptureConfig,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    description: str = "",
) -> RecordingResult:
    """Record a single IQ capture and save as SigMF.

    Args:
        config: SDR capture configuration.
        output_dir: Directory for output files.
        description: Optional description for SigMF metadata.

    Returns:
        RecordingResult with file paths and metadata.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Capture IQ samples
    result = capture_iq(config)

    # Generate filename
    ts = datetime.fromtimestamp(result.timestamp_unix, tz=timezone.utc)
    ts_str = ts.strftime("%Y%m%d_%H%M%S")
    base_name = f"iq_{config.station_name}_{ts_str}"
    base_path = output_dir / base_name

    # Save as SigMF
    desc = description or f"Starlink capture {ts_str} ({config.station_name})"
    meta_path = save_sigmf(
        result.samples,
        config.sample_rate_hz,
        config.center_freq_hz,
        base_path,
        description=desc,
    )
    data_path = meta_path.with_suffix(".sigmf-data")

    file_size_mb = data_path.stat().st_size / 1e6

    logger.info(
        f"Recorded {result.n_samples:,} samples ({result.duration_actual_s:.2f}s) "
        f"→ {data_path.name} ({file_size_mb:.1f} MB)"
    )

    return RecordingResult(
        sigmf_meta_path=meta_path,
        sigmf_data_path=data_path,
        n_samples=result.n_samples,
        duration_s=result.duration_actual_s,
        timestamp=ts.isoformat(),
        file_size_mb=file_size_mb,
    )


def record_session(
    config: CaptureConfig,
    n_captures: int = 1,
    interval_s: float = 0.0,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    notes: str = "",
    max_file_size_mb: float = 0,
) -> RecordingSession:
    """Run a multi-capture recording session.

    Args:
        config: SDR capture configuration (applied to each capture).
        n_captures: Number of consecutive captures.
        interval_s: Pause between captures (0 = back-to-back).
        output_dir: Base output directory.
        notes: Session notes.
        max_file_size_mb: Max cumulative size (0 = unlimited).

    Returns:
        RecordingSession with all recording metadata.
    """
    session_id = _generate_session_id()
    session_dir = Path(output_dir) / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)

    backend = detect_backend()
    backend_name = type(backend).__name__

    session = RecordingSession(
        session_id=session_id,
        start_time=datetime.now(timezone.utc).isoformat(),
        station_name=config.station_name,
        center_freq_hz=config.center_freq_hz,
        sample_rate_hz=config.sample_rate_hz,
        gain_db=config.gain_db,
        backend=backend_name,
        notes=notes,
    )

    logger.info(
        f"Session {session_id}: {n_captures} captures × {config.duration_s}s "
        f"@ {config.sample_rate_hz/1e6:.1f} MS/s"
    )

    cumulative_mb = 0.0

    for i in range(n_captures):
        # File size check
        if max_file_size_mb > 0 and cumulative_mb >= max_file_size_mb:
            logger.warning(
                f"Reached max size {max_file_size_mb:.0f} MB after {i} captures"
            )
            break

        rec = record_single(
            config,
            output_dir=session_dir,
            description=f"Session {session_id}, capture {i + 1}/{n_captures}",
        )

        session.recordings.append({
            "index": i,
            "meta_path": str(rec.sigmf_meta_path),
            "data_path": str(rec.sigmf_data_path),
            "n_samples": rec.n_samples,
            "duration_s": rec.duration_s,
            "timestamp": rec.timestamp,
            "file_size_mb": rec.file_size_mb,
        })

        session.total_samples += rec.n_samples
        session.total_duration_s += rec.duration_s
        cumulative_mb += rec.file_size_mb

        # Wait between captures
        if interval_s > 0 and i < n_captures - 1:
            time.sleep(interval_s)

    session.end_time = datetime.now(timezone.utc).isoformat()

    # Save session manifest
    manifest_path = session_dir / "session.json"
    session.save(manifest_path)

    logger.info(
        f"Session {session_id} complete: {len(session.recordings)} recordings, "
        f"{session.total_samples:,} samples, {cumulative_mb:.1f} MB"
    )

    return session


def list_sessions(recordings_dir: Path = DEFAULT_OUTPUT_DIR) -> list[RecordingSession]:
    """List all recording sessions in a directory.

    Scans for session.json manifests in subdirectories.
    """
    recordings_dir = Path(recordings_dir)
    if not recordings_dir.exists():
        return []

    sessions = []
    for manifest in sorted(recordings_dir.glob("*/session.json")):
        try:
            sessions.append(RecordingSession.load(manifest))
        except (json.JSONDecodeError, TypeError, KeyError) as e:
            logger.warning(f"Skipping invalid manifest {manifest}: {e}")

    return sessions
