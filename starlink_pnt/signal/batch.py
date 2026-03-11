"""Batch processor — scan a directory of IQ files and analyse each one.

Runs detect_signals + scan_for_starlink on every IQ file found and stores
the results in SignalDatabase.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from starlink_pnt.signal.detector import scan_for_starlink, DetectionResult
from starlink_pnt.signal.iq_loader import load_iq_file
from starlink_pnt.signal.signal_db import SignalDatabase

logger = logging.getLogger(__name__)

# Extensions we recognise as potential IQ files
_IQ_EXTENSIONS = {
    ".cf32", ".fc32", ".raw", ".iq", ".cu8", ".cs8", ".ci16",
    ".wav", ".sigmf-meta", ".npy",
}


@dataclass
class BatchResult:
    """Summary of a batch analysis run."""

    total_files: int = 0
    processed: int = 0
    skipped: int = 0
    errors: int = 0
    total_signals: int = 0
    total_starlink: int = 0
    results: list[dict] = field(default_factory=list)


def find_iq_files(directory: Path) -> list[Path]:
    """Recursively find IQ files in a directory."""
    directory = Path(directory)
    files: list[Path] = []
    for ext in _IQ_EXTENSIONS:
        files.extend(directory.rglob(f"*{ext}"))

    # For SigMF, we want the meta file only (data file is loaded via meta)
    unique = {}
    for f in files:
        stem = f.with_suffix("") if f.suffix != ".sigmf-meta" else f
        # Use .sigmf-meta as canonical if both exist
        key = str(f.with_suffix("")) if f.suffix == ".sigmf-meta" else str(f)
        if f.suffix == ".sigmf-meta":
            unique[str(f.with_suffix(""))] = f
        elif str(f.with_suffix("")) not in unique:
            unique[str(f)] = f

    return sorted(unique.values())


def batch_analyze(
    directory: Path,
    db: SignalDatabase | None = None,
    sample_rate: float | None = None,
    center_freq: float | None = None,
    min_snr_db: float = 6.0,
) -> BatchResult:
    """Analyse all IQ files in a directory.

    Loads each file, runs scan_for_starlink, and stores results in db.

    Args:
        directory: Root directory to scan.
        db: Optional SignalDatabase (if None, results are not persisted).
        sample_rate: Default sample rate for raw files without metadata.
        center_freq: Default center frequency.
        min_snr_db: Minimum SNR for signal detection.

    Returns:
        BatchResult summary.
    """
    directory = Path(directory)
    files = find_iq_files(directory)

    summary = BatchResult(total_files=len(files))
    logger.info(f"Batch analysis: {len(files)} IQ files in {directory}")

    for filepath in files:
        logger.info(f"Processing {filepath.name}...")

        try:
            iq = load_iq_file(
                filepath,
                sample_rate=sample_rate,
                center_freq=center_freq,
            )
        except Exception as e:
            logger.warning(f"  Skipped {filepath.name}: cannot load ({e})")
            summary.skipped += 1
            continue

        sr = iq.sample_rate or sample_rate
        if not sr:
            logger.warning(f"  Skipped {filepath.name}: no sample rate")
            summary.skipped += 1
            continue

        cf = iq.center_freq or center_freq

        try:
            result = scan_for_starlink(
                iq.samples, sr, center_freq=cf, min_snr_db=min_snr_db,
            )
        except Exception as e:
            logger.error(f"  Error analysing {filepath.name}: {e}")
            summary.errors += 1
            continue

        n_starlink = sum(1 for s in result.signals if s.is_starlink_candidate)
        summary.processed += 1
        summary.total_signals += len(result.signals)
        summary.total_starlink += n_starlink

        rec_id = None
        if db is not None:
            rec_id = db.store_detection(
                result,
                file_path=str(filepath),
                sample_rate_hz=sr,
                center_freq_hz=cf or 0.0,
                n_samples=iq.samples.shape[0],
                duration_s=iq.samples.shape[0] / sr,
            )

        summary.results.append({
            "file": str(filepath),
            "n_signals": len(result.signals),
            "n_starlink": n_starlink,
            "noise_floor_db": result.noise_floor_db,
            "db_recording_id": rec_id,
        })

        logger.info(
            f"  {filepath.name}: {len(result.signals)} signals "
            f"({n_starlink} Starlink)"
        )

    logger.info(
        f"Batch complete: {summary.processed}/{summary.total_files} processed, "
        f"{summary.total_signals} signals ({summary.total_starlink} Starlink)"
    )

    return summary
