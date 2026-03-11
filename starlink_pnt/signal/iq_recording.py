"""IQ data recording and file I/O for SDR captures."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core import IQ_DIR

logger = logging.getLogger(__name__)


@dataclass
class IQMetadata:
    """Metadata for an IQ recording."""

    center_freq_hz: float
    sample_rate_hz: float
    timestamp_unix: float  # GPS-disciplined timestamp of first sample
    gain_db: float
    n_samples: int
    station_name: str
    notes: str = ""

    def save(self, path: Path):
        """Save metadata to .json alongside IQ file."""
        import json

        data = {
            "center_freq_hz": self.center_freq_hz,
            "sample_rate_hz": self.sample_rate_hz,
            "timestamp_unix": self.timestamp_unix,
            "gain_db": self.gain_db,
            "n_samples": self.n_samples,
            "station_name": self.station_name,
            "notes": self.notes,
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "IQMetadata":
        """Load metadata from .json file."""
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


def save_iq(
    samples: np.ndarray,
    metadata: IQMetadata,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> Path:
    """Save IQ samples (complex64) and metadata.

    File format: raw interleaved float32 (I, Q, I, Q, ...) — compatible with GNU Radio.
    """
    output_dir = output_dir or IQ_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        from datetime import datetime, timezone

        ts = datetime.fromtimestamp(metadata.timestamp_unix, tz=timezone.utc)
        filename = f"iq_{metadata.station_name}_{ts.strftime('%Y%m%d_%H%M%S')}"

    iq_path = output_dir / f"{filename}.raw"
    meta_path = output_dir / f"{filename}.json"

    # Save as interleaved float32 (standard SDR format)
    samples_cf32 = samples.astype(np.complex64)
    samples_cf32.tofile(iq_path)

    metadata.n_samples = len(samples)
    metadata.save(meta_path)

    logger.info(f"Saved {len(samples)} IQ samples to {iq_path} ({iq_path.stat().st_size / 1e6:.1f} MB)")
    return iq_path


def load_iq(iq_path: Path) -> tuple[np.ndarray, IQMetadata]:
    """Load IQ samples and metadata."""
    meta_path = iq_path.with_suffix(".json")
    metadata = IQMetadata.load(meta_path)

    samples = np.fromfile(iq_path, dtype=np.complex64)
    return samples, metadata


def generate_test_signal(
    duration_s: float = 0.01,
    sample_rate: float = 56e6,
    freq_offset_hz: float = 1e6,
    snr_db: float = 20.0,
) -> np.ndarray:
    """Generate synthetic test signal (tone + noise) for development."""
    n_samples = int(duration_s * sample_rate)
    t = np.arange(n_samples) / sample_rate

    # Tone
    signal = np.exp(1j * 2 * np.pi * freq_offset_hz * t)

    # Add AWGN
    snr_linear = 10 ** (snr_db / 10)
    noise_power = 1.0 / snr_linear
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(n_samples) + 1j * np.random.randn(n_samples)
    )

    return (signal + noise).astype(np.complex64)
