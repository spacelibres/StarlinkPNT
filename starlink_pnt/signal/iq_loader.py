"""Multi-format IQ file loader.

Supports common SDR recording formats found online and from various tools:
  - Raw complex64 (GNU Radio, our own .raw files)
  - Raw unsigned 8-bit (RTL-SDR cu8 / raw)
  - Raw signed 16-bit interleaved (HackRF, Airspy)
  - Raw signed 8-bit interleaved (RTL-SDR cs8)
  - WAV files (SDR# / HDSDR / SDR++)
  - SigMF (Signal Metadata Format — .sigmf-meta + .sigmf-data)
  - NumPy .npy files

Each loader returns np.ndarray of complex64 + metadata dict.
"""

import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# ── Format descriptors ─────────────────────────────────────────────────

DTYPE_MAP = {
    "cf32": np.complex64,       # complex float32 (GNU Radio default)
    "cf64": np.complex128,      # complex float64
    "ci16": "ci16",             # interleaved int16 (HackRF, Airspy)
    "ci8": "ci8",               # interleaved int8 (RTL-SDR cs8)
    "cu8": "cu8",               # unsigned int8 (RTL-SDR default)
    "ri16": "ri16",             # real int16 (WAV 16-bit mono)
    "rf32": np.float32,         # real float32
}


@dataclass
class IQFile:
    """Loaded IQ data with metadata."""

    samples: np.ndarray
    sample_rate: float | None = None
    center_freq: float | None = None
    format_name: str = ""
    source_path: str = ""
    extra: dict | None = None

    @property
    def n_samples(self) -> int:
        return len(self.samples)

    @property
    def duration_s(self) -> float | None:
        if self.sample_rate:
            return self.n_samples / self.sample_rate
        return None

    @property
    def size_mb(self) -> float:
        return self.samples.nbytes / 1e6

    def summary(self) -> str:
        lines = [f"IQ File: {self.source_path}"]
        lines.append(f"  Format:      {self.format_name}")
        lines.append(f"  Samples:     {self.n_samples:,}")
        lines.append(f"  Size:        {self.size_mb:.1f} MB")
        if self.sample_rate:
            lines.append(f"  Sample rate: {self.sample_rate/1e6:.3f} MS/s")
        if self.center_freq:
            lines.append(f"  Center freq: {self.center_freq/1e6:.3f} MHz")
        if self.duration_s is not None:
            lines.append(f"  Duration:    {self.duration_s:.3f} s")
        return "\n".join(lines)


# ── Raw binary loaders ─────────────────────────────────────────────────

def load_cf32(path: Path) -> np.ndarray:
    """Load complex float32 (GNU Radio .raw / .cf32 / .complex)."""
    return np.fromfile(str(path), dtype=np.complex64)


def load_cf64(path: Path) -> np.ndarray:
    """Load complex float64."""
    return np.fromfile(str(path), dtype=np.complex128).astype(np.complex64)


def load_cu8(path: Path) -> np.ndarray:
    """Load unsigned 8-bit IQ (RTL-SDR default format).

    Values 0..255 → mapped to -1.0..+1.0.
    """
    raw = np.fromfile(str(path), dtype=np.uint8)
    n = len(raw) // 2 * 2
    raw = raw[:n]
    iq = raw.astype(np.float32) - 127.5
    iq /= 127.5
    return (iq[0::2] + 1j * iq[1::2]).astype(np.complex64)


def load_cs8(path: Path) -> np.ndarray:
    """Load signed 8-bit IQ (RTL-SDR cs8 format)."""
    raw = np.fromfile(str(path), dtype=np.int8)
    n = len(raw) // 2 * 2
    raw = raw[:n]
    iq = raw.astype(np.float32) / 128.0
    return (iq[0::2] + 1j * iq[1::2]).astype(np.complex64)


def load_ci16(path: Path) -> np.ndarray:
    """Load interleaved signed 16-bit IQ (HackRF, Airspy, BladeRF)."""
    raw = np.fromfile(str(path), dtype=np.int16)
    n = len(raw) // 2 * 2
    raw = raw[:n]
    iq = raw.astype(np.float32) / 32768.0
    return (iq[0::2] + 1j * iq[1::2]).astype(np.complex64)


def load_wav(path: Path) -> tuple[np.ndarray, float]:
    """Load IQ from WAV file (SDR# / HDSDR / SDR++).

    SDR programs typically save stereo WAV: left=I, right=Q.

    Returns:
        (samples, sample_rate).
    """
    import wave

    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sample_width == 2:
        dtype = np.int16
        scale = 32768.0
    elif sample_width == 4:
        dtype = np.int32
        scale = 2147483648.0
    elif sample_width == 1:
        dtype = np.uint8
        scale = 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    data = np.frombuffer(raw_bytes, dtype=dtype).astype(np.float32)

    if n_channels == 2:
        # Stereo: I=left, Q=right
        data = data.reshape(-1, 2)
        samples = (data[:, 0] + 1j * data[:, 1]).astype(np.complex64)
        if sample_width == 1:
            samples = (samples - (128 + 128j)) / scale
        else:
            samples = samples / scale
    elif n_channels == 1:
        # Mono: real-valued signal
        samples = (data / scale).astype(np.complex64)
    else:
        raise ValueError(f"Unsupported WAV channel count: {n_channels}")

    return samples, float(sample_rate)


def load_npy(path: Path) -> np.ndarray:
    """Load IQ from NumPy .npy file."""
    data = np.load(str(path))
    if np.isrealobj(data):
        # Real data — interleaved I/Q?
        if data.ndim == 2 and data.shape[1] == 2:
            return (data[:, 0] + 1j * data[:, 1]).astype(np.complex64)
        return data.astype(np.complex64)
    return data.astype(np.complex64)


# ── SigMF support ──────────────────────────────────────────────────────

def load_sigmf(meta_path: Path) -> IQFile:
    """Load SigMF recording (meta + data).

    SigMF spec: https://github.com/sigmf/SigMF

    Expects:
        <name>.sigmf-meta  (JSON metadata)
        <name>.sigmf-data  (raw binary IQ)
    """
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Find data file
    data_path = meta_path.with_suffix(".sigmf-data")
    if not data_path.exists():
        # Try without extension suffix
        stem = meta_path.stem
        if stem.endswith(".sigmf"):
            stem = stem[:-6]
        data_path = meta_path.parent / f"{stem}.sigmf-data"
    if not data_path.exists():
        raise FileNotFoundError(f"SigMF data file not found: {data_path}")

    # Parse global metadata
    glob = meta.get("global", {})
    datatype = glob.get("core:datatype", "cf32_le")
    sample_rate = glob.get("core:sample_rate")

    # Parse captures
    captures = meta.get("captures", [])
    center_freq = None
    if captures:
        center_freq = captures[0].get("core:frequency")

    # Load data based on datatype
    dt_lower = datatype.lower().replace("_le", "").replace("_be", "")
    is_be = "_be" in datatype.lower()

    if dt_lower in ("cf32", "cf32_le"):
        samples = np.fromfile(str(data_path), dtype=np.complex64)
        if is_be:
            samples = samples.byteswap().view(np.complex64)
    elif dt_lower == "cf64":
        samples = np.fromfile(str(data_path), dtype=np.complex128).astype(np.complex64)
    elif dt_lower in ("ci16", "ci16_le"):
        samples = load_ci16(data_path)
    elif dt_lower in ("ci8",):
        samples = load_cs8(data_path)
    elif dt_lower in ("cu8",):
        samples = load_cu8(data_path)
    elif dt_lower in ("ri16", "ri16_le"):
        raw = np.fromfile(str(data_path), dtype=np.int16)
        samples = (raw.astype(np.float32) / 32768.0).astype(np.complex64)
    elif dt_lower in ("rf32", "rf32_le"):
        raw = np.fromfile(str(data_path), dtype=np.float32)
        samples = raw.astype(np.complex64)
    else:
        raise ValueError(f"Unsupported SigMF datatype: {datatype}")

    # Annotations
    annotations = meta.get("annotations", [])

    return IQFile(
        samples=samples,
        sample_rate=float(sample_rate) if sample_rate else None,
        center_freq=float(center_freq) if center_freq else None,
        format_name=f"SigMF ({datatype})",
        source_path=str(meta_path),
        extra={"sigmf_global": glob, "annotations": annotations},
    )


def save_sigmf(
    samples: np.ndarray,
    sample_rate: float,
    center_freq: float,
    path: Path,
    description: str = "",
    author: str = "",
) -> Path:
    """Save IQ data in SigMF format.

    Creates:
        <path>.sigmf-meta (JSON)
        <path>.sigmf-data (raw cf32)

    Returns path to meta file.
    """
    meta_path = path.with_suffix(".sigmf-meta")
    data_path = path.with_suffix(".sigmf-data")

    samples_cf32 = samples.astype(np.complex64)
    samples_cf32.tofile(str(data_path))

    import datetime

    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": sample_rate,
            "core:version": "1.0.0",
            "core:description": description or "Starlink LEO-PNT IQ recording",
            "core:author": author or "starlink-leo-pnt",
            "core:recorder": "starlink-leo-pnt",
        },
        "captures": [
            {
                "core:sample_start": 0,
                "core:frequency": center_freq,
                "core:datetime": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
            }
        ],
        "annotations": [],
    }

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(
        f"Saved SigMF: {len(samples):,} samples to {data_path} "
        f"({data_path.stat().st_size / 1e6:.1f} MB)"
    )
    return meta_path


# ── Auto-detect loader ─────────────────────────────────────────────────

# Extension → (format_name, loader_func, needs_metadata)
EXTENSION_MAP = {
    ".raw": ("cf32 (raw)", load_cf32, True),
    ".complex": ("cf32 (complex)", load_cf32, True),
    ".cf32": ("cf32", load_cf32, True),
    ".fc32": ("cf32 (fc32)", load_cf32, True),
    ".cf64": ("cf64", load_cf64, True),
    ".cu8": ("cu8 (RTL-SDR)", load_cu8, True),
    ".cs8": ("cs8 (RTL-SDR)", load_cs8, True),
    ".ci16": ("ci16 (HackRF)", load_ci16, True),
    ".s16": ("ci16 (s16)", load_ci16, True),
    ".sc16": ("ci16 (sc16)", load_ci16, True),
    ".wav": ("WAV", None, False),   # Special: uses load_wav
    ".npy": ("NumPy", load_npy, True),
    ".sigmf-meta": ("SigMF", None, False),   # Special: uses load_sigmf
}


def load_iq_file(
    path: str | Path,
    sample_rate: float | None = None,
    center_freq: float | None = None,
    format_hint: str | None = None,
) -> IQFile:
    """Auto-detect format and load IQ file.

    Args:
        path: File path (any supported format).
        sample_rate: Override sample rate (used for raw formats without metadata).
        center_freq: Override center frequency.
        format_hint: Force format ('cf32', 'cu8', 'cs8', 'ci16', 'wav', 'sigmf', 'npy').

    Returns:
        IQFile with samples and metadata.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"IQ file not found: {path}")

    # Check for companion .json metadata (our own format)
    json_meta_path = path.with_suffix(".json")
    companion_meta = None
    if json_meta_path.exists() and path.suffix != ".sigmf-meta":
        try:
            companion_meta = json.loads(json_meta_path.read_text(encoding="utf-8"))
            if sample_rate is None:
                sample_rate = companion_meta.get("sample_rate_hz")
            if center_freq is None:
                center_freq = companion_meta.get("center_freq_hz")
        except (json.JSONDecodeError, KeyError):
            pass

    # SigMF
    if format_hint == "sigmf" or path.suffix == ".sigmf-meta":
        iq = load_sigmf(path)
        if sample_rate:
            iq.sample_rate = sample_rate
        if center_freq:
            iq.center_freq = center_freq
        return iq

    # Also check if .sigmf-meta companion exists
    sigmf_meta = path.with_suffix(".sigmf-meta")
    if sigmf_meta.exists() and format_hint is None:
        iq = load_sigmf(sigmf_meta)
        if sample_rate:
            iq.sample_rate = sample_rate
        if center_freq:
            iq.center_freq = center_freq
        return iq

    # WAV
    if format_hint == "wav" or path.suffix == ".wav":
        samples, wav_rate = load_wav(path)
        return IQFile(
            samples=samples,
            sample_rate=sample_rate or wav_rate,
            center_freq=center_freq,
            format_name="WAV",
            source_path=str(path),
        )

    # Raw binary formats
    suffix = path.suffix.lower()
    if format_hint:
        # Map hint to loader
        loader_map = {
            "cf32": load_cf32,
            "cf64": load_cf64,
            "cu8": load_cu8,
            "cs8": load_cs8,
            "ci16": load_ci16,
            "npy": load_npy,
        }
        loader = loader_map.get(format_hint)
        if loader is None:
            raise ValueError(f"Unknown format hint: {format_hint}")
        samples = loader(path)
        return IQFile(
            samples=samples,
            sample_rate=sample_rate,
            center_freq=center_freq,
            format_name=format_hint,
            source_path=str(path),
            extra=companion_meta,
        )

    # Auto-detect from extension
    if suffix in EXTENSION_MAP:
        fmt_name, loader, _ = EXTENSION_MAP[suffix]
        if loader is not None:
            samples = loader(path)
            return IQFile(
                samples=samples,
                sample_rate=sample_rate,
                center_freq=center_freq,
                format_name=fmt_name,
                source_path=str(path),
                extra=companion_meta,
            )

    # Fallback: try cf32
    logger.warning(f"Unknown extension '{suffix}', trying cf32 (complex float32)")
    samples = load_cf32(path)
    return IQFile(
        samples=samples,
        sample_rate=sample_rate,
        center_freq=center_freq,
        format_name=f"cf32 (guessed from {suffix})",
        source_path=str(path),
        extra=companion_meta,
    )


def convert_iq(
    input_path: str | Path,
    output_path: str | Path,
    output_format: str = "cf32",
    sample_rate: float | None = None,
    center_freq: float | None = None,
    max_samples: int | None = None,
) -> Path:
    """Convert IQ file between formats.

    Supported output formats: cf32, sigmf, wav, npy.
    """
    iq = load_iq_file(input_path, sample_rate=sample_rate, center_freq=center_freq)
    samples = iq.samples
    if max_samples and len(samples) > max_samples:
        samples = samples[:max_samples]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sr = iq.sample_rate or sample_rate or 0.0
    cf = iq.center_freq or center_freq or 0.0

    if output_format == "sigmf":
        save_sigmf(samples, sr, cf, output_path)
    elif output_format == "cf32":
        samples.astype(np.complex64).tofile(str(output_path))
    elif output_format == "npy":
        np.save(str(output_path), samples)
    elif output_format == "wav":
        import wave

        data_i16 = np.zeros((len(samples), 2), dtype=np.int16)
        data_i16[:, 0] = np.clip(samples.real * 32767, -32768, 32767).astype(np.int16)
        data_i16[:, 1] = np.clip(samples.imag * 32767, -32768, 32767).astype(np.int16)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(data_i16.tobytes())
    else:
        raise ValueError(f"Unsupported output format: {output_format}")

    logger.info(f"Converted {input_path} → {output_path} ({output_format})")
    return output_path
