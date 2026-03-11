"""RTL-SDR / USRP IQ capture interface.

Provides a hardware abstraction for SDR receivers to capture
Ku-band (post-LNB) IF signals for Starlink signal processing.

Supported backends:
  - RTL-SDR (via pyrtlsdr) — cheap, 2.4 MS/s max
  - USRP B210 (via uhd) — 56 MS/s, GPS-disciplined
  - File playback — replay recorded IQ data
  - Simulated — use IQ simulator for testing

The capture chain:
  Ku-band → LNB (downconvert 9.75 GHz) → IF (1.55 GHz) → SDR → IQ samples
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CaptureConfig:
    """SDR capture configuration."""
    center_freq_hz: float = 1.55e9    # Post-LNB IF frequency
    sample_rate_hz: float = 2.4e6     # RTL-SDR default (max ~3.2 MS/s)
    gain_db: float = 40.0             # RF gain
    duration_s: float = 1.0           # Capture duration
    station_name: str = "station_a"


class SdrBackend(ABC):
    """Abstract SDR capture backend."""

    @abstractmethod
    def configure(self, config: CaptureConfig) -> None:
        """Configure the SDR hardware."""

    @abstractmethod
    def capture(self, n_samples: int) -> np.ndarray:
        """Capture n_samples complex IQ samples."""

    @abstractmethod
    def close(self) -> None:
        """Release hardware resources."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name."""


class RtlSdrBackend(SdrBackend):
    """RTL-SDR backend using pyrtlsdr.

    Requires: pip install pyrtlsdr
    Hardware: RTL2832U-based USB dongle with R820T2 tuner
    """

    def __init__(self):
        self._device = None

    @property
    def name(self) -> str:
        return "RTL-SDR"

    def configure(self, config: CaptureConfig) -> None:
        try:
            from rtlsdr import RtlSdr
        except ImportError:
            raise RuntimeError(
                "pyrtlsdr not installed. Run: pip install pyrtlsdr"
            )

        self._device = RtlSdr()
        self._device.sample_rate = config.sample_rate_hz
        self._device.center_freq = config.center_freq_hz
        self._device.gain = config.gain_db
        logger.info(
            f"RTL-SDR configured: fc={config.center_freq_hz/1e6:.1f} MHz, "
            f"fs={config.sample_rate_hz/1e6:.1f} MS/s, gain={config.gain_db} dB"
        )

    def capture(self, n_samples: int) -> np.ndarray:
        if self._device is None:
            raise RuntimeError("RTL-SDR not configured")
        return self._device.read_samples(n_samples)

    def close(self) -> None:
        if self._device is not None:
            self._device.close()
            self._device = None


class UsrpBackend(SdrBackend):
    """USRP B210 backend using UHD.

    Requires: uhd Python bindings
    Hardware: Ettus Research USRP B210
    """

    def __init__(self, serial: str = ""):
        self._serial = serial
        self._usrp = None
        self._streamer = None

    @property
    def name(self) -> str:
        return "USRP-B210"

    def configure(self, config: CaptureConfig) -> None:
        try:
            import uhd
        except ImportError:
            raise RuntimeError(
                "UHD Python bindings not installed. "
                "Install via: conda install -c ettus uhd"
            )

        args = f"type=b200,serial={self._serial}" if self._serial else "type=b200"
        self._usrp = uhd.usrp.MultiUSRP(args)
        self._usrp.set_rx_rate(config.sample_rate_hz, 0)
        self._usrp.set_rx_freq(uhd.types.TuneRequest(config.center_freq_hz), 0)
        self._usrp.set_rx_gain(config.gain_db, 0)
        logger.info(f"USRP configured: {config.center_freq_hz/1e6:.1f} MHz, "
                     f"{config.sample_rate_hz/1e6:.1f} MS/s")

    def capture(self, n_samples: int) -> np.ndarray:
        if self._usrp is None:
            raise RuntimeError("USRP not configured")
        import uhd
        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        streamer = self._usrp.get_rx_stream(st_args)
        metadata = uhd.types.RXMetadata()
        buffer = np.zeros(n_samples, dtype=np.complex64)
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        stream_cmd.num_samps = n_samples
        stream_cmd.stream_now = True
        streamer.issue_stream_cmd(stream_cmd)
        streamer.recv(buffer, metadata)
        return buffer

    def close(self) -> None:
        self._usrp = None


class FilePlaybackBackend(SdrBackend):
    """Replay previously recorded IQ files."""

    def __init__(self, filepath: Path):
        self._filepath = filepath
        self._data = None
        self._offset = 0

    @property
    def name(self) -> str:
        return f"File({self._filepath.name})"

    def configure(self, config: CaptureConfig) -> None:
        self._data = np.fromfile(self._filepath, dtype=np.complex64)
        self._offset = 0
        logger.info(f"Loaded {len(self._data)} samples from {self._filepath}")

    def capture(self, n_samples: int) -> np.ndarray:
        if self._data is None:
            raise RuntimeError("File not loaded")
        end = min(self._offset + n_samples, len(self._data))
        chunk = self._data[self._offset:end]
        self._offset = end
        if len(chunk) < n_samples:
            # Wrap around
            self._offset = 0
            remaining = n_samples - len(chunk)
            chunk = np.concatenate([chunk, self._data[:remaining]])
            self._offset = remaining
        return chunk

    def close(self) -> None:
        self._data = None


class SimulatedBackend(SdrBackend):
    """Simulated SDR using IQ simulator for testing."""

    def __init__(self, snr_db: float = 15.0, seed: int = 42):
        self._snr_db = snr_db
        self._rng = np.random.default_rng(seed)
        self._config = None

    @property
    def name(self) -> str:
        return "Simulated"

    def configure(self, config: CaptureConfig) -> None:
        self._config = config
        logger.info(f"Simulated SDR: {config.sample_rate_hz/1e6:.1f} MS/s, "
                     f"SNR={self._snr_db} dB")

    def capture(self, n_samples: int) -> np.ndarray:
        from .iq_simulator import generate_ofdm_frame, add_awgn, OfdmConfig
        ofdm_cfg = OfdmConfig(sample_rate=self._config.sample_rate_hz)
        signal = generate_ofdm_frame(ofdm_cfg)
        # Repeat to fill n_samples
        repeats = (n_samples // len(signal)) + 1
        signal = np.tile(signal, repeats)[:n_samples]
        return add_awgn(signal, self._snr_db)

    def close(self) -> None:
        self._config = None


# ── High-level capture interface ───────────────────────────────────────

@dataclass
class CaptureResult:
    """Result of an IQ capture."""
    samples: np.ndarray
    config: CaptureConfig
    backend_name: str
    timestamp_unix: float
    duration_actual_s: float
    n_samples: int


def capture_iq(
    config: CaptureConfig,
    backend: SdrBackend | None = None,
) -> CaptureResult:
    """High-level IQ capture function.

    If no backend specified, uses SimulatedBackend for testing.

    Args:
        config: Capture configuration.
        backend: SDR backend to use.

    Returns:
        CaptureResult with IQ samples.
    """
    if backend is None:
        backend = SimulatedBackend()

    backend.configure(config)

    n_samples = int(config.sample_rate_hz * config.duration_s)
    t_start = time.time()

    try:
        samples = backend.capture(n_samples)
    finally:
        backend.close()

    t_end = time.time()

    return CaptureResult(
        samples=samples,
        config=config,
        backend_name=backend.name,
        timestamp_unix=t_start,
        duration_actual_s=t_end - t_start,
        n_samples=len(samples),
    )


def detect_backend() -> SdrBackend:
    """Auto-detect available SDR hardware.

    Returns the first available backend in priority order:
    USRP > RTL-SDR > Simulated
    """
    # Try USRP
    try:
        import uhd  # noqa: F401
        logger.info("USRP UHD library detected")
        return UsrpBackend()
    except ImportError:
        pass

    # Try RTL-SDR
    try:
        import rtlsdr  # noqa: F401
        logger.info("RTL-SDR library detected")
        return RtlSdrBackend()
    except ImportError:
        pass

    logger.warning("No SDR hardware found — using simulated backend")
    return SimulatedBackend()
