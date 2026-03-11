"""Live spectrum monitor — streaming PSD/waterfall from SDR.

Runs a background capture thread that periodically grabs IQ buffers
from the configured SDR backend, computes PSD + waterfall + detection,
and updates shared state that the dashboard (or CLI) can poll.

Thread-safe via a simple lock + deque ring buffer.
"""

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from starlink_pnt.signal.sdr_capture import CaptureConfig, capture_iq, detect_backend
from starlink_pnt.signal.spectrum import compute_psd, compute_waterfall, find_peaks, SpectrumResult, PeakInfo
from starlink_pnt.signal.detector import scan_for_starlink, DetectionResult

logger = logging.getLogger(__name__)


@dataclass
class MonitorSnapshot:
    """A single monitoring snapshot (one capture cycle)."""

    timestamp: str
    psd_freqs_hz: np.ndarray
    psd_power_dbfs: np.ndarray
    noise_floor_db: float
    peak_power_db: float
    snr_db: float
    peaks: list[dict] = field(default_factory=list)
    detection: DetectionResult | None = None
    waterfall_freqs_hz: np.ndarray | None = None
    waterfall_times_s: np.ndarray | None = None
    waterfall_power_dbfs: np.ndarray | None = None
    n_samples: int = 0
    capture_duration_s: float = 0.0


@dataclass
class MonitorConfig:
    """Live monitor configuration."""

    capture_config: CaptureConfig = field(default_factory=CaptureConfig)
    update_interval_s: float = 1.0
    nfft: int = 4096
    history_size: int = 60
    enable_detection: bool = True
    enable_waterfall: bool = True
    min_snr_db: float = 6.0


class LiveMonitor:
    """Thread-based live spectrum monitor.

    Usage:
        monitor = LiveMonitor(config)
        monitor.start()
        ...
        snap = monitor.latest()  # get latest snapshot
        history = monitor.history()  # get all snapshots
        ...
        monitor.stop()
    """

    def __init__(self, config: MonitorConfig | None = None):
        self.config = config or MonitorConfig()
        self._lock = threading.Lock()
        self._snapshots: deque[MonitorSnapshot] = deque(
            maxlen=self.config.history_size
        )
        self._running = False
        self._thread: threading.Thread | None = None
        self._total_captures = 0
        self._total_signals = 0
        self._total_starlink = 0
        self._start_time: float | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Start the background capture thread."""
        if self._running:
            logger.warning("Monitor already running")
            return

        self._running = True
        self._start_time = time.monotonic()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("Live monitor started")

    def stop(self) -> None:
        """Stop the background capture thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info(
            f"Live monitor stopped: {self._total_captures} captures, "
            f"{self._total_signals} signals ({self._total_starlink} Starlink)"
        )

    def latest(self) -> MonitorSnapshot | None:
        """Get the most recent snapshot (thread-safe)."""
        with self._lock:
            return self._snapshots[-1] if self._snapshots else None

    def history(self) -> list[MonitorSnapshot]:
        """Get all snapshots (thread-safe copy)."""
        with self._lock:
            return list(self._snapshots)

    def stats(self) -> dict:
        """Get running statistics."""
        uptime = time.monotonic() - self._start_time if self._start_time else 0
        return {
            "running": self._running,
            "total_captures": self._total_captures,
            "total_signals": self._total_signals,
            "total_starlink": self._total_starlink,
            "history_size": len(self._snapshots),
            "uptime_s": round(uptime, 1),
        }

    def _capture_loop(self) -> None:
        """Background capture loop."""
        cfg = self.config
        while self._running:
            try:
                snap = self._do_capture(cfg)
                with self._lock:
                    self._snapshots.append(snap)
                self._total_captures += 1

                if snap.detection:
                    self._total_signals += len(snap.detection.signals)
                    self._total_starlink += sum(
                        1 for s in snap.detection.signals if s.is_starlink_candidate
                    )

            except Exception as e:
                logger.error(f"Capture error: {e}")

            # Wait for next cycle
            time.sleep(cfg.update_interval_s)

    def _do_capture(self, cfg: MonitorConfig) -> MonitorSnapshot:
        """Perform one capture + analysis cycle."""
        result = capture_iq(cfg.capture_config)
        iq = result.samples
        sr = cfg.capture_config.sample_rate_hz
        cf = cfg.capture_config.center_freq_hz

        # PSD
        spec = compute_psd(iq, sr, nfft=cfg.nfft, center_freq=cf)
        peaks = find_peaks(spec, min_snr_db=cfg.min_snr_db)

        peak_dicts = [
            {"freq_hz": p.freq_hz, "power_db": p.power_db,
             "snr_db": p.snr_db, "bandwidth_hz": p.bandwidth_hz}
            for p in peaks[:20]
        ]

        snap = MonitorSnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(),
            psd_freqs_hz=spec.freqs_hz,
            psd_power_dbfs=spec.power_dbfs,
            noise_floor_db=spec.noise_floor_db,
            peak_power_db=spec.peak_power_db,
            snr_db=spec.snr_db,
            peaks=peak_dicts,
            n_samples=result.n_samples,
            capture_duration_s=result.duration_actual_s,
        )

        # Waterfall (optional)
        if cfg.enable_waterfall:
            wf = compute_waterfall(iq, sr, nfft=min(cfg.nfft, 2048), center_freq=cf)
            snap.waterfall_freqs_hz = wf.freqs_hz
            snap.waterfall_times_s = wf.times_s
            snap.waterfall_power_dbfs = wf.power_dbfs

        # Detection (optional)
        if cfg.enable_detection:
            snap.detection = scan_for_starlink(
                iq, sr, center_freq=cf, min_snr_db=cfg.min_snr_db
            )

        return snap


def run_monitor_cli(
    config: MonitorConfig,
    duration_s: float = 0,
    quiet: bool = False,
) -> list[MonitorSnapshot]:
    """Run live monitor from CLI, printing updates to console.

    Args:
        config: Monitor configuration.
        duration_s: Run for this many seconds (0 = until Ctrl+C).
        quiet: Suppress per-cycle printing.

    Returns:
        List of all snapshots captured.
    """
    monitor = LiveMonitor(config)
    monitor.start()

    try:
        start = time.monotonic()
        while True:
            time.sleep(config.update_interval_s + 0.1)
            snap = monitor.latest()

            if snap and not quiet:
                n_peaks = len(snap.peaks)
                n_sl = 0
                if snap.detection:
                    n_sl = sum(
                        1 for s in snap.detection.signals if s.is_starlink_candidate
                    )
                logger.info(
                    f"[{snap.timestamp[11:19]}] "
                    f"NF={snap.noise_floor_db:.1f} dB  "
                    f"Peak={snap.peak_power_db:.1f} dB  "
                    f"SNR={snap.snr_db:.1f} dB  "
                    f"Peaks={n_peaks}  "
                    f"Starlink={n_sl}"
                )

            if duration_s > 0 and (time.monotonic() - start) >= duration_s:
                break
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()

    return monitor.history()
