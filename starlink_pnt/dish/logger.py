"""Dish telemetry logger — records DishStatus snapshots to JSON-lines file.

Usage:
    logger = DishLogger(output_dir="data/dish")
    logger.start(interval_s=1.0, duration_s=3600)

Or from CLI:
    slpnt dish-log --duration 3600 --interval 1.0
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from ..core import DATA_DIR

logger = logging.getLogger(__name__)

DISH_LOG_DIR = DATA_DIR / "dish"


class DishLogger:
    """Records Starlink dish telemetry to timestamped JSON-lines files."""

    def __init__(
        self,
        output_dir: Path | None = None,
        address: str = "192.168.100.1:9200",
    ):
        self.output_dir = output_dir or DISH_LOG_DIR
        self.address = address
        self._monitor = None

    def _ensure_monitor(self):
        if self._monitor is None:
            from .monitor import DishMonitor
            self._monitor = DishMonitor(self.address)
            if not self._monitor.connect():
                raise ConnectionError(f"Cannot connect to dish at {self.address}")

    def log_once(self) -> dict | None:
        """Fetch and return one status snapshot as dict."""
        self._ensure_monitor()
        status = self._monitor.get_status()
        if status:
            return status.to_dict()
        return None

    def start(
        self,
        interval_s: float = 1.0,
        duration_s: float = 3600.0,
        callback=None,
    ) -> Path:
        """Record dish telemetry for a duration.

        Args:
            interval_s: Sampling interval [s].
            duration_s: Total recording duration [s]. 0 = indefinite.
            callback: Optional callable(dict) called per sample.

        Returns:
            Path to the output .jsonl file.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / f"dish_{timestamp}.jsonl"

        self._ensure_monitor()

        n_samples = 0
        t_start = time.monotonic()

        logger.info(f"Logging dish telemetry to {filepath} (interval={interval_s}s)")

        with open(filepath, "w", encoding="utf-8") as f:
            while True:
                elapsed = time.monotonic() - t_start
                if duration_s > 0 and elapsed >= duration_s:
                    break

                status = self._monitor.get_status()
                if status:
                    record = status.to_dict()
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                    n_samples += 1

                    if callback:
                        callback(record)

                time.sleep(interval_s)

        logger.info(f"Recorded {n_samples} samples to {filepath}")
        return filepath

    def close(self):
        if self._monitor:
            self._monitor.disconnect()
            self._monitor = None


def load_dish_log(filepath: Path) -> list[dict]:
    """Load dish telemetry from JSON-lines file."""
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def analyze_dish_log(records: list[dict]) -> dict:
    """Compute summary statistics from dish log records.

    Returns dict with: n_samples, duration_s, mean/std of key metrics.
    """
    import numpy as np

    if not records:
        return {"n_samples": 0}

    snrs = [r.get("snr", 0) for r in records]
    latencies = [r.get("pop_ping_latency_ms", 0) for r in records]
    dl_bps = [r.get("downlink_throughput_bps", 0) for r in records]
    drop_rates = [r.get("pop_ping_drop_rate", 0) for r in records]

    # Duration from timestamps
    try:
        t0 = datetime.fromisoformat(records[0]["timestamp"])
        t1 = datetime.fromisoformat(records[-1]["timestamp"])
        duration_s = (t1 - t0).total_seconds()
    except (KeyError, ValueError):
        duration_s = len(records)

    return {
        "n_samples": len(records),
        "duration_s": duration_s,
        "snr_mean": float(np.mean(snrs)),
        "snr_std": float(np.std(snrs)),
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_std_ms": float(np.std(latencies)),
        "throughput_mean_mbps": float(np.mean(dl_bps)) / 1e6,
        "drop_rate_mean": float(np.mean(drop_rates)),
    }
