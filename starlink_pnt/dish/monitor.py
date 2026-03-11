"""Starlink dish gRPC monitor.

Connects to the Starlink dish's local gRPC interface to extract:
- Dish status (online, booting, searching, etc.)
- SNR, downlink/uplink throughput
- Obstruction fraction and map
- GPS coordinates (if available)
- Satellite connection info
- Pop ping latency and drop rate

Uses the yagrc library for simplified gRPC reflection-based access,
or falls back to a raw gRPC channel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging

logger = logging.getLogger(__name__)

DISH_ADDRESS = "192.168.100.1:9200"


@dataclass
class DishStatus:
    """Snapshot of Starlink dish telemetry."""

    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    device_id: str = ""
    hardware_version: str = ""
    software_version: str = ""
    state: str = "UNKNOWN"
    uptime_s: float = 0.0
    snr: float = 0.0
    downlink_throughput_bps: float = 0.0
    uplink_throughput_bps: float = 0.0
    pop_ping_latency_ms: float = 0.0
    pop_ping_drop_rate: float = 0.0
    obstruction_fraction: float = 0.0
    obstruction_valid_s: float = 0.0
    currently_obstructed: bool = False
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None

    def to_dict(self) -> dict:
        d = {
            "timestamp": self.timestamp.isoformat(),
            "device_id": self.device_id,
            "hardware_version": self.hardware_version,
            "software_version": self.software_version,
            "state": self.state,
            "uptime_s": self.uptime_s,
            "snr": self.snr,
            "downlink_throughput_bps": self.downlink_throughput_bps,
            "uplink_throughput_bps": self.uplink_throughput_bps,
            "pop_ping_latency_ms": self.pop_ping_latency_ms,
            "pop_ping_drop_rate": self.pop_ping_drop_rate,
            "obstruction_fraction": self.obstruction_fraction,
            "obstruction_valid_s": self.obstruction_valid_s,
            "currently_obstructed": self.currently_obstructed,
        }
        if self.latitude is not None:
            d["latitude"] = self.latitude
            d["longitude"] = self.longitude
            d["altitude_m"] = self.altitude_m
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class DishMonitor:
    """Monitor for Starlink dish via gRPC."""

    def __init__(self, address: str = DISH_ADDRESS):
        self.address = address
        self._channel = None
        self._stub = None

    def connect(self) -> bool:
        """Establish gRPC connection to dish."""
        try:
            import grpc
            self._channel = grpc.insecure_channel(self.address)
            # Try to load Starlink proto via yagrc reflection
            try:
                from yagrc import reflector as yagrc_ref
                self._reflector = yagrc_ref.GrpcReflectionClient()
                self._reflector.load_protocols(self._channel, symbols=["SpaceX.API.Device.Device"])
                self._stub = self._reflector.service_stub_class("SpaceX.API.Device.Device")(self._channel)
                logger.info("Connected to dish via yagrc reflection at %s", self.address)
            except ImportError:
                logger.warning("yagrc not available; using raw gRPC channel")
                self._stub = None
            return True
        except Exception as e:
            logger.error("Failed to connect to dish at %s: %s", self.address, e)
            return False

    def disconnect(self):
        """Close gRPC channel."""
        if self._channel:
            self._channel.close()
            self._channel = None
            self._stub = None

    def get_status(self) -> DishStatus | None:
        """Fetch current dish status."""
        if self._stub is None:
            logger.error("Not connected to dish")
            return None

        try:
            request = self._reflector.message_class("SpaceX.API.Device.Request")()
            request.get_status.SetInParent()
            response = self._stub.Handle(request)

            ds = response.dish_get_status
            status = DishStatus(
                device_id=getattr(response.api_version, "device_id", ""),
                hardware_version=ds.device_info.hardware_version if hasattr(ds, "device_info") else "",
                software_version=ds.device_info.software_version if hasattr(ds, "device_info") else "",
                state=str(ds.state) if hasattr(ds, "state") else "UNKNOWN",
                uptime_s=ds.device_state.uptime_s if hasattr(ds, "device_state") else 0,
                snr=ds.snr if hasattr(ds, "snr") else 0.0,
                downlink_throughput_bps=ds.downlink_throughput_bps if hasattr(ds, "downlink_throughput_bps") else 0,
                uplink_throughput_bps=ds.uplink_throughput_bps if hasattr(ds, "uplink_throughput_bps") else 0,
                pop_ping_latency_ms=ds.pop_ping_latency_ms if hasattr(ds, "pop_ping_latency_ms") else 0,
                pop_ping_drop_rate=ds.pop_ping_drop_rate if hasattr(ds, "pop_ping_drop_rate") else 0,
                obstruction_fraction=ds.obstruction_stats.fraction_obstructed if hasattr(ds, "obstruction_stats") else 0,
                currently_obstructed=ds.obstruction_stats.currently_obstructed if hasattr(ds, "obstruction_stats") else False,
            )

            # GPS if available
            if hasattr(ds, "gps_stats") and ds.gps_stats.latitude != 0:
                status.latitude = ds.gps_stats.latitude
                status.longitude = ds.gps_stats.longitude
                status.altitude_m = ds.gps_stats.altitude

            return status

        except Exception as e:
            logger.error("Failed to fetch dish status: %s", e)
            return None

    def get_obstruction_map(self) -> np.ndarray | None:
        """Fetch obstruction map (12x12 grid, normalized 0-1)."""
        if self._stub is None:
            return None

        try:
            request = self._reflector.message_class("SpaceX.API.Device.Request")()
            request.get_status.SetInParent()
            response = self._stub.Handle(request)

            obs = response.dish_get_status.obstruction_stats
            if hasattr(obs, "wedge_abs_fraction_obstructed"):
                data = list(obs.wedge_abs_fraction_obstructed)
                return np.array(data)
            return None
        except Exception:
            return None

    def stream_status(self, interval_s: float = 1.0):
        """Generator that yields DishStatus at regular intervals."""
        import time
        while True:
            status = self.get_status()
            if status:
                yield status
            time.sleep(interval_s)


# Keep numpy import optional for this module
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore
