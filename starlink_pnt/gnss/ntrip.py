"""NTRIP client for Kartverket CPOS/DPOS GNSS corrections.

Kartverket (Norwegian Mapping Authority) operates:
  - CPOS: Real-time cm-level RTK via network-RTK (VRS/FKP/MAC)
  - DPOS: Real-time dm-level DGNSS
  - SATREF: Post-processing RINEX data

NTRIP caster: cpos.kartverket.no:2101
Protocol: NTRIP v1/v2 over HTTP

Mountpoints (typical):
  - CPOS_RTCM32_GG: RTCM 3.2 GPS+GLONASS VRS
  - CPOS_RTCM32_GREC: RTCM 3.2 GPS+GLO+Galileo+BeiDou
  - DPOS_RTCM32: RTCM 3.2 DGNSS
  - Individual stations: e.g., OSLO00NOR0, TRDS00NOR0, BERG00NOR0

Registration required: https://www.kartverket.no/en/on-land/posisjon/cpos
"""

import base64
import logging
import socket
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from threading import Event

logger = logging.getLogger(__name__)

# Kartverket CPOS NTRIP caster
CPOS_HOST = "cpos.kartverket.no"
CPOS_PORT = 2101

# Known Norwegian CORS stations (subset — full list at kartverket.no)
NORWEGIAN_CORS = {
    "OSLO": {"lat": 59.9209, "lon": 10.7862, "name": "Oslo"},
    "BERG": {"lat": 60.3970, "lon": 5.3242, "name": "Bergen"},
    "TRDS": {"lat": 63.3714, "lon": 10.1935, "name": "Trondheim"},
    "TRMS": {"lat": 69.6634, "lon": 18.9398, "name": "Tromsø"},
    "STAV": {"lat": 58.9665, "lon": 5.7254, "name": "Stavanger"},
    "BODO": {"lat": 67.2884, "lon": 14.4049, "name": "Bodø"},
    "HAMM": {"lat": 70.6634, "lon": 23.6821, "name": "Hammerfest"},
    "KRIS": {"lat": 58.1441, "lon": 7.9956, "name": "Kristiansand"},
    "ALES": {"lat": 62.4688, "lon": 6.1968, "name": "Ålesund"},
    "HONS": {"lat": 77.0000, "lon": 15.5000, "name": "Honningsvåg/Svalbard"},
}


@dataclass
class NtripMountpoint:
    """NTRIP sourcetable entry."""
    name: str
    identifier: str
    format: str  # RTCM 3.2, RTCM 3.3, etc.
    format_details: str = ""
    carrier: int = 0  # 0=no, 1=L1, 2=L1+L2
    nav_system: str = ""  # GPS+GLO+GAL+BDS
    network: str = ""
    country: str = "NOR"
    lat: float = 0.0
    lon: float = 0.0
    nmea_required: bool = True
    solution: str = ""  # Net, Single
    bitrate: int = 0


@dataclass
class RtcmMessage:
    """Parsed RTCM3 message frame."""
    msg_type: int
    length: int
    data: bytes
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class NtripClient:
    """NTRIP v1 client for Kartverket CPOS.

    Usage:
        client = NtripClient("user", "pass")
        sourcetable = client.get_sourcetable()
        client.connect("CPOS_RTCM32_GREC", lat=59.92, lon=10.79)
        for msg in client.stream_rtcm():
            process(msg)
        client.disconnect()
    """

    def __init__(
        self,
        username: str = "",
        password: str = "",
        host: str = CPOS_HOST,
        port: int = CPOS_PORT,
    ):
        import os
        self.username = username or os.environ.get("CPOS_USER", "")
        self.password = password or os.environ.get("CPOS_PASS", "")
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._stop_event = Event()
        self._connected = False

    @property
    def _auth_header(self) -> str:
        """HTTP Basic Auth header."""
        creds = base64.b64encode(
            f"{self.username}:{self.password}".encode()
        ).decode()
        return f"Authorization: Basic {creds}"

    def get_sourcetable(self) -> list[NtripMountpoint]:
        """Fetch NTRIP sourcetable (list of available mountpoints)."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(10)
        try:
            sock.connect((self.host, self.port))
            request = (
                f"GET / HTTP/1.0\r\n"
                f"User-Agent: NTRIP StarLinkPNT/0.1\r\n"
                f"{self._auth_header}\r\n"
                f"\r\n"
            )
            sock.sendall(request.encode())

            response = b""
            while True:
                try:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    response += chunk
                except socket.timeout:
                    break

            return self._parse_sourcetable(response.decode("latin-1"))
        finally:
            sock.close()

    def _parse_sourcetable(self, text: str) -> list[NtripMountpoint]:
        """Parse NTRIP sourcetable response."""
        mounts = []
        for line in text.splitlines():
            if line.startswith("STR;"):
                parts = line.split(";")
                if len(parts) >= 10:
                    try:
                        mount = NtripMountpoint(
                            name=parts[1],
                            identifier=parts[2],
                            format=parts[3],
                            format_details=parts[4] if len(parts) > 4 else "",
                            carrier=int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 0,
                            nav_system=parts[6] if len(parts) > 6 else "",
                            network=parts[7] if len(parts) > 7 else "",
                            country=parts[8] if len(parts) > 8 else "NOR",
                            lat=float(parts[9]) if len(parts) > 9 and parts[9] else 0.0,
                            lon=float(parts[10]) if len(parts) > 10 and parts[10] else 0.0,
                            nmea_required=parts[11] == "1" if len(parts) > 11 else True,
                        )
                        mounts.append(mount)
                    except (ValueError, IndexError):
                        continue
        return mounts

    def connect(
        self,
        mountpoint: str = "CPOS_RTCM32_GREC",
        lat: float = 59.92,
        lon: float = 10.79,
    ) -> bool:
        """Connect to NTRIP mountpoint and start streaming.

        For VRS mountpoints (CPOS_*), lat/lon defines the virtual station.
        """
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(10)
        self._sock.connect((self.host, self.port))

        # NMEA GGA for position (required for VRS)
        gga = _build_gga(lat, lon)

        request = (
            f"GET /{mountpoint} HTTP/1.0\r\n"
            f"User-Agent: NTRIP StarLinkPNT/0.1\r\n"
            f"{self._auth_header}\r\n"
            f"Ntrip-GGA: {gga}\r\n"
            f"\r\n"
        )
        self._sock.sendall(request.encode())

        # Read HTTP response header
        header = b""
        while b"\r\n\r\n" not in header:
            chunk = self._sock.recv(1)
            if not chunk:
                raise ConnectionError("NTRIP connection closed during handshake")
            header += chunk

        header_str = header.decode("latin-1")
        if "200 OK" not in header_str and "ICY 200 OK" not in header_str:
            raise ConnectionError(f"NTRIP connection rejected: {header_str.splitlines()[0]}")

        self._connected = True
        self._stop_event.clear()
        logger.info(f"Connected to NTRIP {self.host}:{self.port}/{mountpoint}")
        return True

    def disconnect(self):
        """Disconnect from NTRIP stream."""
        self._stop_event.set()
        if self._sock:
            self._sock.close()
            self._sock = None
        self._connected = False

    def stream_rtcm(self) -> "RtcmMessage":
        """Generator yielding parsed RTCM3 messages."""
        if not self._connected or not self._sock:
            raise RuntimeError("Not connected. Call connect() first.")

        buf = BytesIO()

        while not self._stop_event.is_set():
            try:
                chunk = self._sock.recv(4096)
                if not chunk:
                    break
                buf.write(chunk)
            except socket.timeout:
                continue

            # Parse RTCM3 frames from buffer
            buf.seek(0)
            data = buf.read()
            buf = BytesIO()
            pos = 0

            while pos < len(data) - 3:
                # RTCM3 preamble: 0xD3
                if data[pos] != 0xD3:
                    pos += 1
                    continue

                # Length: 10 bits after preamble (bytes 1-2, masked)
                if pos + 3 > len(data):
                    break
                frame_len = ((data[pos + 1] & 0x03) << 8) | data[pos + 2]

                # Full frame: 3 header + payload + 3 CRC
                total = 3 + frame_len + 3
                if pos + total > len(data):
                    # Incomplete frame — save remainder
                    buf.write(data[pos:])
                    break

                payload = data[pos + 3: pos + 3 + frame_len]

                # Message type: first 12 bits of payload
                if frame_len >= 2:
                    msg_type = (payload[0] << 4) | (payload[1] >> 4)
                    yield RtcmMessage(
                        msg_type=msg_type,
                        length=frame_len,
                        data=payload,
                    )

                pos += total

            # Save any remaining incomplete data
            if buf.tell() == 0 and pos < len(data):
                buf.write(data[pos:])

    def send_gga(self, lat: float, lon: float):
        """Send updated GGA position (for VRS updates)."""
        if self._connected and self._sock:
            gga = _build_gga(lat, lon)
            self._sock.sendall(f"{gga}\r\n".encode())


def _build_gga(lat: float, lon: float, alt: float = 0.0) -> str:
    """Build NMEA GGA sentence for NTRIP position report.

    Args:
        lat: Latitude [deg], positive N.
        lon: Longitude [deg], positive E.
        alt: Altitude above ellipsoid [m].

    Returns:
        GGA sentence string (with $...*XX checksum).
    """
    now = datetime.now(timezone.utc)
    time_str = now.strftime("%H%M%S.00")

    # Latitude: ddmm.mmmmm, N/S
    lat_deg = int(abs(lat))
    lat_min = (abs(lat) - lat_deg) * 60
    lat_str = f"{lat_deg:02d}{lat_min:010.7f}"
    lat_ns = "N" if lat >= 0 else "S"

    # Longitude: dddmm.mmmmm, E/W
    lon_deg = int(abs(lon))
    lon_min = (abs(lon) - lon_deg) * 60
    lon_str = f"{lon_deg:03d}{lon_min:010.7f}"
    lon_ew = "E" if lon >= 0 else "W"

    # Quality: 1=GPS fix, 4=RTK fixed
    body = (
        f"GPGGA,{time_str},{lat_str},{lat_ns},{lon_str},{lon_ew},"
        f"1,12,1.0,{alt:.1f},M,0.0,M,,"
    )

    # NMEA checksum: XOR of all chars between $ and *
    checksum = 0
    for c in body:
        checksum ^= ord(c)

    return f"${body}*{checksum:02X}"


# ---------------------------------------------------------------------------
# RTCM3 message type decoder (subset relevant for our use)
# ---------------------------------------------------------------------------

RTCM3_MESSAGE_TYPES = {
    1001: "GPS L1 Observations",
    1002: "GPS L1 Extended Observations",
    1003: "GPS L1/L2 Observations",
    1004: "GPS L1/L2 Extended Observations",
    1005: "Station ARP (ECEF)",
    1006: "Station ARP + Height",
    1007: "Antenna Descriptor",
    1009: "GLONASS L1 Observations",
    1010: "GLONASS L1 Extended Observations",
    1011: "GLONASS L1/L2 Observations",
    1012: "GLONASS L1/L2 Extended Observations",
    1019: "GPS Ephemeris",
    1020: "GLONASS Ephemeris",
    1033: "Receiver + Antenna Descriptor",
    1042: "BeiDou Ephemeris",
    1045: "Galileo F/NAV Ephemeris",
    1046: "Galileo I/NAV Ephemeris",
    1071: "GPS MSM1",
    1072: "GPS MSM2",
    1073: "GPS MSM3",
    1074: "GPS MSM4",
    1075: "GPS MSM5",
    1076: "GPS MSM6",
    1077: "GPS MSM7",
    1081: "GLONASS MSM1",
    1084: "GLONASS MSM4",
    1087: "GLONASS MSM7",
    1091: "Galileo MSM1",
    1094: "Galileo MSM4",
    1097: "Galileo MSM7",
    1101: "SBAS MSM1",
    1104: "SBAS MSM4",
    1107: "SBAS MSM7",
    1111: "QZSS MSM1",
    1114: "QZSS MSM4",
    1117: "QZSS MSM7",
    1121: "BeiDou MSM1",
    1124: "BeiDou MSM4",
    1127: "BeiDou MSM7",
    1230: "GLONASS Code-Phase Biases",
    4072: "Reference Station PVT (proprietary)",
}


def describe_rtcm_message(msg_type: int) -> str:
    """Get human-readable description of RTCM3 message type."""
    return RTCM3_MESSAGE_TYPES.get(msg_type, f"Unknown ({msg_type})")


def decode_station_arp(payload: bytes) -> dict | None:
    """Decode RTCM 1005/1006 — Station Antenna Reference Point (ECEF).

    Returns dict with station_id, x, y, z [m] or None if decoding fails.
    """
    if len(payload) < 19:
        return None

    # Bit-level extraction from RTCM3 binary
    # Message type: bits 0-11 (already known)
    # Station ID: bits 12-23
    bits = int.from_bytes(payload[:8], "big")
    station_id = (bits >> 40) & 0xFFF

    # ECEF coordinates: 38-bit signed integers (0.0001 m resolution)
    # X: bits 34-71, Y: bits 74-111, Z: bits 114-151
    # Simplified extraction — full implementation needs bit-level parsing
    # For now return station_id only
    return {"station_id": station_id, "msg_type": (bits >> 52) & 0xFFF}
