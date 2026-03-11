"""Tests for gnss/ntrip.py — NTRIP client helpers and dataclasses."""

from starlink_pnt.gnss.ntrip import (
    NtripMountpoint,
    RtcmMessage,
    describe_rtcm_message,
    decode_station_arp,
    _build_gga,
    NtripClient,
    NORWEGIAN_CORS,
)


class TestNtripMountpoint:
    def test_default_values(self):
        mp = NtripMountpoint(name="CPOS", identifier="CPOS_RTCM32_GREC", format="RTCM 3.2")
        assert mp.country == "NOR"
        assert mp.nmea_required is True
        assert mp.lat == 0.0


class TestRtcmMessage:
    def test_creation(self):
        msg = RtcmMessage(msg_type=1005, length=19, data=b"\x00" * 19)
        assert msg.msg_type == 1005
        assert msg.length == 19
        assert msg.timestamp is not None


class TestDescribeRtcmMessage:
    def test_known_type(self):
        assert "Station ARP" in describe_rtcm_message(1005)

    def test_gps_observations(self):
        assert "GPS" in describe_rtcm_message(1004)

    def test_unknown(self):
        desc = describe_rtcm_message(9999)
        assert "Unknown" in desc or "9999" in desc

    def test_msm7(self):
        assert "MSM7" in describe_rtcm_message(1077)


class TestDecodeStationArp:
    def test_too_short(self):
        assert decode_station_arp(b"\x00" * 5) is None

    def test_minimal_payload(self):
        # 19 bytes of zeros → should return something (station_id 0)
        result = decode_station_arp(b"\x00" * 19)
        assert result is not None
        assert "station_id" in result


class TestBuildGga:
    def test_oslo_gga(self):
        gga = _build_gga(59.92, 10.79)
        assert gga.startswith("$GPGGA,")
        assert "*" in gga  # checksum present

    def test_southern_hemisphere(self):
        gga = _build_gga(-33.86, 151.2)
        assert ",S," in gga
        assert ",E," in gga

    def test_western_hemisphere(self):
        gga = _build_gga(40.71, -74.0)
        assert ",N," in gga
        assert ",W," in gga

    def test_checksum_format(self):
        gga = _build_gga(0, 0)
        # Checksum is 2 hex digits after *
        assert len(gga.split("*")[1]) == 2


class TestNorwegianCORS:
    def test_oslo_exists(self):
        assert "OSLO" in NORWEGIAN_CORS
        assert NORWEGIAN_CORS["OSLO"]["lat"] > 59

    def test_all_have_required_keys(self):
        for name, info in NORWEGIAN_CORS.items():
            assert "lat" in info
            assert "lon" in info
            assert "name" in info


class TestNtripClientInit:
    def test_default_host(self):
        client = NtripClient()
        assert client.host == "cpos.kartverket.no"
        assert client.port == 2101
