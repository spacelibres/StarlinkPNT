"""Tests for orbit/spacetrack.py — SpaceTrackClient and utilities."""

import pytest
from datetime import datetime
from starlink_pnt.orbit.spacetrack import SpaceTrackClient, tle_history_to_ephemeris


class TestSpaceTrackClientInit:
    def test_default_credentials_empty(self):
        client = SpaceTrackClient()
        assert client._authenticated is False

    def test_custom_credentials(self):
        client = SpaceTrackClient(identity="user@test.com", password="pass123")
        assert client.identity == "user@test.com"
        assert client.password == "pass123"

    def test_authenticate_requires_credentials(self):
        client = SpaceTrackClient(identity="", password="")
        with pytest.raises(ValueError, match="credentials required"):
            client.authenticate()


class TestTleHistoryToEphemeris:
    def test_empty_records(self):
        assert tle_history_to_ephemeris([]) == []

    def test_valid_records(self):
        records = [
            {
                "EPOCH": "2024-03-08T12:00:00Z",
                "TLE_LINE1": "1 44713U 19074A   24068.50 .00001 00000-0 12345-4 0  9991",
                "TLE_LINE2": "2 44713  53.05 200.12 0001234 100.12 260.12 15.063 12345",
            },
            {
                "EPOCH": "2024-03-09T12:00:00Z",
                "TLE_LINE1": "1 44713U 19074A   24069.50 .00001 00000-0 12345-4 0  9992",
                "TLE_LINE2": "2 44713  53.05 200.12 0001234 100.12 260.12 15.063 12346",
            },
        ]
        result = tle_history_to_ephemeris(records)
        assert len(result) == 2
        epoch, l1, l2 = result[0]
        assert isinstance(epoch, datetime)
        assert l1.startswith("1 ")
        assert l2.startswith("2 ")

    def test_skips_incomplete_records(self):
        records = [
            {"EPOCH": "2024-03-08T12:00:00Z", "TLE_LINE1": "1 44713", "TLE_LINE2": ""},
            {"EPOCH": "", "TLE_LINE1": "1 44713", "TLE_LINE2": "2 44713"},
            {"FOO": "bar"},
        ]
        result = tle_history_to_ephemeris(records)
        assert len(result) == 0

    def test_epoch_timezone_aware(self):
        records = [
            {
                "EPOCH": "2024-03-08T12:00:00Z",
                "TLE_LINE1": "1 44713U 19074A   24068.50 .00001 00000-0 12345-4 0  9991",
                "TLE_LINE2": "2 44713  53.05 200.12 0001234 100.12 260.12 15.063 12345",
            },
        ]
        result = tle_history_to_ephemeris(records)
        assert result[0][0].tzinfo is not None
