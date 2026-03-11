"""Tests for dish/monitor.py — DishStatus dataclass and serialization."""

import json
from datetime import timezone
from starlink_pnt.dish.monitor import DishStatus


class TestDishStatus:
    def test_default_values(self):
        ds = DishStatus()
        assert ds.state == "UNKNOWN"
        assert ds.snr == 0.0
        assert ds.latitude is None

    def test_custom_values(self):
        ds = DishStatus(
            device_id="ut01234567-00000-00000-00",
            state="CONNECTED",
            snr=9.5,
            latitude=59.92,
            longitude=10.79,
            altitude_m=50.0,
        )
        assert ds.snr == 9.5
        assert ds.latitude == 59.92

    def test_to_dict_keys(self):
        ds = DishStatus()
        d = ds.to_dict()
        assert "timestamp" in d
        assert "snr" in d
        assert "state" in d
        # No GPS → no lat/lon in dict
        assert "latitude" not in d

    def test_to_dict_with_gps(self):
        ds = DishStatus(latitude=60.0, longitude=11.0, altitude_m=100.0)
        d = ds.to_dict()
        assert d["latitude"] == 60.0
        assert d["longitude"] == 11.0

    def test_to_json_valid(self):
        ds = DishStatus(state="CONNECTED", snr=8.0)
        j = ds.to_json()
        parsed = json.loads(j)
        assert parsed["state"] == "CONNECTED"
        assert parsed["snr"] == 8.0

    def test_timestamp_is_utc(self):
        ds = DishStatus()
        assert ds.timestamp.tzinfo == timezone.utc
