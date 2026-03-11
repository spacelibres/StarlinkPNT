"""Tests for orbit/tle.py — TLE parsing and management."""

from starlink_pnt.orbit.tle import (
    parse_tle_file,
    extract_norad_id,
    extract_starlink_number,
    get_latest_tle,
)

SAMPLE_3LE = """STARLINK-1007
1 44713U 19074A   24068.50000000  .00001234  00000-0  12345-4 0  9991
2 44713  53.0536 200.1234 0001234 100.1234 260.1234 15.06300000 12345
STARLINK-1008
1 44714U 19074B   24068.50000000  .00001234  00000-0  12345-4 0  9992
2 44714  53.0536 200.1234 0001234 100.1234 260.1234 15.06300000 12346
"""


class TestParseTleFile:
    def test_parse_two_entries(self, tmp_path):
        f = tmp_path / "test.tle"
        f.write_text(SAMPLE_3LE, encoding="utf-8")
        entries = parse_tle_file(f)
        assert len(entries) == 2

    def test_entry_structure(self, tmp_path):
        f = tmp_path / "test.tle"
        f.write_text(SAMPLE_3LE, encoding="utf-8")
        entries = parse_tle_file(f)
        name, l1, l2 = entries[0]
        assert name == "STARLINK-1007"
        assert l1.startswith("1 ")
        assert l2.startswith("2 ")

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.tle"
        f.write_text("", encoding="utf-8")
        assert parse_tle_file(f) == []

    def test_incomplete_entry(self, tmp_path):
        f = tmp_path / "bad.tle"
        f.write_text("STARLINK-1\n1 44713U 19074A\n", encoding="utf-8")
        assert parse_tle_file(f) == []


class TestExtractNoradId:
    def test_sample_line1(self):
        assert extract_norad_id("1 44713U 19074A   24068.50000000  .00001234  00000-0  12345-4 0  9991") == 44713

    def test_five_digit_id(self):
        assert extract_norad_id("1 99999U 24001A   24068.50000000  .00000000  00000-0  00000-0 0  9999") == 99999


class TestExtractStarlinkNumber:
    def test_standard_name(self):
        assert extract_starlink_number("STARLINK-1007") == 1007

    def test_lowercase(self):
        assert extract_starlink_number("starlink-2345") == 2345

    def test_non_starlink(self):
        assert extract_starlink_number("ISS (ZARYA)") is None

    def test_with_prefix(self):
        assert extract_starlink_number("0 STARLINK-5678") == 5678


class TestGetLatestTle:
    def test_no_directory(self, tmp_path):
        result = get_latest_tle(tmp_path / "nonexistent")
        assert result is None

    def test_empty_directory(self, tmp_path):
        tle_dir = tmp_path / "tle"
        tle_dir.mkdir()
        assert get_latest_tle(tle_dir) is None

    def test_finds_latest(self, tmp_path):
        tle_dir = tmp_path / "tle"
        tle_dir.mkdir()
        (tle_dir / "starlink_20240101_000000.tle").write_text("old")
        (tle_dir / "starlink_20240301_000000.tle").write_text("new")
        result = get_latest_tle(tle_dir)
        assert result.name == "starlink_20240301_000000.tle"
