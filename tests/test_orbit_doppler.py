"""Tests for orbit/doppler.py — Doppler prediction."""

from starlink_pnt.core import C
from starlink_pnt.orbit.doppler import (
    doppler_to_range_rate,
    range_rate_to_doppler,
    max_doppler_starlink,
)


class TestDopplerConversions:
    def test_doppler_to_range_rate_zero(self):
        assert doppler_to_range_rate(0.0) == 0.0

    def test_range_rate_to_doppler_zero(self):
        assert range_rate_to_doppler(0.0) == 0.0

    def test_roundtrip_positive(self):
        rr = 1000.0  # 1 km/s receding
        doppler = range_rate_to_doppler(rr)
        rr_back = doppler_to_range_rate(doppler)
        assert abs(rr_back - rr) < 1e-6

    def test_roundtrip_negative(self):
        rr = -500.0  # approaching
        doppler = range_rate_to_doppler(rr)
        rr_back = doppler_to_range_rate(doppler)
        assert abs(rr_back - rr) < 1e-6

    def test_approaching_gives_positive_doppler(self):
        # Approaching → negative range rate → positive Doppler
        doppler = range_rate_to_doppler(-1000.0)
        assert doppler > 0

    def test_receding_gives_negative_doppler(self):
        doppler = range_rate_to_doppler(1000.0)
        assert doppler < 0

    def test_custom_frequency(self):
        freq = 1e9
        rr = 100.0
        doppler = range_rate_to_doppler(rr, freq_hz=freq)
        expected = -freq * rr / C
        assert abs(doppler - expected) < 1e-6


class TestMaxDoppler:
    def test_max_doppler_positive(self):
        assert max_doppler_starlink() > 0

    def test_max_doppler_ku_band_order_of_magnitude(self):
        # At Ku-band (~11.325 GHz), max Doppler ~ ±280 kHz
        d = max_doppler_starlink()
        assert 100e3 < d < 500e3

    def test_max_doppler_scales_with_frequency(self):
        d1 = max_doppler_starlink(freq_hz=10e9)
        d2 = max_doppler_starlink(freq_hz=20e9)
        assert abs(d2 / d1 - 2.0) < 0.01
