"""Tests for ionosphere model."""

from starlink_pnt.gnss.ionosphere import (
    iono_delay_m,
    obliquity_factor,
    slant_iono_delay_m,
    iono_delay_difference,
    typical_ku_iono_delay,
)


class TestIonoDelay:
    """Test ionospheric delay computation."""

    def test_positive(self):
        assert iono_delay_m(20.0, 1575.42e6) > 0

    def test_zero_tec(self):
        assert iono_delay_m(0.0, 1575.42e6) == 0.0

    def test_higher_freq_lower_delay(self):
        """Delay ∝ 1/f² → Ku-band << L-band."""
        d_l1 = iono_delay_m(20.0, 1575.42e6)
        d_ku = iono_delay_m(20.0, 11.325e9)
        assert d_ku < d_l1 / 40  # Ku ~51× higher freq → ~2600× smaller delay

    def test_l1_typical_range(self):
        """1 TECU at L1 should be ~0.162 m (standard GNSS value)."""
        delay = iono_delay_m(1.0, 1575.42e6)
        assert 0.15 < delay < 0.17

    def test_proportional_to_tec(self):
        d10 = iono_delay_m(10.0, 1e9)
        d20 = iono_delay_m(20.0, 1e9)
        assert abs(d20 / d10 - 2.0) < 1e-10


class TestObliquityFactor:
    """Test ionospheric mapping function."""

    def test_zenith_is_one(self):
        M = obliquity_factor(90.0)
        assert abs(M - 1.0) < 0.01

    def test_low_elevation_larger(self):
        M_high = obliquity_factor(60.0)
        M_low = obliquity_factor(10.0)
        assert M_low > M_high

    def test_30deg_typical(self):
        """At 30° elevation, obliquity ≈ 1.7."""
        M = obliquity_factor(30.0)
        assert 1.5 < M < 2.0

    def test_monotonic(self):
        elevs = [5, 10, 20, 30, 45, 60, 75, 90]
        Ms = [obliquity_factor(float(e)) for e in elevs]
        for i in range(len(Ms) - 1):
            assert Ms[i] > Ms[i + 1]


class TestSlantIonoDelay:
    """Test combined slant ionospheric delay."""

    def test_zenith_equals_vertical(self):
        vtec = 20.0
        freq = 11.325e9
        d_vert = iono_delay_m(vtec, freq)
        d_slant = slant_iono_delay_m(vtec, 90.0, freq)
        assert abs(d_slant - d_vert) < 0.001

    def test_low_elev_amplified(self):
        d_high = slant_iono_delay_m(20.0, 60.0, 11.325e9)
        d_low = slant_iono_delay_m(20.0, 15.0, 11.325e9)
        assert d_low > d_high * 1.5


class TestIonoDelayDifference:
    """Test dual-frequency ionosphere difference."""

    def test_same_freq_zero(self):
        diff = iono_delay_difference(20.0, 30.0, 1e9, 1e9)
        assert abs(diff) < 1e-12

    def test_sign(self):
        """Lower frequency has larger delay → positive difference."""
        diff = iono_delay_difference(20.0, 30.0, 1e9, 2e9)
        assert diff > 0


class TestTypicalKuDelay:
    """Test reference value computation."""

    def test_returns_dict(self):
        r = typical_ku_iono_delay()
        for key in ["vtec_tecu", "obliquity_factor", "l1_slant_m", "ku_slant_m"]:
            assert key in r

    def test_ku_much_smaller_than_l1(self):
        r = typical_ku_iono_delay()
        assert r["ku_slant_m"] < r["l1_slant_m"] / 40
