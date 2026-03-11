"""Tests for troposphere model."""

from starlink_pnt.gnss.troposphere import (
    niell_dry_mapping,
    niell_wet_mapping,
    compute_slant_delay,
    scale_ztd_gnss_to_ku,
)


class TestNiellDryMapping:
    """Test Niell hydrostatic mapping function."""

    def test_zenith_is_one(self):
        """Mapping function at zenith (90°) should be ≈ 1.0."""
        mf = niell_dry_mapping(90.0, 60.0, 1)
        assert abs(mf - 1.0) < 0.01

    def test_low_elevation_larger(self):
        """Lower elevation → larger mapping function."""
        mf_high = niell_dry_mapping(60.0, 60.0, 180)
        mf_low = niell_dry_mapping(15.0, 60.0, 180)
        assert mf_low > mf_high

    def test_positive(self):
        """Mapping function should always be positive."""
        for elev in [5, 10, 30, 45, 60, 90]:
            mf = niell_dry_mapping(float(elev), 60.0, 100)
            assert mf > 0

    def test_monotonic(self):
        """Should decrease monotonically with elevation."""
        elevations = [10, 20, 30, 45, 60, 75, 90]
        mfs = [niell_dry_mapping(float(e), 60.0, 100) for e in elevations]
        for i in range(len(mfs) - 1):
            assert mfs[i] > mfs[i + 1]


class TestNiellWetMapping:
    """Test Niell wet mapping function."""

    def test_zenith_is_one(self):
        mf = niell_wet_mapping(90.0, 60.0)
        assert abs(mf - 1.0) < 0.01

    def test_low_elevation_larger(self):
        mf_high = niell_wet_mapping(60.0, 60.0)
        mf_low = niell_wet_mapping(15.0, 60.0)
        assert mf_low > mf_high


class TestComputeSlantDelay:
    """Test slant delay computation."""

    def test_zenith_equals_ztd(self):
        """At zenith, slant delay ≈ ZTD."""
        ztd = 2.3  # Typical value [m]
        slant = compute_slant_delay(ztd, 90.0, 60.0, doy=180)
        assert abs(slant - ztd) < 0.05  # Within 5 cm

    def test_low_elevation_amplified(self):
        """Slant delay at low elevation should be >> ZTD."""
        ztd = 2.3
        slant_zenith = compute_slant_delay(ztd, 90.0, 60.0)
        slant_10deg = compute_slant_delay(ztd, 10.0, 60.0)
        assert slant_10deg > slant_zenith * 3  # 10° → ~5.5× amplification

    def test_realistic_range(self):
        """Typical slant delay should be 2–15 m for 10–90° elevation."""
        ztd = 2.3
        for elev in [10, 20, 30, 45, 60, 90]:
            slant = compute_slant_delay(ztd, float(elev), 60.0, doy=180)
            assert 2.0 < slant < 20.0, f"Slant delay {slant:.2f} m at {elev}°"


class TestScaleZtdToKu:
    """Test GNSS → Ku-band ZTD scaling."""

    def test_approximately_unity(self):
        """Troposphere is non-dispersive → Ku ≈ GNSS at 1:1."""
        ztd_gnss = 2.3
        ztd_ku = scale_ztd_gnss_to_ku(ztd_gnss)
        assert abs(ztd_ku - ztd_gnss) < 0.1  # Within 10 cm

    def test_zero(self):
        assert scale_ztd_gnss_to_ku(0.0) == 0.0
