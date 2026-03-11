"""Tests for validation framework."""

import numpy as np
from starlink_pnt.validation import (
    validate_doppler_prediction,
    validate_range_prediction,
    tle_age_error_model,
    validate_tle_freshness,
)
from datetime import datetime, timezone, timedelta


class TestValidateDoppler:
    """Test Doppler validation."""

    def test_perfect_prediction(self):
        """Identical predicted/observed → zero residuals."""
        pred = np.linspace(-50e3, 50e3, 100)
        result = validate_doppler_prediction(pred, pred)
        assert result.rms < 1e-6
        assert abs(result.mean_bias) < 1e-6

    def test_constant_bias(self):
        """Constant bias should show in mean_bias."""
        pred = np.linspace(-50e3, 50e3, 100)
        obs = pred + 100.0  # 100 Hz bias
        result = validate_doppler_prediction(pred, obs)
        # residuals = predicted - observed, so bias = -100
        assert abs(result.mean_bias + 100.0) < 1.0

    def test_result_fields(self):
        pred = np.array([1.0, 2.0, 3.0])
        obs = np.array([1.1, 2.2, 3.3])
        result = validate_doppler_prediction(pred, obs)
        assert "Doppler" in result.metric_name
        assert result.n_points == 3
        assert result.unit == "Hz"


class TestValidateRange:
    """Test range validation."""

    def test_perfect(self):
        pred = np.array([550e3, 600e3, 700e3])
        result = validate_range_prediction(pred, pred)
        assert result.rms < 1e-6

    def test_rms_correct(self):
        pred = np.array([100.0, 200.0, 300.0])
        obs = np.array([101.0, 201.0, 301.0])
        result = validate_range_prediction(pred, obs)
        assert abs(result.rms - 1.0) < 1e-10


class TestTleAgeErrorModel:
    """Test TLE age → position error model."""

    def test_zero_age(self):
        """Fresh TLE should have bounded base error."""
        assert tle_age_error_model(0.0) < 200.0  # Base error ~100m

    def test_monotonic(self):
        """Older TLE → larger error."""
        errors = [tle_age_error_model(h) for h in [0, 6, 12, 24, 48]]
        for i in range(len(errors) - 1):
            assert errors[i] <= errors[i + 1]

    def test_24h_realistic(self):
        """24h old TLE should have ~1-3 km error."""
        err = tle_age_error_model(24.0)
        assert 100 < err < 10_000  # 0.1–10 km range


class TestValidateTleFreshness:
    """Test TLE freshness assessment."""

    def test_fresh_tle(self):
        now = datetime.now(timezone.utc)
        tle_epoch = now - timedelta(hours=1)
        result = validate_tle_freshness(tle_epoch, now)
        assert result["quality"] in ("excellent", "good")
        assert result["age_hours"] < 2.0

    def test_stale_tle(self):
        now = datetime.now(timezone.utc)
        tle_epoch = now - timedelta(days=3)
        result = validate_tle_freshness(tle_epoch, now)
        assert result["quality"] not in ("excellent", "good")
        assert result["age_hours"] > 70.0
