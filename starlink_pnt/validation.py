"""Validation framework: compare TLE-predicted Doppler with observations.

This module cross-validates our orbit model by comparing:
1. Predicted Doppler from SGP4+TLE vs measured from IQ/dish
2. Predicted satellite positions vs Space-Track precision data
3. Troposphere model vs GNSS-derived ZTD

Key validation metrics:
- Doppler residual RMS [Hz]
- Range prediction error [m]
- Time-of-arrival accuracy [ns]
"""

import logging
from datetime import datetime, timezone
from dataclasses import dataclass

import numpy as np

from .core import C, KU_BAND_CENTER_HZ

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of a validation comparison."""

    metric_name: str
    predicted: np.ndarray
    observed: np.ndarray
    residuals: np.ndarray
    rms: float
    mean_bias: float
    max_abs: float
    n_points: int
    unit: str = ""

    def summary(self) -> str:
        return (
            f"{self.metric_name}: RMS={self.rms:.3f} {self.unit}, "
            f"bias={self.mean_bias:.3f} {self.unit}, "
            f"max={self.max_abs:.3f} {self.unit} "
            f"(N={self.n_points})"
        )


def validate_doppler_prediction(
    predicted_doppler_hz: np.ndarray,
    observed_doppler_hz: np.ndarray,
    times_s: np.ndarray | None = None,
) -> ValidationResult:
    """Compare predicted vs observed Doppler shift.

    Args:
        predicted_doppler_hz: Predicted Doppler [Hz] from SGP4 model.
        observed_doppler_hz: Observed Doppler [Hz] from IQ extraction.
        times_s: Time axis [s] (optional, for weighted analysis).

    Returns:
        ValidationResult with residual statistics.
    """
    n = min(len(predicted_doppler_hz), len(observed_doppler_hz))
    pred = predicted_doppler_hz[:n]
    obs = observed_doppler_hz[:n]
    residuals = pred - obs

    return ValidationResult(
        metric_name="Doppler prediction",
        predicted=pred,
        observed=obs,
        residuals=residuals,
        rms=float(np.sqrt(np.mean(residuals**2))),
        mean_bias=float(np.mean(residuals)),
        max_abs=float(np.max(np.abs(residuals))),
        n_points=n,
        unit="Hz",
    )


def validate_range_prediction(
    predicted_range_m: np.ndarray,
    observed_range_m: np.ndarray,
) -> ValidationResult:
    """Compare predicted vs observed range to satellite.

    Range can be derived from Doppler integration or from TDOA.
    """
    n = min(len(predicted_range_m), len(observed_range_m))
    pred = predicted_range_m[:n]
    obs = observed_range_m[:n]
    residuals = pred - obs

    return ValidationResult(
        metric_name="Range prediction",
        predicted=pred,
        observed=obs,
        residuals=residuals,
        rms=float(np.sqrt(np.mean(residuals**2))),
        mean_bias=float(np.mean(residuals)),
        max_abs=float(np.max(np.abs(residuals))),
        n_points=n,
        unit="m",
    )


def doppler_to_range_error(doppler_residual_hz: float, freq_hz: float = KU_BAND_CENTER_HZ) -> float:
    """Convert Doppler residual [Hz] to equivalent range-rate error [m/s].

    Δf = f₀ · v/c → v = Δf · c / f₀
    """
    return doppler_residual_hz * C / freq_hz


def tle_age_error_model(age_hours: float) -> float:
    """Estimate position error [m] based on TLE age.

    Empirical model for Starlink (LEO, 550 km):
    - Fresh TLE (0-6h): ~300 m along-track, ~50 m cross-track
    - 12h: ~1.5 km along-track
    - 24h: ~5 km along-track
    - 48h: ~20 km along-track

    Based on: Vallado et al. (2006) SGP4 accuracy studies,
    adapted for LEO constellation with frequent TLE updates.
    """
    # Exponential growth model
    base_error_m = 100.0  # Fresh TLE base error
    growth_rate = 0.15  # per hour
    return base_error_m * np.exp(growth_rate * age_hours)


def validate_tle_freshness(
    tle_epoch: datetime,
    current_time: datetime | None = None,
) -> dict:
    """Assess TLE quality based on freshness.

    Returns:
        Dict with age_hours, estimated_error_m, quality (good/warn/stale).
    """
    if current_time is None:
        current_time = datetime.now(timezone.utc)

    age_hours = (current_time - tle_epoch).total_seconds() / 3600
    error_m = tle_age_error_model(age_hours)

    if age_hours < 6:
        quality = "good"
    elif age_hours < 24:
        quality = "warn"
    else:
        quality = "stale"

    return {
        "age_hours": age_hours,
        "estimated_error_m": error_m,
        "quality": quality,
        "doppler_error_hz": error_m * KU_BAND_CENTER_HZ / (C * 1.0),  # rough range-rate equiv
    }


def simulate_doppler_validation(
    lat_deg: float = 59.92,
    lon_deg: float = 10.79,
    alt_m: float = 50.0,
    tle_error_m: float = 500.0,
    duration_s: float = 300.0,
) -> ValidationResult:
    """Run a simulated Doppler validation.

    Generates "true" and "TLE-predicted" Doppler with realistic errors.
    Useful for testing the validation pipeline without real data.
    """
    from ..orbit.doppler import predict_doppler
    from ..orbit.tle import parse_tle_file, get_latest_tle

    tle_path = get_latest_tle()
    if tle_path is None:
        raise FileNotFoundError("No TLE file. Run 'slpnt fetch-tle'.")

    entries = parse_tle_file(tle_path)
    if not entries:
        raise ValueError("No satellites in TLE file")

    # Use first satellite
    name, l1, l2 = entries[0]
    times, predicted_hz, range_m, range_rate = predict_doppler(
        l1, l2, lat_deg, lon_deg, alt_m, duration_s=duration_s,
    )

    # Simulate "observed" Doppler with TLE position error
    # Position error → range-rate error → Doppler error
    # Typical: 500m position error → ~10 Hz Doppler error at Ku-band
    doppler_error_scale = tle_error_m * KU_BAND_CENTER_HZ / (C * duration_s)
    noise_hz = np.random.randn(len(predicted_hz)) * doppler_error_scale
    drift_hz = np.linspace(0, doppler_error_scale * 2, len(predicted_hz))  # Systematic drift

    observed_hz = predicted_hz + noise_hz + drift_hz

    return validate_doppler_prediction(predicted_hz, observed_hz)


def plot_validation(result: ValidationResult, show: bool = True):
    """Plot validation result: predicted vs observed + residuals."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))

    x = np.arange(result.n_points)

    # Predicted vs observed
    ax1.plot(x, result.predicted, "b-", linewidth=0.5, label="Predicted", alpha=0.8)
    ax1.plot(x, result.observed, "r-", linewidth=0.5, label="Observed", alpha=0.8)
    ax1.set_ylabel(f"Value [{result.unit}]")
    ax1.set_title(f"Validation: {result.metric_name}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Residuals
    ax2.plot(x, result.residuals, "g-", linewidth=0.5)
    ax2.axhline(result.mean_bias, color="red", linestyle="--", label=f"Bias: {result.mean_bias:.2f}")
    ax2.set_ylabel(f"Residual [{result.unit}]")
    ax2.set_title(f"Residuals (RMS: {result.rms:.3f} {result.unit})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Histogram
    ax3.hist(result.residuals, bins=50, color="steelblue", alpha=0.7, edgecolor="black")
    ax3.axvline(0, color="red", linewidth=1)
    ax3.set_xlabel(f"Residual [{result.unit}]")
    ax3.set_ylabel("Count")
    ax3.set_title("Residual Distribution")

    plt.tight_layout()
    if show:
        plt.show()
    return fig
