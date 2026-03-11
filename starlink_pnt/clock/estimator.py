"""Constellation clock estimator for Starlink satellites.

Individual satellite clock model:
  δt(t) = a0 + a1·Δt + a2·Δt² + a3·sin(ω_T·Δt + φ_T)
where:
  a0 = clock offset at reference epoch
  a1 = clock drift (frequency offset)
  a2 = clock drift rate (aging)
  a3, ω_T, φ_T = thermal orbital cycle (period ≈ 95 min for Starlink)

Statistical averaging of N satellites gives:
  σ_avg = σ_individual / √N
  With 6000 satellites, even 20 ns individual → ~0.26 ns ensemble.
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import curve_fit


@dataclass
class SatelliteClock:
    """Clock state for a single satellite."""

    norad_id: int
    epoch: float  # Unix timestamp of reference epoch
    a0: float = 0.0  # Offset [s]
    a1: float = 0.0  # Drift [s/s]
    a2: float = 0.0  # Drift rate [s/s²]
    a3: float = 0.0  # Thermal amplitude [s]
    omega_t: float = 0.0  # Thermal angular frequency [rad/s]
    phi_t: float = 0.0  # Thermal phase [rad]
    sigma: float = 20e-9  # Estimated uncertainty [s]
    n_observations: int = 0

    def predict(self, t: float) -> float:
        """Predict clock offset at time t [unix timestamp]."""
        dt = t - self.epoch
        return (
            self.a0
            + self.a1 * dt
            + self.a2 * dt**2
            + self.a3 * np.sin(self.omega_t * dt + self.phi_t)
        )

    def predict_array(self, times: np.ndarray) -> np.ndarray:
        """Predict clock offsets for array of times."""
        dt = times - self.epoch
        return (
            self.a0
            + self.a1 * dt
            + self.a2 * dt**2
            + self.a3 * np.sin(self.omega_t * dt + self.phi_t)
        )


@dataclass
class ConstellationClockState:
    """Combined clock state for the entire constellation."""

    clocks: dict[int, SatelliteClock] = field(default_factory=dict)
    ensemble_offset: float = 0.0  # Ensemble average offset [s]
    ensemble_sigma: float = 1e-9  # Ensemble uncertainty [s]
    last_update: float = 0.0  # Unix timestamp

    @property
    def n_satellites(self) -> int:
        return len(self.clocks)

    def get_clock(self, norad_id: int) -> SatelliteClock | None:
        return self.clocks.get(norad_id)


def _clock_model(dt: np.ndarray, a0: float, a1: float, a2: float,
                  a3: float, omega_t: float, phi_t: float) -> np.ndarray:
    """Parametric clock model for curve fitting."""
    return a0 + a1 * dt + a2 * dt**2 + a3 * np.sin(omega_t * dt + phi_t)


def fit_satellite_clock(
    norad_id: int,
    times: np.ndarray,
    clock_offsets: np.ndarray,
    orbital_period_s: float = 5700.0,  # ~95 min for Starlink
) -> SatelliteClock:
    """Fit clock model to measured offsets.

    Args:
        norad_id: NORAD catalog ID.
        times: Unix timestamps of measurements.
        clock_offsets: Measured clock offsets [s].
        orbital_period_s: Orbital period for thermal cycle initial guess.

    Returns:
        Fitted SatelliteClock.
    """
    epoch = times[0]
    dt = times - epoch

    omega_guess = 2 * np.pi / orbital_period_s

    # Initial guess: polynomial fit + thermal guess
    poly = np.polyfit(dt, clock_offsets, 2)
    p0 = [poly[2], poly[1], poly[0], 1e-9, omega_guess, 0.0]

    try:
        popt, pcov = curve_fit(
            _clock_model, dt, clock_offsets, p0=p0,
            maxfev=5000,
        )
        sigma = np.sqrt(np.mean((clock_offsets - _clock_model(dt, *popt))**2))
    except (RuntimeError, ValueError):
        # Fall back to polynomial only
        popt = [poly[2], poly[1], poly[0], 0.0, omega_guess, 0.0]
        sigma = np.sqrt(np.mean((clock_offsets - np.polyval(poly, dt))**2))

    return SatelliteClock(
        norad_id=norad_id,
        epoch=epoch,
        a0=popt[0],
        a1=popt[1],
        a2=popt[2],
        a3=popt[3],
        omega_t=popt[4],
        phi_t=popt[5],
        sigma=sigma,
        n_observations=len(times),
    )


def estimate_ensemble_clock(
    state: ConstellationClockState,
    t: float,
) -> tuple[float, float]:
    """Estimate ensemble clock offset at time t.

    Uses inverse-variance weighted average of all satellite clock predictions.

    Returns:
        (offset_s, sigma_s): Ensemble offset and uncertainty [s].
    """
    if not state.clocks:
        return 0.0, float("inf")

    offsets = []
    weights = []
    for clk in state.clocks.values():
        offsets.append(clk.predict(t))
        weights.append(1.0 / clk.sigma**2)

    offsets = np.array(offsets)
    weights = np.array(weights)
    w_sum = np.sum(weights)

    ensemble_offset = np.sum(offsets * weights) / w_sum
    ensemble_sigma = 1.0 / np.sqrt(w_sum)

    return ensemble_offset, ensemble_sigma


def update_constellation_state(
    state: ConstellationClockState,
    norad_id: int,
    times: np.ndarray,
    clock_offsets: np.ndarray,
    t_now: float,
) -> ConstellationClockState:
    """Update constellation clock state with new measurements for one satellite.

    Args:
        state: Current constellation state.
        norad_id: Satellite being updated.
        times: Measurement times [unix].
        clock_offsets: Measured clock offsets [s].
        t_now: Current time for ensemble update.

    Returns:
        Updated state.
    """
    clk = fit_satellite_clock(norad_id, times, clock_offsets)
    state.clocks[norad_id] = clk

    ens_offset, ens_sigma = estimate_ensemble_clock(state, t_now)
    state.ensemble_offset = ens_offset
    state.ensemble_sigma = ens_sigma
    state.last_update = t_now

    return state


def simulate_constellation_clocks(
    n_satellites: int = 100,
    duration_s: float = 7200.0,
    dt_s: float = 10.0,
    individual_sigma_s: float = 20e-9,
    orbital_period_s: float = 5700.0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Simulate constellation clock offsets for testing.

    Returns:
        times: Time array [s].
        clock_offsets: List of (N,) offset arrays, one per satellite.
    """
    times = np.arange(0, duration_s, dt_s)
    n = len(times)
    clock_offsets = []

    for _ in range(n_satellites):
        a0 = np.random.randn() * individual_sigma_s
        a1 = np.random.randn() * 1e-12  # Drift
        a2 = np.random.randn() * 1e-18  # Drift rate
        a3 = np.random.randn() * 5e-9  # Thermal amplitude
        omega_t = 2 * np.pi / orbital_period_s
        phi_t = np.random.uniform(0, 2 * np.pi)

        offsets = (
            a0
            + a1 * times
            + a2 * times**2
            + a3 * np.sin(omega_t * times + phi_t)
            + np.random.randn(n) * 1e-9  # Measurement noise
        )
        clock_offsets.append(offsets)

    return times, clock_offsets
