"""Monte Carlo accuracy analysis for TDOA positioning.

Sweeps key parameters to characterize system performance:
- SNR vs position accuracy
- Number of satellites vs accuracy
- Baseline length vs accuracy
- Geometry (GDOP) vs accuracy
"""

import numpy as np
from dataclasses import dataclass

from .core.coordinates import geodetic_to_ecef, ecef_to_enu
from .tdoa.correlator import simulate_tdoa
from .tdoa.solver import solve_position_tdoa


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo simulation."""

    parameter_name: str
    parameter_values: np.ndarray
    error_3d_mean: np.ndarray    # Mean 3D error [m] per parameter value
    error_3d_std: np.ndarray     # Std of 3D error [m]
    error_3d_p95: np.ndarray     # 95th percentile [m]
    error_h_mean: np.ndarray     # Mean horizontal error [m]
    error_v_mean: np.ndarray     # Mean vertical error [m]
    convergence_rate: np.ndarray # Fraction of converged solutions
    n_trials: int


def _generate_satellite_geometry(
    n_sats: int,
    station_ecef: np.ndarray,
    lat_deg: float,
    lon_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate satellite positions on Starlink shell above station."""
    from .core import EARTH_RADIUS_M, STARLINK_ALTITUDE_M

    r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M
    sat_positions = []

    for _ in range(n_sats):
        theta = rng.uniform(0, 2 * np.pi)
        phi = rng.uniform(-0.3, 0.3) + np.radians(lat_deg)
        x = r_orbit * np.cos(phi) * np.cos(theta + np.radians(lon_deg))
        y = r_orbit * np.cos(phi) * np.sin(theta + np.radians(lon_deg))
        z = r_orbit * np.sin(phi)
        sat_positions.append([x, y, z])

    return np.array(sat_positions)


def sweep_snr(
    rover_lat: float = 59.92,
    rover_lon: float = 10.79,
    ref_lat: float = 59.90,
    ref_lon: float = 10.75,
    n_sats: int = 10,
    snr_range_db: tuple = (-5, 30),
    n_snr_steps: int = 15,
    n_trials: int = 100,
    seed: int = 42,
) -> MonteCarloResult:
    """Sweep SNR and measure positioning accuracy.

    Maps SNR to equivalent TDOA noise:
    - Higher SNR → sharper correlation peak → lower TDOA noise
    - TDOA precision ≈ 1 / (BW × √(2×SNR_linear))

    Uses Cramér-Rao bound for TDOA measurement noise.
    """
    rng = np.random.default_rng(seed)
    rover_ecef = geodetic_to_ecef(rover_lat, rover_lon, 50.0)
    ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, 40.0)

    snr_values = np.linspace(snr_range_db[0], snr_range_db[1], n_snr_steps)
    bw = 56e6  # USRP bandwidth

    results = _init_arrays(n_snr_steps)

    sat_positions = _generate_satellite_geometry(n_sats, rover_ecef, rover_lat, rover_lon, rng)

    for i, snr_db in enumerate(snr_values):
        # Cramér-Rao bound for TDOA noise: σ_tdoa ≈ 1 / (2π × BW × √(2×SNR))
        snr_lin = 10 ** (snr_db / 10)
        tdoa_noise_s = 1.0 / (2 * np.pi * bw * np.sqrt(2 * max(snr_lin, 0.01)))

        errors_3d, errors_h, errors_v, converged = _run_trials(
            n_trials, rover_ecef, ref_ecef, sat_positions,
            tdoa_noise_s, rover_lat, rover_lon, rng,
        )

        _store_results(results, i, errors_3d, errors_h, errors_v, converged)

    return MonteCarloResult(
        parameter_name="SNR [dB]",
        parameter_values=snr_values,
        n_trials=n_trials,
        **results,
    )


def sweep_n_satellites(
    rover_lat: float = 59.92,
    rover_lon: float = 10.79,
    ref_lat: float = 59.90,
    ref_lon: float = 10.75,
    n_sat_range: tuple = (4, 30),
    noise_ns: float = 5.0,
    n_trials: int = 100,
    seed: int = 42,
) -> MonteCarloResult:
    """Sweep number of satellites."""
    rng = np.random.default_rng(seed)
    rover_ecef = geodetic_to_ecef(rover_lat, rover_lon, 50.0)
    ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, 40.0)

    n_sat_values = np.arange(n_sat_range[0], n_sat_range[1] + 1)
    n_steps = len(n_sat_values)
    results = _init_arrays(n_steps)

    for i, n_sats in enumerate(n_sat_values):
        sat_positions = _generate_satellite_geometry(
            int(n_sats), rover_ecef, rover_lat, rover_lon, rng,
        )
        errors_3d, errors_h, errors_v, converged = _run_trials(
            n_trials, rover_ecef, ref_ecef, sat_positions,
            noise_ns * 1e-9, rover_lat, rover_lon, rng,
        )
        _store_results(results, i, errors_3d, errors_h, errors_v, converged)

    return MonteCarloResult(
        parameter_name="Number of satellites",
        parameter_values=n_sat_values.astype(float),
        n_trials=n_trials,
        **results,
    )


def sweep_baseline(
    rover_lat: float = 59.92,
    rover_lon: float = 10.79,
    n_sats: int = 10,
    noise_ns: float = 5.0,
    baseline_range_km: tuple = (1, 200),
    n_steps: int = 15,
    n_trials: int = 100,
    seed: int = 42,
) -> MonteCarloResult:
    """Sweep baseline length between rover and reference station."""
    rng = np.random.default_rng(seed)
    rover_ecef = geodetic_to_ecef(rover_lat, rover_lon, 50.0)

    baselines_km = np.linspace(baseline_range_km[0], baseline_range_km[1], n_steps)
    results = _init_arrays(n_steps)

    sat_positions = _generate_satellite_geometry(n_sats, rover_ecef, rover_lat, rover_lon, rng)

    for i, bl_km in enumerate(baselines_km):
        # Reference station offset along East
        ref_ecef = rover_ecef + np.array([bl_km * 1000, 0, 0])

        errors_3d, errors_h, errors_v, converged = _run_trials(
            n_trials, rover_ecef, ref_ecef, sat_positions,
            noise_ns * 1e-9, rover_lat, rover_lon, rng,
        )
        _store_results(results, i, errors_3d, errors_h, errors_v, converged)

    return MonteCarloResult(
        parameter_name="Baseline [km]",
        parameter_values=baselines_km,
        n_trials=n_trials,
        **results,
    )


def _init_arrays(n: int) -> dict:
    return {
        "error_3d_mean": np.zeros(n),
        "error_3d_std": np.zeros(n),
        "error_3d_p95": np.zeros(n),
        "error_h_mean": np.zeros(n),
        "error_v_mean": np.zeros(n),
        "convergence_rate": np.zeros(n),
    }


def _run_trials(
    n_trials, rover_ecef, ref_ecef, sat_positions,
    tdoa_noise_s, rover_lat, rover_lon, rng,
):
    errors_3d = []
    errors_h = []
    errors_v = []
    converged = 0

    for _ in range(n_trials):
        # Simulate TDOA measurements
        tdoa_s = np.array([
            simulate_tdoa(rover_ecef, ref_ecef, sat_pos,
                          clock_noise_s=tdoa_noise_s, measurement_noise_s=1e-10)
            for sat_pos in sat_positions
        ])

        try:
            sol = solve_position_tdoa(sat_positions, ref_ecef, tdoa_s, initial_guess=ref_ecef)
            if sol["converged"]:
                converged += 1
                err_ecef = sol["position_ecef"] - rover_ecef
                errors_3d.append(np.linalg.norm(err_ecef))
                enu = ecef_to_enu(err_ecef, rover_lat, rover_lon)
                errors_h.append(np.sqrt(enu[0]**2 + enu[1]**2))
                errors_v.append(abs(enu[2]))
        except Exception:
            continue

    return (
        np.array(errors_3d) if errors_3d else np.array([np.nan]),
        np.array(errors_h) if errors_h else np.array([np.nan]),
        np.array(errors_v) if errors_v else np.array([np.nan]),
        converged,
    )


def _store_results(results, i, errors_3d, errors_h, errors_v, converged):
    results["error_3d_mean"][i] = np.nanmean(errors_3d)
    results["error_3d_std"][i] = np.nanstd(errors_3d)
    results["error_3d_p95"][i] = np.nanpercentile(errors_3d, 95) if len(errors_3d) > 1 else np.nan
    results["error_h_mean"][i] = np.nanmean(errors_h)
    results["error_v_mean"][i] = np.nanmean(errors_v)
    results["convergence_rate"][i] = converged / max(1, len(errors_3d))


def plot_monte_carlo(result: MonteCarloResult, show: bool = True):
    """Plot Monte Carlo sweep result."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 3D error vs parameter
    ax = axes[0, 0]
    ax.semilogy(result.parameter_values, result.error_3d_mean, "b-o", label="Mean")
    ax.fill_between(
        result.parameter_values,
        np.maximum(result.error_3d_mean - result.error_3d_std, 0.01),
        result.error_3d_mean + result.error_3d_std,
        alpha=0.2, color="blue",
    )
    ax.semilogy(result.parameter_values, result.error_3d_p95, "r--s", label="95th pct")
    ax.set_xlabel(result.parameter_name)
    ax.set_ylabel("3D Position Error [m]")
    ax.set_title("Position Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # H/V decomposition
    ax = axes[0, 1]
    ax.semilogy(result.parameter_values, result.error_h_mean, "g-o", label="Horizontal")
    ax.semilogy(result.parameter_values, result.error_v_mean, "m-s", label="Vertical")
    ax.set_xlabel(result.parameter_name)
    ax.set_ylabel("Error [m]")
    ax.set_title("H/V Error Decomposition")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Convergence rate
    ax = axes[1, 0]
    ax.plot(result.parameter_values, result.convergence_rate * 100, "k-o")
    ax.set_xlabel(result.parameter_name)
    ax.set_ylabel("Convergence Rate [%]")
    ax.set_title("Solver Convergence")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # Summary text
    ax = axes[1, 1]
    ax.axis("off")
    summary = (
        f"Monte Carlo Analysis\n\n"
        f"Parameter: {result.parameter_name}\n"
        f"Range: {result.parameter_values[0]:.1f} — {result.parameter_values[-1]:.1f}\n"
        f"Trials per point: {result.n_trials}\n\n"
        f"Best 3D error: {np.nanmin(result.error_3d_mean):.2f} m\n"
        f"Best horizontal: {np.nanmin(result.error_h_mean):.2f} m\n"
        f"Best vertical: {np.nanmin(result.error_v_mean):.2f} m\n"
    )
    ax.text(0.1, 0.9, summary, transform=ax.transAxes, fontsize=12,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    fig.suptitle(f"Monte Carlo: {result.parameter_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if show:
        plt.show()
    return fig
