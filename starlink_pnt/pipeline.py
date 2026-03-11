"""End-to-end pipeline test: IQ simulation → TDOA extraction → position solve.

This is the full signal processing chain validation:
1. Generate realistic OFDM IQ at two stations
2. Cross-correlate to extract TDOA
3. solve position from multiple satellite TDOAs
4. Compare with truth
"""

import numpy as np
from dataclasses import dataclass

from .core.coordinates import geodetic_to_ecef, ecef_to_geodetic, ecef_to_enu
from .signal.iq_simulator import OfdmConfig, simulate_multi_satellite_scenario
from .tdoa.correlator import cross_correlate_tdoa
from .tdoa.solver import solve_position_tdoa


@dataclass
class PipelineResult:
    """Result of end-to-end pipeline test."""

    position_ecef: np.ndarray
    true_position_ecef: np.ndarray
    error_3d_m: float
    error_enu_m: np.ndarray  # [E, N, U] errors
    n_satellites: int
    tdoa_errors_ns: np.ndarray  # TDOA measurement errors [ns]
    tdoa_rms_ns: float
    solver_rms_m: float
    gdop: float
    converged: bool


def run_e2e_pipeline(
    rover_lat: float = 59.92,
    rover_lon: float = 10.79,
    rover_alt: float = 50.0,
    ref_lat: float = 59.90,
    ref_lon: float = 10.75,
    ref_alt: float = 40.0,
    n_satellites: int = 8,
    snr_db: float = 10.0,
    iq_duration_s: float = 0.001,
    seed: int = 42,
) -> PipelineResult:
    """Run full end-to-end pipeline test.

    1. Simulate IQ recordings at two stations from multiple satellites
    2. Cross-correlate each pair to extract TDOA
    3. Feed TDOA measurements into position solver
    4. Compare solved position with truth

    Args:
        rover_lat/lon/alt: Rover (station A) position.
        ref_lat/lon/alt: Reference (station B) position.
        n_satellites: Number of satellites to simulate.
        snr_db: Signal-to-noise ratio [dB].
        iq_duration_s: IQ recording duration per satellite [s].
        seed: RNG seed.

    Returns:
        PipelineResult with position accuracy and diagnostics.
    """
    # Station positions
    rover_ecef = geodetic_to_ecef(rover_lat, rover_lon, rover_alt)
    ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, ref_alt)

    config = OfdmConfig(snr_db=snr_db)

    # Step 1: Simulate IQ
    scenarios = simulate_multi_satellite_scenario(
        n_satellites=n_satellites,
        station_a_ecef=rover_ecef,
        station_b_ecef=ref_ecef,
        config=config,
        duration_per_sat_s=iq_duration_s,
        snr_db=snr_db,
        seed=seed,
    )

    # Step 2: Extract TDOA from cross-correlation
    measured_tdoa_s = []
    true_tdoa_s = []
    sat_positions = []

    for scen in scenarios:
        tdoa, snr, _, _ = cross_correlate_tdoa(
            scen["iq_a"], scen["iq_b"],
            sample_rate=config.sample_rate,
            max_lag_samples=int(0.001 * config.sample_rate),  # ±1ms search
        )
        measured_tdoa_s.append(tdoa)
        true_tdoa_s.append(scen["true_tdoa_s"])
        sat_positions.append(scen["satellite_ecef"])

    measured_tdoa_s = np.array(measured_tdoa_s)
    true_tdoa_s = np.array(true_tdoa_s)
    sat_positions = np.array(sat_positions)

    # TDOA measurement errors
    tdoa_errors_s = measured_tdoa_s - true_tdoa_s
    tdoa_errors_ns = tdoa_errors_s * 1e9
    tdoa_rms_ns = float(np.sqrt(np.mean(tdoa_errors_ns**2)))

    # Step 3: Position solve
    # Convention: measured_tdoa = (range_rover - range_ref) / C
    solution = solve_position_tdoa(
        satellite_positions=sat_positions,
        reference_position=ref_ecef,
        tdoa_measurements_s=measured_tdoa_s,
        initial_guess=ref_ecef,
    )

    # Step 4: Accuracy assessment
    error_ecef = solution["position_ecef"] - rover_ecef
    error_3d = float(np.linalg.norm(error_ecef))
    error_enu = ecef_to_enu(error_ecef, rover_lat, rover_lon)

    return PipelineResult(
        position_ecef=solution["position_ecef"],
        true_position_ecef=rover_ecef,
        error_3d_m=error_3d,
        error_enu_m=error_enu,
        n_satellites=n_satellites,
        tdoa_errors_ns=tdoa_errors_ns,
        tdoa_rms_ns=tdoa_rms_ns,
        solver_rms_m=solution["rms_m"],
        gdop=solution["gdop"],
        converged=solution["converged"],
    )


def print_pipeline_result(result: PipelineResult):
    """Pretty-print pipeline result to console."""
    from rich.console import Console
    from rich.table import Table

    console = Console()

    table = Table(title="End-to-End Pipeline Result")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")

    sol_lat, sol_lon, sol_alt = ecef_to_geodetic(*result.position_ecef)
    true_lat, true_lon, true_alt = ecef_to_geodetic(*result.true_position_ecef)

    color = "green" if result.error_3d_m < 10 else "yellow" if result.error_3d_m < 100 else "red"

    table.add_row("Solved", f"{sol_lat:.6f}°N {sol_lon:.6f}°E {sol_alt:.1f}m")
    table.add_row("Truth", f"{true_lat:.6f}°N {true_lon:.6f}°E {true_alt:.1f}m")
    table.add_row("3D error", f"[{color}]{result.error_3d_m:.2f} m[/]")
    table.add_row("East error", f"{result.error_enu_m[0]:.2f} m")
    table.add_row("North error", f"{result.error_enu_m[1]:.2f} m")
    table.add_row("Up error", f"{result.error_enu_m[2]:.2f} m")
    table.add_row("TDOA RMS", f"{result.tdoa_rms_ns:.2f} ns")
    table.add_row("Solver RMS", f"{result.solver_rms_m:.2f} m")
    table.add_row("GDOP", f"{result.gdop:.2f}")
    table.add_row("Satellites", str(result.n_satellites))
    table.add_row("Converged", "✓" if result.converged else "✗")

    console.print(table)
