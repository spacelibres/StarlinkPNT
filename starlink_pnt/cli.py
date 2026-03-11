"""CLI entry point for Starlink LEO-PNT system.

Usage: slpnt <command> [options]
"""

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="starlink-leo-pnt")
def main():
    """Starlink LEO-PNT — passive positioning using signals of opportunity."""


# ---------------------------------------------------------------------------
# TLE management
# ---------------------------------------------------------------------------


@main.command("fetch-tle")
def fetch_tle():
    """Download latest Starlink TLE from CelesTrak."""
    from .orbit.tle import fetch_tle_celestrak

    with console.status("[bold green]Downloading TLE data..."):
        path = fetch_tle_celestrak()

    console.print(f"[green]✓[/green] TLE saved to {path}")

    from .orbit.tle import parse_tle_file
    entries = parse_tle_file(path)
    console.print(f"  {len(entries)} satellites in catalog")


# ---------------------------------------------------------------------------
# Pass prediction
# ---------------------------------------------------------------------------


@main.command("passes")
@click.option("--lat", required=True, type=float, help="Station latitude [deg]")
@click.option("--lon", required=True, type=float, help="Station longitude [deg]")
@click.option("--alt", default=0.0, type=float, help="Station altitude [m]")
@click.option("--hours", default=6.0, type=float, help="Prediction window [hours]")
@click.option("--min-elev", default=10.0, type=float, help="Minimum elevation [deg]")
def passes_cmd(lat: float, lon: float, alt: float, hours: float, min_elev: float):
    """Predict Starlink satellite passes."""
    from .orbit.passes import predict_passes

    with console.status("[bold green]Computing passes..."):
        result = predict_passes(lat, lon, alt, hours=hours, min_elevation_deg=min_elev)

    if not result:
        console.print("[yellow]No passes found in time window.[/yellow]")
        return

    table = Table(title=f"Starlink passes ({len(result)} found, next {hours}h)")
    table.add_column("Satellite", style="cyan")
    table.add_column("Rise", style="green")
    table.add_column("Peak", style="bold green")
    table.add_column("Set", style="green")
    table.add_column("Max El.", justify="right")
    table.add_column("Duration", justify="right")

    for p in result[:50]:  # Limit display
        table.add_row(
            p.name.strip(),
            p.rise_time.strftime("%H:%M:%S"),
            p.peak_time.strftime("%H:%M:%S"),
            p.set_time.strftime("%H:%M:%S"),
            f"{p.peak_elevation_deg:.1f}°",
            f"{p.duration_s:.0f}s",
        )

    console.print(table)


# ---------------------------------------------------------------------------
# Current visible satellites
# ---------------------------------------------------------------------------


@main.command("visible")
@click.option("--lat", required=True, type=float, help="Station latitude [deg]")
@click.option("--lon", required=True, type=float, help="Station longitude [deg]")
@click.option("--alt", default=0.0, type=float, help="Station altitude [m]")
@click.option("--min-elev", default=10.0, type=float, help="Minimum elevation [deg]")
def visible_cmd(lat: float, lon: float, alt: float, min_elev: float):
    """Show currently visible Starlink satellites."""
    from .orbit.passes import find_visible_satellites
    from .core import KU_BAND_CENTER_HZ, C

    with console.status("[bold green]Searching visible satellites..."):
        sats = find_visible_satellites(lat, lon, alt, min_elevation_deg=min_elev)

    if not sats:
        console.print("[yellow]No satellites currently visible.[/yellow]")
        return

    table = Table(title=f"Visible Starlink satellites ({len(sats)})")
    table.add_column("NORAD", style="cyan", justify="right")
    table.add_column("Name", style="cyan")
    table.add_column("Elev.", justify="right")
    table.add_column("Azim.", justify="right")
    table.add_column("Range [km]", justify="right")
    table.add_column("Doppler [kHz]", justify="right", style="yellow")

    for s in sats:
        doppler_hz = -s.range_rate_ms * KU_BAND_CENTER_HZ / C
        table.add_row(
            str(s.norad_id),
            s.name.strip(),
            f"{s.elevation_deg:.1f}°",
            f"{s.azimuth_deg:.1f}°",
            f"{s.range_m / 1000:.0f}",
            f"{doppler_hz / 1000:.1f}",
        )

    console.print(table)


# ---------------------------------------------------------------------------
# Doppler prediction
# ---------------------------------------------------------------------------


@main.command("doppler")
@click.option("--lat", required=True, type=float, help="Station latitude [deg]")
@click.option("--lon", required=True, type=float, help="Station longitude [deg]")
@click.option("--alt", default=0.0, type=float, help="Station altitude [m]")
@click.option("--norad-id", type=int, default=None, help="NORAD ID (default: highest sat)")
@click.option("--duration", default=600.0, type=float, help="Duration [s]")
@click.option("--plot/--no-plot", default=True, help="Show plot")
def doppler_cmd(lat: float, lon: float, alt: float, norad_id: int | None,
                duration: float, plot: bool):
    """Predict Doppler shift for a satellite pass."""
    from .orbit.tle import parse_tle_file, get_latest_tle, extract_norad_id
    from .orbit.doppler import predict_doppler

    tle_path = get_latest_tle()
    if tle_path is None:
        console.print("[red]No TLE file. Run 'slpnt fetch-tle' first.[/red]")
        return

    entries = parse_tle_file(tle_path)

    if norad_id is not None:
        for name, l1, l2 in entries:
            if extract_norad_id(l1) == norad_id:
                break
        else:
            console.print(f"[red]NORAD ID {norad_id} not found in TLE.[/red]")
            return
    else:
        # Pick highest visible satellite
        from .orbit.passes import find_visible_satellites
        sats = find_visible_satellites(lat, lon, alt)
        if not sats:
            console.print("[yellow]No visible satellites. Try later or lower min_elev.[/yellow]")
            return
        s = sats[0]
        for n, l1, l2 in entries:
            if extract_norad_id(l1) == s.norad_id:
                name = n
                break
        console.print(f"Using highest satellite: [cyan]{name.strip()}[/cyan] (NORAD {s.norad_id})")

    with console.status("[bold green]Computing Doppler..."):
        times, doppler_hz, range_m, range_rate = predict_doppler(
            l1, l2, lat, lon, alt, duration_s=duration,
        )

    console.print(f"  Max Doppler: [yellow]{max(abs(doppler_hz)):.0f} Hz[/yellow] "
                  f"({max(abs(doppler_hz))/1000:.1f} kHz)")
    console.print(f"  Min range:   [green]{min(range_m)/1000:.0f} km[/green]")

    if plot:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        t_min = (times - times[0]) / 60

        ax1.plot(t_min, doppler_hz / 1000, "b-", linewidth=0.8)
        ax1.set_ylabel("Doppler [kHz]")
        ax1.set_title(f"Doppler prediction: {name.strip()}")
        ax1.grid(True, alpha=0.3)

        ax2.plot(t_min, range_m / 1000, "r-", linewidth=0.8)
        ax2.set_xlabel("Time [min]")
        ax2.set_ylabel("Range [km]")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Skyplot
# ---------------------------------------------------------------------------


@main.command("skyplot")
@click.option("--lat", required=True, type=float, help="Station latitude [deg]")
@click.option("--lon", required=True, type=float, help="Station longitude [deg]")
@click.option("--alt", default=0.0, type=float, help="Station altitude [m]")
@click.option("--min-elev", default=10.0, type=float, help="Minimum elevation [deg]")
def skyplot_cmd(lat: float, lon: float, alt: float, min_elev: float):
    """Display polar skyplot of visible Starlink satellites."""
    from .orbit.passes import find_visible_satellites
    from .viz.plots import plot_skyplot
    import matplotlib.pyplot as plt
    import numpy as np

    with console.status("[bold green]Computing skyplot..."):
        sats = find_visible_satellites(lat, lon, alt, min_elevation_deg=min_elev)

    if not sats:
        console.print("[yellow]No visible satellites.[/yellow]")
        return

    console.print(f"[green]{len(sats)} satellites visible[/green]")

    azimuths = np.array([s.azimuth_deg for s in sats])
    elevations = np.array([s.elevation_deg for s in sats])
    labels = [s.name.strip()[-4:] for s in sats]  # Last 4 chars of name

    fig = plot_skyplot(azimuths, elevations, labels=labels,
                       title=f"Starlink Skyplot ({len(sats)} sats)")
    plt.show()


# ---------------------------------------------------------------------------
# TDOA simulation
# ---------------------------------------------------------------------------


@main.command("sim-tdoa")
@click.option("--lat", required=True, type=float, help="Rover latitude [deg]")
@click.option("--lon", required=True, type=float, help="Rover longitude [deg]")
@click.option("--alt", default=0.0, type=float, help="Rover altitude [m]")
@click.option("--ref-lat", required=True, type=float, help="Reference station latitude [deg]")
@click.option("--ref-lon", required=True, type=float, help="Reference station longitude [deg]")
@click.option("--ref-alt", default=0.0, type=float, help="Reference station altitude [m]")
@click.option("--n-sats", default=8, type=int, help="Number of satellites to simulate")
@click.option("--noise-ns", default=5.0, type=float, help="Clock noise [ns]")
@click.option("--plot/--no-plot", default=True, help="Show position plot")
def sim_tdoa_cmd(lat: float, lon: float, alt: float,
                 ref_lat: float, ref_lon: float, ref_alt: float,
                 n_sats: int, noise_ns: float, plot: bool):
    """Simulate TDOA positioning (software-only test)."""
    import numpy as np
    from .core.coordinates import geodetic_to_ecef, ecef_to_geodetic
    from .core import STARLINK_ALTITUDE_M, EARTH_RADIUS_M
    from .tdoa.correlator import simulate_tdoa
    from .tdoa.solver import solve_position_tdoa

    rover_ecef = geodetic_to_ecef(lat, lon, alt)
    ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, ref_alt)

    console.print("[bold]TDOA Simulation[/bold]")
    console.print(f"  Rover:     {lat:.6f}°N {lon:.6f}°E {alt:.0f}m")
    console.print(f"  Reference: {ref_lat:.6f}°N {ref_lon:.6f}°E {ref_alt:.0f}m")
    console.print(f"  Baseline:  {np.linalg.norm(rover_ecef - ref_ecef):.0f} m")

    # Generate synthetic satellite positions (random on shell)
    sat_positions = []
    r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M
    rng = np.random.default_rng(42)
    for _ in range(n_sats):
        # Random point on orbital shell, biased toward overhead
        theta = rng.uniform(0, 2 * np.pi)
        phi = rng.uniform(-0.3, 0.3) + np.radians(lat)
        x = r_orbit * np.cos(phi) * np.cos(theta + np.radians(lon))
        y = r_orbit * np.cos(phi) * np.sin(theta + np.radians(lon))
        z = r_orbit * np.sin(phi)
        sat_positions.append([x, y, z])
    sat_positions = np.array(sat_positions)

    # Simulate TDOA measurements with noise
    # Convention: simulate_tdoa(rover, ref, sat) → Δρ = |sat-rover| - |sat-ref|
    # This matches the solver's observation equation.
    tdoa_s = np.array([
        simulate_tdoa(rover_ecef, ref_ecef, sat_pos,
                      clock_noise_s=noise_ns * 1e-9, measurement_noise_s=1e-9)
        for sat_pos in sat_positions
    ])

    console.print(f"\n  Simulated {n_sats} TDOA measurements (noise: {noise_ns} ns)")

    # Solve
    solution = solve_position_tdoa(
        sat_positions, ref_ecef, tdoa_s, initial_guess=ref_ecef,
    )

    sol_lat, sol_lon, sol_alt = ecef_to_geodetic(*solution["position_ecef"])
    error_m = np.linalg.norm(solution["position_ecef"] - rover_ecef)

    table = Table(title="TDOA Solution")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="bold")

    table.add_row("Solved position", f"{sol_lat:.6f}°N  {sol_lon:.6f}°E  {sol_alt:.1f}m")
    table.add_row("True position", f"{lat:.6f}°N  {lon:.6f}°E  {alt:.1f}m")
    table.add_row("3D error", f"[{'green' if error_m < 10 else 'yellow' if error_m < 50 else 'red'}]{error_m:.2f} m[/]")
    table.add_row("RMS residual", f"{solution['rms_m']:.3f} m")
    table.add_row("GDOP", f"{solution['gdop']:.2f}")
    table.add_row("PDOP", f"{solution['pdop']:.2f}")
    table.add_row("Clock bias", f"{solution['clock_bias_s']*1e9:.2f} ns")
    table.add_row("Converged", "✓" if solution["converged"] else "✗")
    table.add_row("Satellites", str(n_sats))

    console.print(table)

    if plot:
        # Run N trials for scatter plot
        n_trials = 200
        errors_enu = []
        from .core.coordinates import ecef_to_enu
        for _ in range(n_trials):
            tdoa_trial = np.array([
                simulate_tdoa(rover_ecef, ref_ecef, sat_pos,
                              clock_noise_s=noise_ns * 1e-9, measurement_noise_s=1e-9)
                for sat_pos in sat_positions
            ])
            try:
                sol = solve_position_tdoa(sat_positions, ref_ecef, tdoa_trial, initial_guess=ref_ecef)
                delta = sol["position_ecef"] - rover_ecef
                enu = ecef_to_enu(delta, lat, lon)
                errors_enu.append(enu)
            except Exception:
                continue

        if errors_enu:
            errors_enu = np.array(errors_enu)
            from .viz.plots import plot_position_history
            import matplotlib.pyplot as plt
            fig = plot_position_history(
                errors_enu[:, 0], errors_enu[:, 1], errors_enu[:, 2],
                title=f"TDOA Simulation ({n_sats} sats, {noise_ns} ns noise)",
            )
            plt.show()


# ---------------------------------------------------------------------------
# Clock simulation
# ---------------------------------------------------------------------------


@main.command("sim-clock")
@click.option("--n-sats", default=100, type=int, help="Number of satellites")
@click.option("--duration", default=7200.0, type=float, help="Duration [s]")
@click.option("--plot/--no-plot", default=True, help="Show plot")
def sim_clock_cmd(n_sats: int, duration: float, plot: bool):
    """Simulate constellation clock estimation."""
    from .clock.estimator import (
        simulate_constellation_clocks,
        ConstellationClockState,
        update_constellation_state,
        estimate_ensemble_clock,
    )
    import numpy as np

    console.print(f"[bold]Clock Simulation[/bold] ({n_sats} satellites, {duration:.0f}s)")

    with console.status("[bold green]Simulating constellation clocks..."):
        times, all_offsets = simulate_constellation_clocks(
            n_satellites=n_sats, duration_s=duration,
        )

    # Estimate clocks
    state = ConstellationClockState()
    with console.status("[bold green]Fitting clock models..."):
        for i, offsets in enumerate(all_offsets):
            state = update_constellation_state(state, norad_id=60000 + i,
                                               times=times, clock_offsets=offsets,
                                               t_now=times[-1])

    ens_offset, ens_sigma = estimate_ensemble_clock(state, times[-1])

    console.print(f"\n  Individual clock σ: ~{np.mean([c.sigma for c in state.clocks.values()])*1e9:.2f} ns")
    console.print(f"  Ensemble σ:         [green]{ens_sigma*1e9:.3f} ns[/green] ({ens_sigma*3e8:.3f} m)")
    console.print(f"  Theoretical σ/√N:   {np.mean([c.sigma for c in state.clocks.values()])*1e9/np.sqrt(n_sats):.3f} ns")

    if plot:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # Individual clocks
        for i, offsets in enumerate(all_offsets[:20]):  # Show first 20
            ax1.plot(times / 60, offsets * 1e9, linewidth=0.3, alpha=0.6)
        ax1.set_ylabel("Clock offset [ns]")
        ax1.set_title(f"Individual satellite clocks (showing 20 of {n_sats})")
        ax1.grid(True, alpha=0.3)

        # Ensemble average
        ensemble = np.mean(all_offsets, axis=0)
        ax2.plot(times / 60, ensemble * 1e9, "b-", linewidth=1, label="Ensemble mean")
        ax2.axhline(0, color="red", linewidth=0.5, linestyle="--")
        ax2.set_xlabel("Time [min]")
        ax2.set_ylabel("Ensemble offset [ns]")
        ax2.set_title(f"Constellation ensemble (σ = {ens_sigma*1e9:.3f} ns)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# EKF simulation
# ---------------------------------------------------------------------------


@main.command("sim-ekf")
@click.option("--lat", default=59.92, type=float, help="Rover latitude [deg]")
@click.option("--lon", default=10.79, type=float, help="Rover longitude [deg]")
@click.option("--alt", default=0.0, type=float, help="Rover altitude [m]")
@click.option("--ref-lat", default=59.66, type=float, help="Reference station latitude [deg]")
@click.option("--ref-lon", default=10.77, type=float, help="Reference station longitude [deg]")
@click.option("--n-sats", default=10, type=int, help="Satellites per epoch")
@click.option("--n-epochs", default=60, type=int, help="Number of 1-s epochs")
@click.option("--noise-ns", default=5.0, type=float, help="TDOA noise [ns]")
@click.option("--plot/--no-plot", default=True, help="Show convergence plot")
def sim_ekf_cmd(lat, lon, alt, ref_lat, ref_lon, n_sats, n_epochs, noise_ns, plot):
    """Simulate EKF positioning convergence."""
    import numpy as np
    from .core.coordinates import geodetic_to_ecef
    from .core import C, STARLINK_ALTITUDE_M, EARTH_RADIUS_M
    from .tdoa.correlator import simulate_tdoa
    from .kalman import create_ekf, predict, update_tdoa

    rover_ecef = geodetic_to_ecef(lat, lon, alt)
    ref_ecef = geodetic_to_ecef(ref_lat, ref_lon, 0.0)
    r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M
    rng = np.random.default_rng(42)

    console.print(f"[bold]EKF Simulation[/bold] ({n_sats} sats, {n_epochs} epochs, {noise_ns} ns noise)")

    # Generate satellite constellation (moving slightly per epoch)
    sat_series = []
    tdoa_series = []
    for epoch in range(n_epochs):
        sats = []
        tdoas = []
        for j in range(n_sats):
            angle = 2 * np.pi * j / n_sats + epoch * 0.002
            phi = rng.uniform(-0.3, 0.3) + np.radians(lat)
            x = r_orbit * np.cos(phi) * np.cos(angle + np.radians(lon))
            y = r_orbit * np.cos(phi) * np.sin(angle + np.radians(lon))
            z = r_orbit * np.sin(phi)
            sats.append([x, y, z])
            tdoa_val = simulate_tdoa(
                rover_ecef, ref_ecef, np.array([x, y, z]),
                clock_noise_s=noise_ns * 1e-9, measurement_noise_s=1e-9,
            )
            tdoas.append(tdoa_val)
        sat_series.append(np.array(sats))
        tdoa_series.append(np.array(tdoas) * C)  # Convert s → m for EKF

    # Run EKF
    init_pos = rover_ecef + rng.standard_normal(3) * 50
    state = create_ekf(init_pos, position_sigma_m=100.0)
    errors = []
    sigmas = []

    for i in range(n_epochs):
        state = predict(state, dt_s=1.0)
        state = update_tdoa(state, sat_series[i], ref_ecef, tdoa_series[i],
                            measurement_sigma_m=noise_ns * 1e-9 * C)
        err = np.linalg.norm(state.position_ecef - rover_ecef)
        errors.append(err)
        sigmas.append(np.linalg.norm(state.position_sigma_m))

    table = Table(title="EKF Convergence")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Initial error", f"{errors[0]:.2f} m")
    table.add_row("Final error", f"[green]{errors[-1]:.2f} m[/green]")
    table.add_row("Final σ (3D)", f"{sigmas[-1]:.2f} m")
    table.add_row("Clock bias", f"{state.clock_bias_s*1e9:.2f} ns")
    table.add_row("Updates", str(state.n_updates))
    console.print(table)

    if plot:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        epochs_arr = np.arange(1, n_epochs + 1)

        ax1.semilogy(epochs_arr, errors, "b-", label="3D error")
        ax1.semilogy(epochs_arr, sigmas, "r--", label="3D σ")
        ax1.set_ylabel("Error / σ [m]")
        ax1.set_title(f"EKF convergence ({n_sats} sats, {noise_ns} ns noise)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs_arr, state.innovation_history, "g-")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Normalized innovation")
        ax2.axhline(1.0, color="red", linestyle="--", alpha=0.5, label="Expected ≈1")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------


@main.command("sim-ekf-full")
@click.option("--n-sats", default=12, type=int, help="Number of satellites")
@click.option("--n-epochs", default=120, type=int, help="Number of epochs")
@click.option("--seed", default=42, type=int, help="Random seed")
def sim_ekf_full_cmd(n_sats, n_epochs, seed):
    """Run full multi-state EKF simulation (position + clocks + atmosphere)."""
    from .kalman_full import simulate_full_ekf

    with console.status(f"[bold green]Running full EKF ({n_sats} sats, {n_epochs} epochs)..."):
        result = simulate_full_ekf(n_sats=n_sats, n_epochs=n_epochs, seed=seed)

    table = Table(title="Full Multi-State EKF Results")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("State vector size", str(result["n_states"]))
    table.add_row("Satellites", str(n_sats))
    table.add_row("Epochs", str(result["n_epochs"]))
    table.add_row("Final position error", f"{result['final_position_error_m']:.2f} m")
    table.add_row("Final ZWD error", f"{result['final_zwd_error_m']*100:.2f} cm")
    table.add_row("Final clock error", f"{result['clock_errors'][-1]:.1f} m")
    table.add_row("Best position error", f"{min(result['position_errors']):.2f} m")
    console.print(table)


# ---------------------------------------------------------------------------


@main.command("sim-e2e")
@click.option("--n-sats", default=8, type=int, help="Number of satellites")
@click.option("--snr-db", default=15.0, type=float, help="IQ SNR [dB]")
@click.option("--seed", default=42, type=int, help="Random seed")
def sim_e2e_cmd(n_sats, snr_db, seed):
    """Run end-to-end pipeline: IQ → TDOA → position."""
    from .pipeline import run_e2e_pipeline, print_pipeline_result
    with console.status("[bold green]Running E2E pipeline..."):
        result = run_e2e_pipeline(n_satellites=n_sats, snr_db=snr_db, seed=seed)
    print_pipeline_result(result)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


@main.command("monte-carlo")
@click.option("--sweep", type=click.Choice(["snr", "sats", "baseline"]),
              default="snr", help="Parameter to sweep")
@click.option("--n-trials", default=50, type=int, help="Trials per point")
@click.option("--plot/--no-plot", default=True, help="Show plot")
def monte_carlo_cmd(sweep, n_trials, plot):
    """Run Monte Carlo position accuracy analysis."""
    from .monte_carlo import sweep_snr, sweep_n_satellites, sweep_baseline, plot_monte_carlo

    sweep_fn = {"snr": sweep_snr, "sats": sweep_n_satellites, "baseline": sweep_baseline}[sweep]
    console.print(f"[bold]Monte Carlo sweep:[/bold] {sweep} ({n_trials} trials/point)")

    with console.status("[bold green]Running Monte Carlo..."):
        result = sweep_fn(n_trials=n_trials)

    table = Table(title=f"Monte Carlo: {result.parameter_name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Mean 3D error", f"{result.error_3d_mean[-1]:.2f} m")
    table.add_row("95th percentile", f"{result.error_3d_p95[-1]:.2f} m")
    table.add_row("Convergence rate", f"{result.convergence_rate[-1]*100:.1f}%")
    console.print(table)

    if plot:
        plot_monte_carlo(result)


# ---------------------------------------------------------------------------
# NTRIP test
# ---------------------------------------------------------------------------


@main.command("ntrip-test")
@click.option("--host", default="cpos.kartverket.no", help="NTRIP caster host")
@click.option("--port", default=2101, type=int, help="NTRIP caster port")
def ntrip_test_cmd(host, port):
    """Test NTRIP connection to Kartverket CPOS."""
    from .gnss.ntrip import NtripClient

    console.print(f"[bold]NTRIP Test[/bold] → {host}:{port}")

    client = NtripClient(host=host, port=port)
    with console.status("[bold green]Fetching sourcetable..."):
        try:
            sources = client.get_sourcetable()
        except Exception as e:
            console.print(f"[red]✗ Connection failed:[/red] {e}")
            return

    table = Table(title=f"NTRIP Sourcetable ({len(sources)} mountpoints)")
    table.add_column("Mountpoint", style="cyan")
    table.add_column("Format")
    table.add_column("Nav System")
    table.add_column("Country")

    for src in sources[:30]:
        table.add_row(src.name, src.format, src.nav_system, src.country)

    console.print(table)


# ---------------------------------------------------------------------------
# Dish telemetry logger
# ---------------------------------------------------------------------------
# IQ capture
# ---------------------------------------------------------------------------


@main.command("iq-capture")
@click.option("--duration", default=1.0, type=float, help="Capture duration [s]")
@click.option("--freq", default=1.55e9, type=float, help="Center frequency [Hz]")
@click.option("--rate", default=2.4e6, type=float, help="Sample rate [Hz]")
@click.option("--gain", default=40.0, type=float, help="RF gain [dB]")
@click.option("--backend", type=click.Choice(["auto", "rtlsdr", "usrp", "sim"]),
              default="auto", help="SDR backend")
@click.option("--output-dir", default=None, type=str, help="Output directory")
@click.option("--station", default="station_a", help="Station name")
def iq_capture_cmd(duration, freq, rate, gain, backend, output_dir, station):
    """Capture IQ samples from SDR hardware (or simulated)."""
    from .signal.sdr_capture import (
        CaptureConfig, capture_iq, detect_backend,
        SimulatedBackend, RtlSdrBackend, UsrpBackend,
    )
    from .signal.iq_recording import IQMetadata, save_iq

    config = CaptureConfig(
        center_freq_hz=freq, sample_rate_hz=rate,
        gain_db=gain, duration_s=duration, station_name=station,
    )

    if backend == "auto":
        sdr = detect_backend()
    elif backend == "rtlsdr":
        sdr = RtlSdrBackend()
    elif backend == "usrp":
        sdr = UsrpBackend()
    else:
        sdr = SimulatedBackend()

    console.print(f"[bold]IQ Capture[/bold] — {sdr.name}")
    console.print(f"  fc={freq/1e6:.1f} MHz, fs={rate/1e6:.1f} MS/s, {duration}s")

    with console.status(f"[bold green]Capturing {duration}s of IQ data..."):
        result = capture_iq(config, sdr)

    console.print(f"[green]✓[/green] Captured {result.n_samples} samples "
                  f"({result.n_samples * 8 / 1e6:.1f} MB)")

    from pathlib import Path
    out = Path(output_dir) if output_dir else None
    meta = IQMetadata(
        center_freq_hz=freq, sample_rate_hz=rate,
        timestamp_unix=result.timestamp_unix, gain_db=gain,
        n_samples=result.n_samples, station_name=station,
    )
    filepath = save_iq(result.samples, meta, output_dir=out)
    console.print(f"[green]✓[/green] Saved to {filepath}")


# ---------------------------------------------------------------------------
# Dish telemetry logger
# ---------------------------------------------------------------------------


@main.command("dish-log")
@click.option("--duration", default=60, type=int, help="Recording duration [s]")
@click.option("--interval", default=1.0, type=float, help="Sample interval [s]")
@click.option("--output-dir", default=None, type=str, help="Output directory")
def dish_log_cmd(duration, interval, output_dir):
    """Record Starlink dish telemetry via gRPC."""
    from .dish.logger import DishLogger
    from pathlib import Path

    out_path = Path(output_dir) if output_dir else None
    logger = DishLogger(output_dir=out_path)

    console.print(f"[bold]Dish Logger[/bold] — {duration}s @ {interval}s interval")
    console.print("[dim]Connecting to dish at 192.168.100.1...[/dim]")

    try:
        filepath = logger.start(interval_s=interval, duration_s=float(duration))
        console.print(f"[green]✓[/green] Saved to {filepath}")
    except Exception as e:
        console.print(f"[red]✗ Dish connection failed:[/red] {e}")
        console.print("[dim]Make sure you're on the Starlink local network (192.168.100.1)[/dim]")


# ---------------------------------------------------------------------------
# System info
# ---------------------------------------------------------------------------


@main.command("spacetrack")
@click.option("--output", default=None, type=str, help="Output TLE file path")
def spacetrack_cmd(output):
    """Fetch Starlink TLE from Space-Track.org (needs credentials)."""
    import os
    from .orbit.spacetrack import SpaceTrackClient

    user = os.environ.get("SPACETRACK_USER")
    password = os.environ.get("SPACETRACK_PASS")

    if not user or not password:
        console.print("[red]✗ Space-Track credentials not set[/red]")
        console.print("[dim]Set SPACETRACK_USER and SPACETRACK_PASS environment variables.[/dim]")
        console.print("[dim]Register at https://www.space-track.org/auth/createAccount[/dim]")
        return

    client = SpaceTrackClient(user, password)
    console.print(f"[bold]Space-Track[/bold] — user: {user}")

    with console.status("[bold green]Authenticating..."):
        try:
            client.authenticate()
        except Exception as e:
            console.print(f"[red]✗ Authentication failed:[/red] {e}")
            return

    console.print("[green]✓[/green] Authenticated")

    from pathlib import Path
    out_path = Path(output) if output else None

    with console.status("[bold green]Fetching Starlink TLE..."):
        try:
            filepath = client.fetch_starlink_tle(output_path=out_path)
        except Exception as e:
            console.print(f"[red]✗ Fetch failed:[/red] {e}")
            return

    console.print(f"[green]✓[/green] TLE saved to {filepath}")


@main.command("info")
def info_cmd():
    """Show system constants and configuration."""
    from .core import (
        C, STARLINK_ALTITUDE_M, STARLINK_VELOCITY_MS,
        STARLINK_ORBITAL_PERIOD_S, KU_BAND_CENTER_HZ, KU_WAVELENGTH_M,
    )

    table = Table(title="Starlink LEO-PNT System Info")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="bold")
    table.add_column("Unit", style="dim")

    table.add_row("Speed of light", f"{C:.0f}", "m/s")
    table.add_row("Starlink altitude", f"{STARLINK_ALTITUDE_M/1000:.0f}", "km")
    table.add_row("Orbital velocity", f"{STARLINK_VELOCITY_MS:.0f}", "m/s")
    table.add_row("Orbital period", f"{STARLINK_ORBITAL_PERIOD_S:.0f}", "s")
    table.add_row("Ku-band center", f"{KU_BAND_CENTER_HZ/1e9:.2f}", "GHz")
    table.add_row("Ku wavelength", f"{KU_WAVELENGTH_M*100:.3f}", "cm")
    table.add_row("Max Doppler @ Ku", f"{STARLINK_VELOCITY_MS * KU_BAND_CENTER_HZ / C / 1000:.0f}", "kHz")

    console.print(table)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


@main.command("dashboard")
@click.option("--port", default=8050, type=int, help="Server port")
@click.option("--no-browser", is_flag=True, help="Don't open browser automatically")
def dashboard_cmd(port: int, no_browser: bool):
    """Launch interactive web dashboard (Dash/Plotly)."""
    from .viz.dashboard import create_app

    console.print("[bold]Starlink LEO-PNT Dashboard[/bold]")
    console.print(f"  Starting on [cyan]http://127.0.0.1:{port}[/cyan]")

    app = create_app()

    if not no_browser:
        import webbrowser
        import threading
        threading.Timer(2.0, webbrowser.open, args=[f"http://127.0.0.1:{port}"]).start()

    app.run(host="127.0.0.1", port=port, debug=False)


# ---------------------------------------------------------------------------
# Constellation animation
# ---------------------------------------------------------------------------


@main.command("animation")
@click.option("--planes", default=6, type=int, help="Number of orbital planes")
@click.option("--sats-per-plane", default=8, type=int, help="Satellites per plane")
@click.option("--frames", default=120, type=int, help="Animation frames")
@click.option("--save", default=None, type=str, help="Save to HTML file instead of showing")
def animation_cmd(planes: int, sats_per_plane: int, frames: int, save: str | None):
    """Show 3D animated Starlink constellation on globe."""
    from .viz.animation import create_constellation_animation

    console.print("[bold]Constellation Animation[/bold]")
    console.print(f"  {planes} planes × {sats_per_plane} sats = {planes * sats_per_plane} total")

    with console.status("[bold green]Generating animation..."):
        fig = create_constellation_animation(
            n_planes=planes, sats_per_plane=sats_per_plane, n_frames=frames,
        )

    if save:
        fig.write_html(save)
        console.print(f"[green]✓[/green] Saved to {save}")
    else:
        fig.show()
        console.print("[green]✓[/green] Animation opened in browser")


# ---------------------------------------------------------------------------
# IQ file tools
# ---------------------------------------------------------------------------


@main.command("iq-info")
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--format", "fmt", default=None, help="Force format (cf32/cu8/cs8/ci16/wav/sigmf/npy)")
@click.option("--sample-rate", default=None, type=float, help="Sample rate [Hz] (for raw files)")
@click.option("--center-freq", default=None, type=float, help="Center frequency [Hz]")
def iq_info_cmd(filepath, fmt, sample_rate, center_freq):
    """Show metadata and statistics for an IQ file."""
    from pathlib import Path
    from .signal.iq_loader import load_iq_file

    with console.status("[bold green]Loading IQ file..."):
        iq = load_iq_file(Path(filepath), sample_rate=sample_rate,
                          center_freq=center_freq, format_hint=fmt)

    table = Table(title=f"IQ File: {filepath}")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="bold")

    table.add_row("Format", iq.format_name)
    table.add_row("Samples", f"{iq.n_samples:,}")
    table.add_row("Size", f"{iq.size_mb:.2f} MB")
    if iq.sample_rate:
        table.add_row("Sample rate", f"{iq.sample_rate/1e6:.3f} MS/s")
    if iq.center_freq:
        table.add_row("Center freq", f"{iq.center_freq/1e6:.3f} MHz")
    if iq.duration_s is not None:
        table.add_row("Duration", f"{iq.duration_s:.4f} s ({iq.duration_s*1000:.1f} ms)")

    import numpy as np
    s = iq.samples
    table.add_row("Mean power", f"{10*np.log10(np.mean(np.abs(s)**2) + 1e-30):.1f} dBFS")
    table.add_row("Peak power", f"{10*np.log10(np.max(np.abs(s)**2) + 1e-30):.1f} dBFS")
    table.add_row("DC offset (I)", f"{np.mean(s.real):.4f}")
    table.add_row("DC offset (Q)", f"{np.mean(s.imag):.4f}")
    table.add_row("I/Q imbalance", f"{np.std(s.real)/np.std(s.imag):.4f} (ideal=1.0)")

    console.print(table)


@main.command("iq-convert")
@click.argument("input_file", type=click.Path(exists=True))
@click.argument("output_file", type=click.Path())
@click.option("--input-format", default=None, help="Input format hint")
@click.option("--output-format", default="cf32", type=click.Choice(["cf32", "sigmf", "wav", "npy"]))
@click.option("--sample-rate", default=None, type=float, help="Sample rate [Hz]")
@click.option("--center-freq", default=None, type=float, help="Center frequency [Hz]")
@click.option("--max-samples", default=None, type=int, help="Limit number of samples")
def iq_convert_cmd(input_file, output_file, input_format, output_format,
                   sample_rate, center_freq, max_samples):
    """Convert IQ file between formats."""
    from pathlib import Path
    from .signal.iq_loader import convert_iq

    console.print(f"[bold]IQ Convert[/bold]: {input_file} → {output_file} ({output_format})")

    with console.status("[bold green]Converting..."):
        out = convert_iq(input_file, output_file, output_format=output_format,
                         sample_rate=sample_rate, center_freq=center_freq,
                         max_samples=max_samples)

    console.print(f"[green]✓[/green] Saved to {out}")


@main.command("iq-spectrum")
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--sample-rate", default=None, type=float, help="Sample rate [Hz]")
@click.option("--center-freq", default=None, type=float, help="Center frequency [Hz]")
@click.option("--format", "fmt", default=None, help="Force format")
@click.option("--nfft", default=4096, type=int, help="FFT size")
@click.option("--waterfall/--no-waterfall", default=True, help="Show waterfall")
def iq_spectrum_cmd(filepath, sample_rate, center_freq, fmt, nfft, waterfall):
    """Analyze spectrum of IQ file (PSD + waterfall + peaks)."""
    from pathlib import Path
    from .signal.iq_loader import load_iq_file
    from .signal.spectrum import compute_psd, compute_waterfall, find_peaks as find_spec_peaks

    with console.status("[bold green]Loading IQ file..."):
        iq = load_iq_file(Path(filepath), sample_rate=sample_rate,
                          center_freq=center_freq, format_hint=fmt)

    sr = iq.sample_rate or sample_rate
    if not sr:
        console.print("[red]✗ Sample rate required for raw files (--sample-rate)[/red]")
        return

    cf = iq.center_freq or center_freq

    console.print(f"[bold]Spectrum Analysis[/bold]: {iq.n_samples:,} samples @ {sr/1e6:.3f} MS/s")

    with console.status("[bold green]Computing PSD..."):
        spec = compute_psd(iq.samples, sr, nfft=nfft, center_freq=cf)

    peaks = find_spec_peaks(spec, min_snr_db=6.0)

    console.print(f"  Noise floor: [yellow]{spec.noise_floor_db:.1f} dBFS[/yellow]")
    console.print(f"  Peak:        [green]{spec.peak_power_db:.1f} dBFS[/green] "
                  f"@ {spec.peak_freq_hz/1e6:.4f} MHz")
    console.print(f"  SNR:         [cyan]{spec.snr_db:.1f} dB[/cyan]")
    console.print(f"  RBW:         {spec.rbw_hz:.1f} Hz")

    if peaks:
        table = Table(title=f"Detected Peaks ({len(peaks)})")
        table.add_column("#", style="dim", justify="right")
        table.add_column("Frequency", style="cyan")
        table.add_column("Power", style="bold")
        table.add_column("SNR", style="green")
        table.add_column("BW (-3dB)", style="yellow")

        for i, p in enumerate(peaks[:20]):
            table.add_row(
                str(i + 1),
                f"{p.freq_hz/1e6:.4f} MHz",
                f"{p.power_db:.1f} dBFS",
                f"{p.snr_db:.1f} dB",
                f"{p.bandwidth_hz/1e3:.1f} kHz",
            )
        console.print(table)
    else:
        console.print("[yellow]No peaks found above threshold.[/yellow]")

    import matplotlib.pyplot as plt
    import numpy as np

    if waterfall:
        with console.status("[bold green]Computing waterfall..."):
            wf = compute_waterfall(iq.samples, sr, nfft=min(nfft, 2048), center_freq=cf)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [1, 2]})
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(14, 5))

    # PSD plot
    ax1.plot(spec.freqs_hz / 1e6, spec.power_dbfs, "b-", linewidth=0.5)
    ax1.axhline(spec.noise_floor_db, color="orange", linestyle="--", linewidth=0.5,
                label=f"Noise floor: {spec.noise_floor_db:.1f} dBFS")
    for p in peaks[:10]:
        ax1.axvline(p.freq_hz / 1e6, color="red", linestyle=":", linewidth=0.5, alpha=0.5)
    ax1.set_ylabel("Power [dBFS]")
    ax1.set_title(f"PSD — {filepath}")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    if not waterfall:
        ax1.set_xlabel("Frequency [MHz]")

    if waterfall:
        im = ax2.pcolormesh(wf.times_s * 1000, wf.freqs_hz / 1e6, wf.power_dbfs,
                            shading="auto", cmap="viridis")
        ax2.set_xlabel("Time [ms]")
        ax2.set_ylabel("Frequency [MHz]")
        ax2.set_title("Waterfall")
        plt.colorbar(im, ax=ax2, label="dBFS")

    plt.tight_layout()
    plt.show()


@main.command("iq-detect")
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--sample-rate", default=None, type=float, help="Sample rate [Hz]")
@click.option("--center-freq", default=None, type=float, help="Center frequency [Hz]")
@click.option("--format", "fmt", default=None, help="Force format")
@click.option("--min-snr", default=6.0, type=float, help="Minimum SNR [dB]")
def iq_detect_cmd(filepath, sample_rate, center_freq, fmt, min_snr):
    """Detect and classify signals in IQ file (Starlink candidate identification)."""
    from pathlib import Path
    from .signal.iq_loader import load_iq_file
    from .signal.detector import scan_for_starlink

    with console.status("[bold green]Loading IQ file..."):
        iq = load_iq_file(Path(filepath), sample_rate=sample_rate,
                          center_freq=center_freq, format_hint=fmt)

    sr = iq.sample_rate or sample_rate
    if not sr:
        console.print("[red]✗ Sample rate required (--sample-rate)[/red]")
        return

    cf = iq.center_freq or center_freq
    console.print(f"[bold]Signal Detection[/bold]: {iq.n_samples:,} samples @ {sr/1e6:.3f} MS/s")

    with console.status("[bold green]Scanning for signals..."):
        result = scan_for_starlink(iq.samples, sr, center_freq=cf, min_snr_db=min_snr)

    if not result.signals:
        console.print("[yellow]No signals detected.[/yellow]")
        return

    table = Table(title=f"Detected Signals ({len(result.signals)}, "
                        f"{result.n_candidates} Starlink candidates)")
    table.add_column("#", style="dim", justify="right")
    table.add_column("Freq", style="cyan")
    table.add_column("Power", style="bold")
    table.add_column("Drift", style="yellow")
    table.add_column("Starlink?", justify="center")
    table.add_column("Confidence")
    table.add_column("Notes", style="dim")

    for i, sig in enumerate(result.signals):
        is_sl = "[green]✓[/green]" if sig.is_starlink_candidate else "[dim]—[/dim]"
        conf_color = "green" if sig.confidence > 0.7 else "yellow" if sig.confidence > 0.4 else "red"
        table.add_row(
            str(i + 1),
            f"{sig.center_freq_hz/1e6:.4f} MHz",
            f"{sig.power_db:.1f} dB",
            f"{sig.doppler_rate_hz_s:.0f} Hz/s",
            is_sl,
            f"[{conf_color}]{sig.confidence:.0%}[/{conf_color}]",
            sig.notes[:50],
        )

    console.print(table)


if __name__ == "__main__":
    main()
