//! CLI entry point.
//!

use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use nalgebra::Vector3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

use crate::clock::estimator::{
    estimate_ensemble_clock, fit_satellite_clock, simulate_constellation_clocks,
    ConstellationClockState,
};
use crate::core::coordinates::{ecef_to_geodetic, geodetic_to_ecef};
use crate::core::{C, EARTH_RADIUS_M, KU_BAND_CENTER_HZ, STARLINK_ALTITUDE_M};
use crate::kalman::run_ekf_simulation;
use crate::monte_carlo::{sweep_baseline, sweep_n_satellites, sweep_snr};
use crate::orbit::doppler::predict_doppler;
use crate::orbit::passes::{find_visible_satellites, predict_passes};
use crate::orbit::tle::{extract_norad_id, fetch_tle_celestrak, get_latest_tle, parse_tle_file};
use crate::pipeline::{run_e2e_pipeline, PipelineOptions};
use crate::tdoa::correlator::simulate_tdoa;
use crate::tdoa::solver::solve_position_tdoa;

#[derive(Parser)]
#[command(name = "starlinkpnt", version, about = "StarlinkPNT")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Show system constants and configuration.
    Info,
    /// Download latest Starlink TLE from CelesTrak.
    #[command(name = "fetch-tle")]
    FetchTle {
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Show currently visible Starlink satellites.
    Visible {
        #[arg(long)]
        lat: f64,
        #[arg(long)]
        lon: f64,
        #[arg(long, default_value_t = 0.0)]
        alt: f64,
        #[arg(long = "min-elev", default_value_t = 10.0)]
        min_elev: f64,
    },
    /// Predict Starlink satellite passes.
    Passes {
        #[arg(long)]
        lat: f64,
        #[arg(long)]
        lon: f64,
        #[arg(long, default_value_t = 0.0)]
        alt: f64,
        #[arg(long, default_value_t = 6.0)]
        hours: f64,
        #[arg(long = "min-elev", default_value_t = 10.0)]
        min_elev: f64,
    },
    /// Predict Doppler shift for a satellite pass.
    Doppler {
        #[arg(long)]
        lat: f64,
        #[arg(long)]
        lon: f64,
        #[arg(long, default_value_t = 0.0)]
        alt: f64,
        #[arg(long, default_value_t = 600.0)]
        duration: f64,
        #[arg(long = "norad-id")]
        norad_id: Option<i32>,
    },
    /// Simulate TDOA positioning (software-only test).
    #[command(name = "sim-tdoa")]
    SimTdoa {
        #[arg(long)]
        lat: f64,
        #[arg(long)]
        lon: f64,
        #[arg(long, default_value_t = 0.0)]
        alt: f64,
        #[arg(long = "ref-lat")]
        ref_lat: f64,
        #[arg(long = "ref-lon")]
        ref_lon: f64,
        #[arg(long = "ref-alt", default_value_t = 0.0)]
        ref_alt: f64,
        #[arg(long = "n-sats", default_value_t = 8)]
        n_sats: usize,
        #[arg(long = "noise-ns", default_value_t = 5.0)]
        noise_ns: f64,
    },
    /// Simulate EKF positioning convergence.
    #[command(name = "sim-ekf")]
    SimEkf {
        #[arg(long = "n-sats", default_value_t = 10)]
        n_sats: usize,
        #[arg(long = "n-epochs", default_value_t = 60)]
        n_epochs: usize,
        #[arg(long = "noise-ns", default_value_t = 5.0)]
        noise_ns: f64,
    },
    /// Simulate constellation clock estimation.
    #[command(name = "sim-clock")]
    SimClock {
        #[arg(long = "n-sats", default_value_t = 100)]
        n_sats: usize,
    },
    /// Run Monte Carlo position accuracy analysis.
    #[command(name = "monte-carlo")]
    MonteCarlo {
        #[arg(long, default_value = "snr")]
        sweep: String,
        #[arg(long = "n-trials", default_value_t = 50)]
        n_trials: usize,
    },
    /// Run end-to-end pipeline: IQ -> TDOA -> position.
    #[command(name = "sim-e2e")]
    SimE2e {
        #[arg(long = "n-sats", default_value_t = 8)]
        n_sats: usize,
        #[arg(long = "snr-db", default_value_t = 10.0)]
        snr_db: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info => cmd_info(),
        Commands::FetchTle { output_dir } => cmd_fetch_tle(output_dir),
        Commands::Visible {
            lat,
            lon,
            alt,
            min_elev,
        } => cmd_visible(lat, lon, alt, min_elev),
        Commands::Passes {
            lat,
            lon,
            alt,
            hours,
            min_elev,
        } => cmd_passes(lat, lon, alt, hours, min_elev),
        Commands::Doppler {
            lat,
            lon,
            alt,
            duration,
            norad_id,
        } => cmd_doppler(lat, lon, alt, duration, norad_id),
        Commands::SimTdoa {
            lat,
            lon,
            alt,
            ref_lat,
            ref_lon,
            ref_alt,
            n_sats,
            noise_ns,
        } => cmd_sim_tdoa(lat, lon, alt, ref_lat, ref_lon, ref_alt, n_sats, noise_ns),
        Commands::SimEkf {
            n_sats,
            n_epochs,
            noise_ns,
        } => cmd_sim_ekf(n_sats, n_epochs, noise_ns),
        Commands::SimClock { n_sats } => cmd_sim_clock(n_sats),
        Commands::MonteCarlo { sweep, n_trials } => cmd_monte_carlo(&sweep, n_trials),
        Commands::SimE2e {
            n_sats,
            snr_db,
            seed,
        } => cmd_sim_e2e(n_sats, snr_db, seed),
    }
}

fn cmd_info() -> Result<()> {
    println!("StarlinkPNT System Info");
    println!("  Speed of light     : {:.0} m/s", C);
    println!(
        "  Starlink altitude  : {:.0} km",
        STARLINK_ALTITUDE_M / 1000.0
    );
    println!(
        "  Orbital velocity   : {:.0} m/s",
        crate::core::starlink_velocity_ms()
    );
    println!(
        "  Orbital period     : {:.0} s",
        crate::core::starlink_orbital_period_s()
    );
    println!("  Ku-band center     : {:.2} GHz", KU_BAND_CENTER_HZ / 1e9);
    println!(
        "  Ku wavelength      : {:.3} cm",
        crate::core::KU_WAVELENGTH_M * 100.0
    );
    Ok(())
}

fn cmd_fetch_tle(output_dir: Option<PathBuf>) -> Result<()> {
    let path = fetch_tle_celestrak(output_dir.as_deref())?;
    let entries = parse_tle_file(&path)?;
    println!("TLE saved to {}", path.display());
    println!("  {} satellites in catalog", entries.len());
    Ok(())
}

fn cmd_visible(lat: f64, lon: f64, alt: f64, min_elev: f64) -> Result<()> {
    let sats = find_visible_satellites(lat, lon, alt, None, min_elev, None)?;
    println!("Visible Starlink satellites ({}):", sats.len());
    println!(
        "{:>7}  {:22}  {:>7}  {:>7}  {:>12}  {:>10}",
        "NORAD", "Name", "Elev", "Azim", "Range[km]", "Dopp[kHz]"
    );
    for s in sats.iter().take(50) {
        let doppler_hz = -s.range_rate_ms * KU_BAND_CENTER_HZ / C;
        println!(
            "{:>7}  {:22}  {:>6.1}°  {:>6.1}°  {:>12.0}  {:>10.1}",
            s.norad_id,
            s.name.trim(),
            s.elevation_deg,
            s.azimuth_deg,
            s.range_m / 1000.0,
            doppler_hz / 1000.0
        );
    }
    Ok(())
}

fn cmd_passes(lat: f64, lon: f64, alt: f64, hours: f64, min_elev: f64) -> Result<()> {
    let passes = predict_passes(lat, lon, alt, None, hours, min_elev, 10.0, None)?;
    println!("Starlink passes ({} found, next {hours}h):", passes.len());
    for p in passes.iter().take(50) {
        println!(
            "  {}  rise {}  peak {} ({:.1}°)  set {}  {:.0}s",
            p.name.trim(),
            p.rise_time.format("%H:%M:%S"),
            p.peak_time.format("%H:%M:%S"),
            p.peak_elevation_deg,
            p.set_time.format("%H:%M:%S"),
            p.duration_s
        );
    }
    Ok(())
}

fn cmd_doppler(lat: f64, lon: f64, alt: f64, duration: f64, norad_id: Option<i32>) -> Result<()> {
    let path = get_latest_tle(None)
        .ok_or_else(|| anyhow::anyhow!("No TLE file. Run 'starlinkpnt fetch-tle'."))?;
    let entries = parse_tle_file(&path)?;

    let (name, l1, l2) = if let Some(id) = norad_id {
        let mut chosen = None;
        for (name, l1, l2) in entries {
            if extract_norad_id(&l1).unwrap_or(-1) == id {
                chosen = Some((name, l1, l2));
                break;
            }
        }
        chosen.ok_or_else(|| anyhow::anyhow!("NORAD ID {id} not found in TLE"))?
    } else {
        let sats = find_visible_satellites(lat, lon, alt, None, 10.0, Some(&path))?;
        let best = sats
            .first()
            .ok_or_else(|| anyhow::anyhow!("No visible satellites"))?;
        let mut chosen = None;
        for (name, l1, l2) in entries {
            if extract_norad_id(&l1).unwrap_or(-1) == best.norad_id {
                chosen = Some((name, l1, l2));
                break;
            }
        }
        let (name, l1, l2) = chosen.ok_or_else(|| anyhow::anyhow!("TLE entry not found"))?;
        println!(
            "Using highest satellite: {} (NORAD {})",
            name.trim(),
            best.norad_id
        );
        (name, l1, l2)
    };

    let pred = predict_doppler(
        &l1,
        &l2,
        lat,
        lon,
        alt,
        None,
        duration,
        0.1,
        KU_BAND_CENTER_HZ,
    )?;
    let max_doppler = pred
        .doppler_hz
        .iter()
        .cloned()
        .fold(0.0f64, |a, b| a.max(b.abs()));
    let min_range = pred.range_m.iter().cloned().fold(f64::INFINITY, f64::min);
    println!("Satellite: {}", name.trim());
    println!(
        "  Max Doppler: {:.0} Hz ({:.1} kHz)",
        max_doppler,
        max_doppler / 1000.0
    );
    println!("  Min range:   {:.0} km", min_range / 1000.0);
    Ok(())
}

fn random_geometry(n_sats: usize, center: &Vector3<f64>, rng: &mut StdRng) -> Vec<Vector3<f64>> {
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;
    let mut out = Vec::with_capacity(n_sats);
    for _ in 0..n_sats {
        let theta: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);
        let phi: f64 = rng.gen_range(-0.3..0.3);
        out.push(
            *center
                + Vector3::new(
                    r_orbit * phi.cos() * theta.cos(),
                    r_orbit * phi.cos() * theta.sin(),
                    r_orbit * phi.sin(),
                ),
        );
    }
    out
}

fn cmd_sim_tdoa(
    lat: f64,
    lon: f64,
    alt: f64,
    ref_lat: f64,
    ref_lon: f64,
    ref_alt: f64,
    n_sats: usize,
    noise_ns: f64,
) -> Result<()> {
    let rover = geodetic_to_ecef(lat, lon, alt);
    let reference = geodetic_to_ecef(ref_lat, ref_lon, ref_alt);
    let mut rng = StdRng::seed_from_u64(42);
    let sats = random_geometry(n_sats, &rover, &mut rng);

    let tdoa: Vec<f64> = sats
        .iter()
        .map(|s| simulate_tdoa(&rover, &reference, s, noise_ns * 1e-9, 1e-9))
        .collect();

    let sol = solve_position_tdoa(&sats, &reference, &tdoa, Some(&reference), None)?;
    let (slat, slon, salt) = ecef_to_geodetic(
        sol.position_ecef.x,
        sol.position_ecef.y,
        sol.position_ecef.z,
    );
    let error = (sol.position_ecef - rover).norm();

    println!("TDOA Simulation");
    println!("  Rover:     {lat:.6}°N {lon:.6}°E {alt:.0}m");
    println!("  Reference: {ref_lat:.6}°N {ref_lon:.6}°E {ref_alt:.0}m");
    println!("  Baseline:  {:.0} m", (rover - reference).norm());
    println!();
    println!("Solved position: {slat:.6}°N {slon:.6}°E {salt:.1}m");
    println!("3D error:        {error:.2} m");
    println!("RMS residual:    {:.2} m", sol.rms_m);
    println!("GDOP/PDOP:       {:.2} / {:.2}", sol.gdop, sol.pdop);
    println!("Clock bias:      {:.2} ns", sol.clock_bias_s * 1e9);
    println!("Converged:       {}", sol.converged);
    Ok(())
}

fn cmd_sim_ekf(n_sats: usize, n_epochs: usize, noise_ns: f64) -> Result<()> {
    let rover = geodetic_to_ecef(59.92, 10.75, 30.0);
    let reference = geodetic_to_ecef(59.95, 10.80, 45.0);
    let mut rng = StdRng::seed_from_u64(42);

    let mut sat_series = Vec::with_capacity(n_epochs);
    let mut tdoa_series = Vec::with_capacity(n_epochs);

    for _ in 0..n_epochs {
        let sats = random_geometry(n_sats, &rover, &mut rng);
        let mut tdoa = Vec::with_capacity(n_sats);
        for s in &sats {
            let range_rover = (s - rover).norm();
            let range_ref = (s - reference).norm();
            let noise: f64 = rng.sample::<f64, _>(StandardNormal) * noise_ns * 1e-9 * C;
            tdoa.push(range_rover - range_ref + noise);
        }
        sat_series.push(sats);
        tdoa_series.push(tdoa);
    }

    let states = run_ekf_simulation(rover, reference, &sat_series, &tdoa_series, 1.0, 3.0, 42)?;
    let final_err = (states.last().unwrap().position_ecef() - rover).norm();
    println!("EKF convergence simulation");
    println!("  Epochs:       {n_epochs}");
    println!("  Satellites:   {n_sats}");
    println!(
        "  Initial err:  {:.2} m",
        (states[0].position_ecef() - rover).norm()
    );
    println!("  Final err:    {final_err:.2} m");
    Ok(())
}

fn cmd_sim_clock(n_sats: usize) -> Result<()> {
    let (times, offsets) = simulate_constellation_clocks(n_sats, 7200.0, 10.0, 20e-9, 5700.0, 42);
    let t_now = *times.last().unwrap();

    let mut state = ConstellationClockState::default();
    for (i, off) in offsets.iter().enumerate() {
        let clk = fit_satellite_clock(i as i32, &times, off, 5700.0);
        state.clocks.insert(i as i32, clk);
    }
    let (offset, sigma) = estimate_ensemble_clock(&state, t_now);

    println!("Constellation clock estimation");
    println!("  Satellites:      {n_sats}");
    println!("  Ensemble offset: {offset:.3e} s");
    println!(
        "  Ensemble sigma:  {sigma:.3e} s ({:.3} cm)",
        sigma * C * 100.0
    );
    Ok(())
}

fn cmd_monte_carlo(sweep: &str, n_trials: usize) -> Result<()> {
    let result = match sweep {
        "snr" => sweep_snr(10, (-5.0, 30.0), 15, n_trials, 42),
        "sats" => sweep_n_satellites((4, 30), 5.0, n_trials, 42),
        "baseline" => sweep_baseline(10, 5.0, (1.0, 200.0), 15, n_trials, 42),
        other => bail!("unknown sweep '{other}' (use snr|sats|baseline)"),
    };

    let best_3d = result
        .error_3d_mean
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let best_h = result
        .error_h_mean
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let best_v = result
        .error_v_mean
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let worst_conv = result
        .convergence_rate
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);

    println!("Monte Carlo: {}", result.parameter_name);
    println!("  Trials per point: {n_trials}");
    println!("  Best 3D error:    {best_3d:.2} m");
    println!("  Best horizontal:  {best_h:.2} m");
    println!("  Best vertical:    {best_v:.2} m");
    println!("  Min convergence:  {:.1}%", worst_conv * 100.0);
    Ok(())
}

fn cmd_sim_e2e(n_sats: usize, snr_db: f64, seed: u64) -> Result<()> {
    let opts = PipelineOptions {
        n_satellites: n_sats,
        snr_db,
        seed,
        ..Default::default()
    };
    let res = run_e2e_pipeline(&opts)?;
    let (lat, lon, alt) = ecef_to_geodetic(
        res.position_ecef.x,
        res.position_ecef.y,
        res.position_ecef.z,
    );
    println!("End-to-End Pipeline Result (Rust)");
    println!("  Solved:     {lat:.6}°N {lon:.6}°E {alt:.1}m");
    println!("  3D error:   {:.2} m", res.error_3d_m);
    println!("  East error: {:.2} m", res.error_enu_m.x);
    println!("  North err:  {:.2} m", res.error_enu_m.y);
    println!("  Up error:   {:.2} m", res.error_enu_m.z);
    println!("  TDOA RMS:   {:.2} ns", res.tdoa_rms_ns);
    println!("  Solver RMS: {:.2} m", res.solver_rms_m);
    println!("  GDOP:       {:.2}", res.gdop);
    println!(
        "  Satellites: {}/{} used",
        res.n_satellites_used, res.n_satellites
    );
    println!("  Accuracy:   ±{:.2} m horizontal (95%)", res.accuracy_95_m);
    println!(
        "              {:.2} m horizontal 1σ / {:.2} m vertical 1σ",
        res.accuracy_h_m, res.accuracy_v_m
    );
    println!("  Variance factor: {:.2}", res.variance_factor);
    println!("  Clock bias: {:.1} ns", res.clock_bias_s * 1e9);
    println!("  Quality:    {}", res.quality);
    for note in &res.suggestions {
        println!("    - {note}");
    }
    println!("  Converged:  {}", res.converged);
    Ok(())
}
