//! Monte Carlo accuracy analysis for TDOA positioning.

use nalgebra::Vector3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::core::coordinates::{ecef_to_enu, geodetic_to_ecef};
use crate::core::{EARTH_RADIUS_M, STARLINK_ALTITUDE_M};
use crate::tdoa::correlator::simulate_tdoa;
use crate::tdoa::solver::solve_position_tdoa;

/// Results from a Monte Carlo sweep.
#[derive(Debug, Clone)]
pub struct MonteCarloResult {
    pub parameter_name: String,
    pub parameter_values: Vec<f64>,
    pub error_3d_mean: Vec<f64>,
    pub error_3d_std: Vec<f64>,
    pub error_3d_p95: Vec<f64>,
    pub error_h_mean: Vec<f64>,
    pub error_v_mean: Vec<f64>,
    pub convergence_rate: Vec<f64>,
    pub n_trials: usize,
}

struct TrialStats {
    errors_3d: Vec<f64>,
    errors_h: Vec<f64>,
    errors_v: Vec<f64>,
    converged: usize,
}

fn generate_satellite_geometry(
    n_sats: usize,
    lat_deg: f64,
    lon_deg: f64,
    rng: &mut StdRng,
) -> Vec<Vector3<f64>> {
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;
    let mut out = Vec::with_capacity(n_sats);
    for _ in 0..n_sats {
        let theta: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);
        let phi: f64 = rng.gen_range(-0.3..0.3) + lat_deg.to_radians();
        out.push(Vector3::new(
            r_orbit * phi.cos() * (theta + lon_deg.to_radians()).cos(),
            r_orbit * phi.cos() * (theta + lon_deg.to_radians()).sin(),
            r_orbit * phi.sin(),
        ));
    }
    out
}

fn run_trials(
    n_trials: usize,
    rover_ecef: &Vector3<f64>,
    ref_ecef: &Vector3<f64>,
    sat_positions: &[Vector3<f64>],
    tdoa_noise_s: f64,
    rover_lat: f64,
    rover_lon: f64,
) -> TrialStats {
    let mut stats = TrialStats {
        errors_3d: Vec::new(),
        errors_h: Vec::new(),
        errors_v: Vec::new(),
        converged: 0,
    };

    for _ in 0..n_trials {
        let tdoa_s: Vec<f64> = sat_positions
            .iter()
            .map(|sat| simulate_tdoa(rover_ecef, ref_ecef, sat, tdoa_noise_s, 1e-10))
            .collect();

        if let Ok(sol) = solve_position_tdoa(sat_positions, ref_ecef, &tdoa_s, Some(ref_ecef), None)
        {
            if sol.converged {
                stats.converged += 1;
                let err = sol.position_ecef - rover_ecef;
                stats.errors_3d.push(err.norm());
                let enu = ecef_to_enu(&err, rover_lat, rover_lon);
                stats.errors_h.push((enu.x * enu.x + enu.y * enu.y).sqrt());
                stats.errors_v.push(enu.z.abs());
            }
        }
    }

    stats
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn std_dev(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return f64::NAN;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

fn percentile95(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((sorted.len() - 1) as f64 * 0.95).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn store(results: &mut MonteCarloResult, i: usize, stats: &TrialStats, n_trials: usize) {
    results.error_3d_mean[i] = mean(&stats.errors_3d);
    results.error_3d_std[i] = std_dev(&stats.errors_3d);
    results.error_3d_p95[i] = percentile95(&stats.errors_3d);
    results.error_h_mean[i] = mean(&stats.errors_h);
    results.error_v_mean[i] = mean(&stats.errors_v);
    results.convergence_rate[i] = stats.converged as f64 / n_trials.max(1) as f64;
}

fn empty_result(name: &str, values: Vec<f64>, n_trials: usize) -> MonteCarloResult {
    let n = values.len();
    MonteCarloResult {
        parameter_name: name.to_string(),
        parameter_values: values,
        error_3d_mean: vec![0.0; n],
        error_3d_std: vec![0.0; n],
        error_3d_p95: vec![0.0; n],
        error_h_mean: vec![0.0; n],
        error_v_mean: vec![0.0; n],
        convergence_rate: vec![0.0; n],
        n_trials,
    }
}

/// Sweep SNR and measure positioning accuracy (Cramer-Rao TDOA noise model).
pub fn sweep_snr(
    n_sats: usize,
    snr_range_db: (f64, f64),
    n_snr_steps: usize,
    n_trials: usize,
    seed: u64,
) -> MonteCarloResult {
    let rover_lat = 59.92;
    let rover_lon = 10.79;
    let rover_ecef = geodetic_to_ecef(rover_lat, rover_lon, 50.0);
    let ref_ecef = geodetic_to_ecef(59.90, 10.75, 40.0);

    let snr_values: Vec<f64> = (0..n_snr_steps)
        .map(|i| {
            snr_range_db.0
                + (snr_range_db.1 - snr_range_db.0) * i as f64 / (n_snr_steps.max(2) - 1) as f64
        })
        .collect();

    let mut rng = StdRng::seed_from_u64(seed);
    let sat_positions = generate_satellite_geometry(n_sats, rover_lat, rover_lon, &mut rng);
    let mut results = empty_result("SNR [dB]", snr_values.clone(), n_trials);
    let bw = 56e6;

    for (i, snr_db) in snr_values.iter().enumerate() {
        let snr_lin = 10.0f64.powf(snr_db / 10.0);
        let tdoa_noise_s =
            1.0 / (2.0 * std::f64::consts::PI * bw * (2.0 * snr_lin.max(0.01)).sqrt());
        let stats = run_trials(
            n_trials,
            &rover_ecef,
            &ref_ecef,
            &sat_positions,
            tdoa_noise_s,
            rover_lat,
            rover_lon,
        );
        store(&mut results, i, &stats, n_trials);
    }

    results
}

/// Sweep number of satellites.
pub fn sweep_n_satellites(
    n_sat_range: (usize, usize),
    noise_ns: f64,
    n_trials: usize,
    seed: u64,
) -> MonteCarloResult {
    let rover_lat = 59.92;
    let rover_lon = 10.79;
    let rover_ecef = geodetic_to_ecef(rover_lat, rover_lon, 50.0);
    let ref_ecef = geodetic_to_ecef(59.90, 10.75, 40.0);

    let values: Vec<f64> = (n_sat_range.0..=n_sat_range.1).map(|v| v as f64).collect();
    let mut results = empty_result("Number of satellites", values.clone(), n_trials);
    let mut rng = StdRng::seed_from_u64(seed);

    for (i, n) in values.iter().enumerate() {
        let sat_positions =
            generate_satellite_geometry(*n as usize, rover_lat, rover_lon, &mut rng);
        let stats = run_trials(
            n_trials,
            &rover_ecef,
            &ref_ecef,
            &sat_positions,
            noise_ns * 1e-9,
            rover_lat,
            rover_lon,
        );
        store(&mut results, i, &stats, n_trials);
    }

    results
}

/// Sweep baseline length between rover and reference station.
pub fn sweep_baseline(
    n_sats: usize,
    noise_ns: f64,
    baseline_range_km: (f64, f64),
    n_steps: usize,
    n_trials: usize,
    seed: u64,
) -> MonteCarloResult {
    let rover_lat = 59.92;
    let rover_lon = 10.79;
    let rover_ecef = geodetic_to_ecef(rover_lat, rover_lon, 50.0);

    let values: Vec<f64> = (0..n_steps)
        .map(|i| {
            baseline_range_km.0
                + (baseline_range_km.1 - baseline_range_km.0) * i as f64
                    / (n_steps.max(2) - 1) as f64
        })
        .collect();
    let mut results = empty_result("Baseline [km]", values.clone(), n_trials);

    let mut rng = StdRng::seed_from_u64(seed);
    let sat_positions = generate_satellite_geometry(n_sats, rover_lat, rover_lon, &mut rng);

    for (i, bl_km) in values.iter().enumerate() {
        let ref_ecef = rover_ecef + Vector3::new(bl_km * 1000.0, 0.0, 0.0);
        let stats = run_trials(
            n_trials,
            &rover_ecef,
            &ref_ecef,
            &sat_positions,
            noise_ns * 1e-9,
            rover_lat,
            rover_lon,
        );
        store(&mut results, i, &stats, n_trials);
    }

    results
}
