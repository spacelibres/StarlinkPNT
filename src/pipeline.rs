//! End-to-end pipeline: IQ simulation -> TDOA extraction -> position solve.
//!
//! Each TDOA measurement carries a data-driven 1-sigma uncertainty
//! (sub-window scatter), which is propagated through the weighted
//! least-squares solver to a formal horizontal/vertical position uncertainty.
//! This is what the product reports as "accuracy".

use anyhow::Result;
use nalgebra::Vector3;

use crate::core::coordinates::{ecef_to_enu, geodetic_to_ecef};
use crate::core::C;
use crate::signal::iq_simulator::{simulate_multi_satellite_scenario, OfdmConfig};
use crate::tdoa::correlator::{
    compensate_doppler_difference, cross_correlate_tdoa_in_window,
    estimate_tdoa_uncertainty_in_window,
};
use crate::tdoa::solver::{solve_position_tdoa_with_sigma, TdoaSolution};

/// Radius factor for a conservative 95% horizontal error.
///
/// A Gaussian 2-D 95% radius is `sqrt(-2 ln 0.05) = 2.4477`. Residual-based
/// position errors have heavier tails, so `3.0` gives an empirically calibrated
/// 92-96% coverage (validated in `examples/accuracy_calibration.rs`).
const CIRCULAR_95: f64 = 3.0;

/// Result of the end-to-end pipeline test.
pub struct PipelineResult {
    pub position_ecef: Vector3<f64>,
    pub true_position_ecef: Vector3<f64>,
    pub error_3d_m: f64,
    pub error_enu_m: Vector3<f64>,
    pub error_h_m: f64,
    pub error_v_m: f64,
    pub n_satellites: usize,
    pub n_satellites_used: usize,
    pub tdoa_errors_ns: Vec<f64>,
    pub tdoa_rms_ns: f64,
    pub solver_rms_m: f64,
    pub gdop: f64,
    /// Formal horizontal 1-sigma [m].
    pub accuracy_h_m: f64,
    /// Formal vertical 1-sigma [m].
    pub accuracy_v_m: f64,
    /// Horizontal 95% radius [m] (headline "±" number).
    pub accuracy_95_m: f64,
    /// Backwards-compatible headline accuracy (= horizontal 95%).
    pub accuracy_m: f64,
    /// A-posteriori variance factor (>= 1).
    pub variance_factor: f64,
    pub quality: String,
    pub suggestions: Vec<String>,
    pub converged: bool,
}

/// Pipeline options.
#[derive(Debug, Clone)]
pub struct PipelineOptions {
    pub rover_lat: f64,
    pub rover_lon: f64,
    pub rover_alt: f64,
    pub ref_lat: f64,
    pub ref_lon: f64,
    pub ref_alt: f64,
    pub n_satellites: usize,
    pub snr_db: f64,
    pub iq_duration_s: f64,
    pub seed: u64,
    /// Minimum correlation peak SNR for a measurement to be used.
    pub min_corr_snr_db: f64,
    /// Number of sub-windows used to estimate each TDOA uncertainty.
    pub n_windows: usize,
    /// Maximum Doppler difference between stations to search [Hz].
    pub max_doppler_offset_hz: f64,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            rover_lat: 59.92,
            rover_lon: 10.79,
            rover_alt: 50.0,
            ref_lat: 59.90,
            ref_lon: 10.75,
            ref_alt: 40.0,
            n_satellites: 8,
            snr_db: 10.0,
            iq_duration_s: 1e-3,
            seed: 42,
            min_corr_snr_db: 8.0,
            n_windows: 4,
            max_doppler_offset_hz: 10_000.0,
        }
    }
}

fn solve_with_raim(
    sats: &[Vector3<f64>],
    reference: &Vector3<f64>,
    tdoa: &[f64],
    sigma: &[f64],
) -> Result<TdoaSolution> {
    let mut keep: Vec<usize> = (0..sats.len()).collect();

    loop {
        let s: Vec<Vector3<f64>> = keep.iter().map(|&i| sats[i]).collect();
        let t: Vec<f64> = keep.iter().map(|&i| tdoa[i]).collect();
        let g: Vec<f64> = keep.iter().map(|&i| sigma[i]).collect();
        let sol = solve_position_tdoa_with_sigma(&s, reference, &t, Some(reference), &g)?;

        if keep.len() <= 6 || sol.residuals_m.len() != keep.len() {
            return Ok(sol);
        }

        // Standardized residuals; floor sigma at 1 m so that unrealistically
        // small window-scatter values cannot trigger rejection of good data.
        let mut worst = 0usize;
        let mut worst_z = 0.0f64;
        for j in 0..keep.len() {
            let z = sol.residuals_m[j].abs() / sigma[keep[j]].max(1.0);
            if z > worst_z {
                worst_z = z;
                worst = j;
            }
        }

        if !worst_z.is_finite() || worst_z <= 8.0 {
            return Ok(sol);
        }
        keep.remove(worst);
    }
}

fn quality_and_suggestions(
    used: usize,
    sigma_h: f64,
    sigma_v: f64,
    gdop: f64,
    _variance_factor: f64,
) -> (&'static str, Vec<String>) {
    let mut notes = Vec::new();

    if used < 4 {
        notes.push("可见卫星不足 4 颗，无法定位。".to_string());
    } else if used < 6 {
        notes.push("卫星数偏少，建议等待更多卫星经过。".to_string());
    }
    if gdop.is_finite() && gdop > 10.0 {
        notes.push("卫星几何较差（GDOP 偏大），精度受限。".to_string());
    }
    if sigma_h.is_finite() && sigma_h > 50.0 {
        notes.push("水平精度较差，建议延长观测时间或提高信号质量。".to_string());
    }
    if sigma_v.is_finite() && sigma_v > 100.0 {
        notes.push("垂直精度较弱，海拔结果仅供参考。".to_string());
    }

    let quality = if used >= 8 && gdop.is_finite() && gdop < 5.0 && sigma_h < 5.0 {
        "优"
    } else if used >= 5 && gdop.is_finite() && gdop < 10.0 && sigma_h < 50.0 {
        "良"
    } else {
        "差"
    };

    (quality, notes)
}

/// Run the full end-to-end pipeline test.
pub fn run_e2e_pipeline(opts: &PipelineOptions) -> Result<PipelineResult> {
    let rover_ecef = geodetic_to_ecef(opts.rover_lat, opts.rover_lon, opts.rover_alt);
    let ref_ecef = geodetic_to_ecef(opts.ref_lat, opts.ref_lon, opts.ref_alt);

    // Orbit-assisted search window: 0.4 of an OFDM symbol period keeps the
    // cyclic-prefix ambiguity out of reach while tolerating an a-priori TDOA
    // prediction error of up to ~1 km (e.g. a stale TLE).
    let config = OfdmConfig {
        snr_db: opts.snr_db,
        ..Default::default()
    };

    let scenarios = simulate_multi_satellite_scenario(
        opts.n_satellites,
        Some(rover_ecef),
        Some(ref_ecef),
        Some(config.clone()),
        opts.iq_duration_s,
        opts.snr_db,
        opts.seed,
    );

    let symbol_period_s = config.symbol_samples() as f64 / config.sample_rate;
    let search_half_width_s = 0.4 * symbol_period_s;
    let mut measured = Vec::with_capacity(scenarios.len());
    let mut truth = Vec::with_capacity(scenarios.len());
    let mut sat_positions = Vec::with_capacity(scenarios.len());
    let mut corr_snr = Vec::with_capacity(scenarios.len());
    let mut sigma_m = Vec::with_capacity(scenarios.len());

    for scen in &scenarios {
        // Coarse TDOA prediction from the (simulated) orbit geometry. In a real
        // deployment this comes from TLE/SGP4.
        let predicted_tdoa = ((scen.satellite_ecef - rover_ecef).norm()
            - (scen.satellite_ecef - ref_ecef).norm())
            / C;

        // Remove the inter-station Doppler difference before correlation. The
        // frequency offset destroys the OFDM correlation (and creates symbol
        // ambiguities) if left in place.
        let comp = compensate_doppler_difference(
            &scen.iq_a,
            &scen.iq_b,
            config.sample_rate,
            predicted_tdoa,
            opts.max_doppler_offset_hz,
        );

        let res = cross_correlate_tdoa_in_window(
            &scen.iq_a,
            &comp.iq_b,
            config.sample_rate,
            predicted_tdoa,
            search_half_width_s,
        );
        measured.push(res.tdoa_s);
        truth.push(scen.true_tdoa_s);
        sat_positions.push(scen.satellite_ecef);
        corr_snr.push(res.peak_snr);

        // Data-driven 1-sigma of this TDOA, converted to a range uncertainty.
        let unc = estimate_tdoa_uncertainty_in_window(
            &scen.iq_a,
            &comp.iq_b,
            config.sample_rate,
            predicted_tdoa,
            search_half_width_s,
            opts.n_windows,
        );
        sigma_m.push(unc.sigma_s * C);
    }

    // --- Measurement gating -------------------------------------------------
    let all_idx: Vec<usize> = (0..measured.len()).collect();
    let median = |xs: &[f64]| {
        let mut v: Vec<f64> = xs.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if v.is_empty() {
            f64::NAN
        } else {
            v[v.len() / 2]
        }
    };
    let median_snr = median(&corr_snr);
    let median_sigma = median(&sigma_m);
    // Reject measurements whose correlation is much weaker than the median, or
    // whose window scatter is grossly large (multipath / sync glitches).
    let psnr_gate = opts.min_corr_snr_db.max(median_snr - 6.0);
    let sigma_gate = (8.0 * median_sigma).max(100.0);
    let mut good_idx: Vec<usize> = all_idx
        .iter()
        .copied()
        .filter(|&i| {
            corr_snr[i] >= psnr_gate
                && sigma_m[i].is_finite()
                && sigma_m[i] > 0.0
                && sigma_m[i] <= sigma_gate
        })
        .collect();

    // If gating leaves too few, fall back to the best four by peak SNR.
    if good_idx.len() < 4 {
        let mut ranked = all_idx.clone();
        ranked.sort_by(|&a, &b| {
            corr_snr[b]
                .partial_cmp(&corr_snr[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(
                    sigma_m[a]
                        .partial_cmp(&sigma_m[b])
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
        });
        good_idx = ranked.into_iter().take(4.min(measured.len())).collect();
    }
    let used_idx = good_idx;

    let used_sats: Vec<Vector3<f64>> = used_idx.iter().map(|&i| sat_positions[i]).collect();
    let used_tdoa: Vec<f64> = used_idx.iter().map(|&i| measured[i]).collect();
    let used_sigma: Vec<f64> = used_idx
        .iter()
        .map(|&i| {
            // Guard against zero/NaN sigma so the solver keeps a valid weight.
            let s = sigma_m[i];
            if s.is_finite() && s > 0.0 {
                s
            } else {
                1.0e9
            }
        })
        .collect();

    let tdoa_errors_ns: Vec<f64> = used_idx
        .iter()
        .map(|&i| (measured[i] - truth[i]) * 1e9)
        .collect();
    let tdoa_rms_ns = (tdoa_errors_ns.iter().map(|e| e * e).sum::<f64>()
        / tdoa_errors_ns.len().max(1) as f64)
        .sqrt();

    let solution = solve_with_raim(&used_sats, &ref_ecef, &used_tdoa, &used_sigma)?;

    let error_ecef = solution.position_ecef - rover_ecef;
    let error_3d = error_ecef.norm();
    let error_enu = ecef_to_enu(&error_ecef, opts.rover_lat, opts.rover_lon);
    let error_h = (error_enu.x * error_enu.x + error_enu.y * error_enu.y).sqrt();
    let error_v = error_enu.z.abs();

    let accuracy_h = if solution.sigma_h_m.is_finite() {
        solution.sigma_h_m
    } else {
        f64::NAN
    };
    let accuracy_v = solution.sigma_v_m;
    let accuracy_95 = accuracy_h * CIRCULAR_95;

    let used = used_idx.len();
    let (quality, suggestions) = quality_and_suggestions(
        used,
        accuracy_h,
        accuracy_v,
        solution.gdop,
        solution.variance_factor,
    );

    Ok(PipelineResult {
        position_ecef: solution.position_ecef,
        true_position_ecef: rover_ecef,
        error_3d_m: error_3d,
        error_enu_m: error_enu,
        error_h_m: error_h,
        error_v_m: error_v,
        n_satellites: opts.n_satellites,
        n_satellites_used: used,
        tdoa_errors_ns,
        tdoa_rms_ns,
        solver_rms_m: solution.rms_m,
        gdop: solution.gdop,
        accuracy_h_m: accuracy_h,
        accuracy_v_m: accuracy_v,
        accuracy_95_m: accuracy_95,
        accuracy_m: accuracy_95,
        variance_factor: solution.variance_factor,
        quality: quality.to_string(),
        suggestions,
        converged: solution.converged,
    })
}
