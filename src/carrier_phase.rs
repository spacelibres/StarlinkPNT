//! Carrier-phase ambiguity resolution for Ku-band LEO-PNT.
//!

use anyhow::Result;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

pub const C_LIGHT: f64 = 299_792_458.0;
pub const KU_FREQ_HZ: f64 = 11.325e9;
pub const LAMBDA_KU: f64 = C_LIGHT / KU_FREQ_HZ; // ~26.5 mm

#[derive(Debug, Clone)]
pub struct AmbiguityState {
    pub float_ambiguities: Vec<f64>,
    pub covariance: DMatrix<f64>,
    pub fixed_ambiguities: Option<Vec<i64>>,
    pub n_ambiguities: usize,
    pub ratio_test: f64,
    pub success: bool,
    pub n_fixed: usize,
    pub satellite_pairs: Vec<(usize, usize)>,
}

/// Single-difference carrier phases (reference satellite removed).
pub fn compute_dd_carrier_phase(carrier_phases_cycles: &[f64], ref_sat_index: usize) -> Vec<f64> {
    let reference = carrier_phases_cycles[ref_sat_index];
    carrier_phases_cycles
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != ref_sat_index)
        .map(|(_, v)| v - reference)
        .collect()
}

/// Float ambiguity solution and covariance.
pub fn float_solution(
    dd_phases: &[f64],
    dd_ranges_m: &[f64],
    phase_sigma_cycles: f64,
) -> (Vec<f64>, DMatrix<f64>) {
    let n = dd_phases.len().min(dd_ranges_m.len());
    let float_n: Vec<f64> = (0..n)
        .map(|i| dd_phases[i] - dd_ranges_m[i] / LAMBDA_KU)
        .collect();
    let q = DMatrix::identity(n, n) * (2.0 * phase_sigma_cycles * phase_sigma_cycles);
    (float_n, q)
}

/// Integer decorrelation (Gram-Schmidt style Z-transform).
pub fn lambda_decorrelation(q: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>) {
    let n = q.nrows();
    let mut z = DMatrix::<f64>::identity(n, n);

    let chol = match q.clone().cholesky() {
        Some(c) => c,
        None => return (z, q.clone()),
    };
    let mut l = chol.l();

    for i in (1..n).rev() {
        for j in (0..i).rev() {
            let denom = l[(j, j)];
            if denom.abs() < 1e-30 {
                continue;
            }
            let mu = (l[(i, j)] / denom).round();
            if mu != 0.0 {
                for k in 0..=j {
                    l[(i, k)] -= mu * l[(j, k)];
                }
                for k in 0..n {
                    z[(i, k)] -= mu * z[(j, k)];
                }
            }
        }
    }

    let q_z = &z * q * z.transpose();
    (z, q_z)
}

fn weighted_dist(candidate: &[i64], float_n: &[f64], q_inv: &DMatrix<f64>) -> f64 {
    let n = float_n.len();
    let diff = DVector::from_iterator(
        n,
        candidate
            .iter()
            .zip(float_n.iter())
            .map(|(c, f)| *c as f64 - *f),
    );
    let val = diff.transpose() * q_inv * &diff;
    val[(0, 0)]
}

/// Integer least-squares search (rounding + single-component perturbations).
pub fn lambda_search(
    float_n: &[f64],
    q_n: &DMatrix<f64>,
    _n_candidates: usize,
) -> (Vec<i64>, Vec<i64>, f64) {
    let n = float_n.len();
    let rounded: Vec<i64> = float_n.iter().map(|x| x.round() as i64).collect();

    let q_inv = match q_n.clone().try_inverse() {
        Some(inv) => inv,
        None => {
            let mut second = rounded.clone();
            if let Some(first) = second.first_mut() {
                *first += 1;
            }
            return (rounded, second, 1.0);
        }
    };

    let best_dist = weighted_dist(&rounded, float_n, &q_inv);
    let mut second = rounded.clone();
    let mut second_dist = f64::INFINITY;

    for k in 0..n {
        for delta in [-1i64, 1] {
            let mut candidate = rounded.clone();
            candidate[k] += delta;
            let d = weighted_dist(&candidate, float_n, &q_inv);
            if d < second_dist && d > best_dist {
                second_dist = d;
                second = candidate;
            }
        }
    }

    if !second_dist.is_finite() {
        second = rounded.clone();
        if let Some(first) = second.first_mut() {
            *first += 1;
        }
        second_dist = best_dist * 4.0 + 1e-30;
    }

    let ratio = second_dist / best_dist.max(1e-30);
    (rounded, second, ratio)
}

/// Full ambiguity resolution pipeline.
pub fn resolve_ambiguities(
    dd_phases: &[f64],
    dd_ranges_m: &[f64],
    phase_sigma_cycles: f64,
    ratio_threshold: f64,
    satellite_pairs: Option<Vec<(usize, usize)>>,
) -> AmbiguityState {
    let n = dd_phases.len();
    let (float_n, q_n) = float_solution(dd_phases, dd_ranges_m, phase_sigma_cycles);
    let (best, _second, ratio) = lambda_search(&float_n, &q_n, 2);
    let success = ratio >= ratio_threshold;
    let n_fixed = float_n
        .iter()
        .zip(best.iter())
        .filter(|(f, b)| (*f - **b as f64).abs() < 0.3)
        .count();

    AmbiguityState {
        float_ambiguities: float_n,
        covariance: q_n,
        fixed_ambiguities: if success { Some(best.clone()) } else { None },
        n_ambiguities: n,
        ratio_test: ratio,
        success,
        n_fixed,
        satellite_pairs: satellite_pairs.unwrap_or_else(|| (0..n).map(|i| (0, i + 1)).collect()),
    }
}

/// Apply resolved ambiguities: corrected range = (phi - N) * lambda.
pub fn apply_ambiguity_correction(dd_phases: &[f64], ambiguities: &[i64]) -> Vec<f64> {
    dd_phases
        .iter()
        .zip(ambiguities.iter())
        .map(|(p, n)| (p - *n as f64) * LAMBDA_KU)
        .collect()
}

/// Multi-epoch float solution by stacking observations.
pub fn multi_epoch_float(
    dd_phases_epochs: &[Vec<f64>],
    dd_ranges_epochs: &[Vec<f64>],
    phase_sigma_cycles: f64,
) -> (Vec<f64>, DMatrix<f64>) {
    let n_epochs = dd_phases_epochs.len().min(dd_ranges_epochs.len());
    if n_epochs == 0 {
        return (Vec::new(), DMatrix::zeros(0, 0));
    }
    let m = dd_phases_epochs[0].len();

    let mut sums = vec![0.0f64; m];
    for k in 0..n_epochs {
        for d in 0..m
            .min(dd_phases_epochs[k].len())
            .min(dd_ranges_epochs[k].len())
        {
            sums[d] += dd_phases_epochs[k][d] - dd_ranges_epochs[k][d] / LAMBDA_KU;
        }
    }
    let float_n: Vec<f64> = sums.iter().map(|s| s / n_epochs as f64).collect();
    let q =
        DMatrix::identity(m, m) * (2.0 * phase_sigma_cycles * phase_sigma_cycles / n_epochs as f64);
    (float_n, q)
}

pub struct AmbiguitySimulation {
    pub n_sats: usize,
    pub n_epochs: usize,
    pub n_dd: usize,
    pub true_ambiguities: Vec<i64>,
    pub single_success: bool,
    pub single_correct: bool,
    pub single_ratio: f64,
    pub single_n_fixed: usize,
    pub multi_success: bool,
    pub multi_correct: bool,
    pub multi_ratio: f64,
    pub multi_float_residual_rms: f64,
    pub wavelength_mm: f64,
}

/// Simulate ambiguity resolution with a known integer truth.
pub fn simulate_ambiguity_resolution(
    n_sats: usize,
    n_epochs: usize,
    phase_sigma_cycles: f64,
    seed: u64,
) -> Result<AmbiguitySimulation> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_dd = n_sats.saturating_sub(1);
    if n_dd == 0 {
        anyhow::bail!("need at least 2 satellites");
    }

    let true_n: Vec<i64> = (0..n_dd).map(|_| rng.gen_range(-1000i64..1000)).collect();
    let base_ranges: Vec<f64> = (0..n_dd).map(|_| rng.gen_range(1e3..1e5)).collect();

    let mut dd_phases_all: Vec<Vec<f64>> = Vec::with_capacity(n_epochs);
    let mut dd_ranges_all: Vec<Vec<f64>> = Vec::with_capacity(n_epochs);

    for epoch in 0..n_epochs {
        let mut phases = Vec::with_capacity(n_dd);
        let mut ranges = Vec::with_capacity(n_dd);
        for d in 0..n_dd {
            let range_change = 100.0 * epoch as f64 * rng.sample::<f64, _>(StandardNormal);
            let r = base_ranges[d] + range_change;
            let phase = r / LAMBDA_KU
                + true_n[d] as f64
                + rng.sample::<f64, _>(StandardNormal) * phase_sigma_cycles;
            ranges.push(r);
            phases.push(phase);
        }
        dd_phases_all.push(phases);
        dd_ranges_all.push(ranges);
    }

    let last = n_epochs - 1;
    let single = resolve_ambiguities(
        &dd_phases_all[last],
        &dd_ranges_all[last],
        phase_sigma_cycles,
        3.0,
        None,
    );
    let single_correct = single
        .fixed_ambiguities
        .as_ref()
        .map(|v| v == &true_n)
        .unwrap_or(false);

    let (float_n, q_n) = multi_epoch_float(&dd_phases_all, &dd_ranges_all, phase_sigma_cycles);
    let (best, _second, ratio) = lambda_search(&float_n, &q_n, 2);
    let multi_success = ratio >= 3.0;
    let multi_correct = best == true_n;
    let residual_rms = (float_n
        .iter()
        .zip(true_n.iter())
        .map(|(f, n)| (f - *n as f64).powi(2))
        .sum::<f64>()
        / n_dd as f64)
        .sqrt();

    Ok(AmbiguitySimulation {
        n_sats,
        n_epochs,
        n_dd,
        true_ambiguities: true_n,
        single_success: single.success,
        single_correct,
        single_ratio: single.ratio_test,
        single_n_fixed: single.n_fixed,
        multi_success,
        multi_correct,
        multi_ratio: ratio,
        multi_float_residual_rms: residual_rms,
        wavelength_mm: LAMBDA_KU * 1000.0,
    })
}
