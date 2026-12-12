//! Constellation clock estimator for LEO satellites.
//!
//!
//! Clock model:
//!   dt(t) = a0 + a1*dt + a2*dt^2 + a3*sin(omega*dt + phi)
//!
//! The fit uses a fixed orbital angular frequency and solves the linear
//! coefficients [a0, a1, a2, c_sin, c_cos].

use std::collections::HashMap;

use nalgebra::{DMatrix, DVector};
use rand::Rng;
use rand_distr::StandardNormal;

/// Clock state for a single satellite.
#[derive(Debug, Clone)]
pub struct SatelliteClock {
    pub norad_id: i32,
    pub epoch: f64,
    pub a0: f64,
    pub a1: f64,
    pub a2: f64,
    pub a3: f64,
    pub omega_t: f64,
    pub phi_t: f64,
    pub sigma: f64,
    pub n_observations: usize,
}

impl SatelliteClock {
    /// Predict clock offset at time t [unix seconds].
    pub fn predict(&self, t: f64) -> f64 {
        let dt = t - self.epoch;
        self.a0
            + self.a1 * dt
            + self.a2 * dt * dt
            + self.a3 * (self.omega_t * dt + self.phi_t).sin()
    }

    pub fn predict_array(&self, times: &[f64]) -> Vec<f64> {
        times.iter().map(|t| self.predict(*t)).collect()
    }
}

/// Combined clock state for the entire constellation.
#[derive(Debug, Clone, Default)]
pub struct ConstellationClockState {
    pub clocks: HashMap<i32, SatelliteClock>,
    pub ensemble_offset: f64,
    pub ensemble_sigma: f64,
    pub last_update: f64,
}

impl ConstellationClockState {
    pub fn n_satellites(&self) -> usize {
        self.clocks.len()
    }

    pub fn get_clock(&self, norad_id: i32) -> Option<&SatelliteClock> {
        self.clocks.get(&norad_id)
    }
}

/// Fit clock model to measured offsets.
pub fn fit_satellite_clock(
    norad_id: i32,
    times: &[f64],
    clock_offsets: &[f64],
    orbital_period_s: f64,
) -> SatelliteClock {
    let epoch = *times.first().unwrap_or(&0.0);
    let n = times.len().min(clock_offsets.len());
    let omega = 2.0 * std::f64::consts::PI / orbital_period_s;

    let mut a = DMatrix::zeros(n, 5);
    let mut y = DVector::zeros(n);
    for i in 0..n {
        let dt = times[i] - epoch;
        a[(i, 0)] = 1.0;
        a[(i, 1)] = dt;
        a[(i, 2)] = dt * dt;
        a[(i, 3)] = (omega * dt).sin();
        a[(i, 4)] = (omega * dt).cos();
        y[i] = clock_offsets[i];
    }

    let ata = a.transpose() * &a;
    let aty = a.transpose() * &y;
    let coeffs: DVector<f64> = ata.lu().solve(&aty).unwrap_or_else(|| DVector::zeros(5));

    let (a0, a1, a2) = (coeffs[0], coeffs[1], coeffs[2]);
    let c_sin = coeffs[3];
    let c_cos = coeffs[4];
    let a3 = (c_sin * c_sin + c_cos * c_cos).sqrt();
    let phi = c_cos.atan2(c_sin);

    let mut ss = 0.0;
    for i in 0..n {
        let dt = times[i] - epoch;
        let pred = a0 + a1 * dt + a2 * dt * dt + a3 * (omega * dt + phi).sin();
        let r = clock_offsets[i] - pred;
        ss += r * r;
    }
    let sigma = (ss / n as f64).sqrt();

    SatelliteClock {
        norad_id,
        epoch,
        a0,
        a1,
        a2,
        a3,
        omega_t: omega,
        phi_t: phi,
        sigma,
        n_observations: n,
    }
}

/// Estimate ensemble clock offset at time t using inverse-variance weights.
pub fn estimate_ensemble_clock(state: &ConstellationClockState, t: f64) -> (f64, f64) {
    if state.clocks.is_empty() {
        return (0.0, f64::INFINITY);
    }

    let mut w_sum = 0.0;
    let mut weighted = 0.0;
    for clk in state.clocks.values() {
        let sigma2 = clk.sigma * clk.sigma;
        let w = if sigma2 > 0.0 { 1.0 / sigma2 } else { 0.0 };
        weighted += clk.predict(t) * w;
        w_sum += w;
    }

    if w_sum == 0.0 {
        return (0.0, f64::INFINITY);
    }

    (weighted / w_sum, 1.0 / w_sum.sqrt())
}

/// Update constellation clock state with new measurements for one satellite.
pub fn update_constellation_state(
    state: &mut ConstellationClockState,
    norad_id: i32,
    times: &[f64],
    clock_offsets: &[f64],
    t_now: f64,
) {
    let clk = fit_satellite_clock(norad_id, times, clock_offsets, 5700.0);
    state.clocks.insert(norad_id, clk);

    let (offset, sigma) = estimate_ensemble_clock(state, t_now);
    state.ensemble_offset = offset;
    state.ensemble_sigma = sigma;
    state.last_update = t_now;
}

/// Simulate constellation clock offsets for testing.
pub fn simulate_constellation_clocks(
    n_satellites: usize,
    duration_s: f64,
    dt_s: f64,
    individual_sigma_s: f64,
    orbital_period_s: f64,
    seed: u64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    let mut rng = StdRng::seed_from_u64(seed);

    let n = (duration_s / dt_s) as usize;
    let times: Vec<f64> = (0..n).map(|i| i as f64 * dt_s).collect();
    let omega = 2.0 * std::f64::consts::PI / orbital_period_s;

    let mut all = Vec::with_capacity(n_satellites);
    for _ in 0..n_satellites {
        let a0: f64 = rng.sample::<f64, _>(StandardNormal) * individual_sigma_s;
        let a1: f64 = rng.sample::<f64, _>(StandardNormal) * 1e-12;
        let a2: f64 = rng.sample::<f64, _>(StandardNormal) * 1e-18;
        let a3: f64 = rng.sample::<f64, _>(StandardNormal) * 5e-9;
        let phi: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);

        let offsets = times
            .iter()
            .map(|t| {
                let noise: f64 = rng.sample::<f64, _>(StandardNormal) * 1e-9;
                a0 + a1 * t + a2 * t * t + a3 * (omega * t + phi).sin() + noise
            })
            .collect();
        all.push(offsets);
    }

    (times, all)
}
