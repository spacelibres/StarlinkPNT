//! Extended Kalman Filter for LEO-PNT position/clock estimation.
//!
//!
//! State: x = [x, y, z, vx, vy, vz, c*dt]

use anyhow::{bail, Result};
use nalgebra::{DMatrix, DVector, SMatrix, SVector, Vector3};

use crate::core::C;

pub type StateVec = SVector<f64, 7>;
pub type StateCov = SMatrix<f64, 7, 7>;

#[derive(Debug, Clone)]
pub struct EkfState {
    pub x: StateVec,
    pub p: StateCov,
    pub timestamp: f64,
    pub n_updates: usize,
    pub innovation_history: Vec<f64>,
}

impl EkfState {
    pub fn position_ecef(&self) -> Vector3<f64> {
        Vector3::new(self.x[0], self.x[1], self.x[2])
    }

    pub fn velocity_ecef(&self) -> Vector3<f64> {
        Vector3::new(self.x[3], self.x[4], self.x[5])
    }

    pub fn clock_bias_m(&self) -> f64 {
        self.x[6]
    }

    pub fn clock_bias_s(&self) -> f64 {
        self.x[6] / C
    }

    pub fn position_sigma_m(&self) -> Vector3<f64> {
        Vector3::new(
            self.p[(0, 0)].sqrt(),
            self.p[(1, 1)].sqrt(),
            self.p[(2, 2)].sqrt(),
        )
    }
}

/// Initialize EKF with initial position estimate.
pub fn create_ekf(
    initial_position_ecef: Vector3<f64>,
    position_sigma_m: f64,
    velocity_sigma_ms: f64,
    clock_sigma_m: f64,
) -> EkfState {
    let mut x = StateVec::zeros();
    x[0] = initial_position_ecef.x;
    x[1] = initial_position_ecef.y;
    x[2] = initial_position_ecef.z;

    let p = StateCov::from_diagonal(&SVector::<f64, 7>::from_column_slice(&[
        position_sigma_m * position_sigma_m,
        position_sigma_m * position_sigma_m,
        position_sigma_m * position_sigma_m,
        velocity_sigma_ms * velocity_sigma_ms,
        velocity_sigma_ms * velocity_sigma_ms,
        velocity_sigma_ms * velocity_sigma_ms,
        clock_sigma_m * clock_sigma_m,
    ]));

    EkfState {
        x,
        p,
        timestamp: 0.0,
        n_updates: 0,
        innovation_history: Vec::new(),
    }
}

/// EKF prediction step (constant velocity model).
pub fn predict(
    state: &EkfState,
    dt_s: f64,
    process_noise_position: f64,
    process_noise_velocity: f64,
    process_noise_clock: f64,
) -> EkfState {
    let mut f = StateCov::identity();
    f[(0, 3)] = dt_s;
    f[(1, 4)] = dt_s;
    f[(2, 5)] = dt_s;

    let mut q = StateCov::zeros();
    for i in 0..3 {
        q[(i, i)] = process_noise_position * dt_s + process_noise_velocity * dt_s.powi(3) / 3.0;
        q[(i + 3, i + 3)] = process_noise_velocity * dt_s;
        q[(i, i + 3)] = process_noise_velocity * dt_s * dt_s / 2.0;
        q[(i + 3, i)] = q[(i, i + 3)];
    }
    q[(6, 6)] = process_noise_clock * dt_s;

    let x_pred = f * state.x;
    let p_pred = f * state.p * f.transpose() + q;

    EkfState {
        x: x_pred,
        p: p_pred,
        timestamp: state.timestamp + dt_s,
        n_updates: state.n_updates,
        innovation_history: state.innovation_history.clone(),
    }
}

fn kalman_update(
    state: &EkfState,
    h: &DMatrix<f64>,
    y: &DVector<f64>,
    r: &DMatrix<f64>,
) -> EkfState {
    let n = h.nrows();
    let p_dyn = DMatrix::from_column_slice(7, 7, state.p.as_slice());
    let x_dyn = DVector::from_column_slice(state.x.as_slice());

    let s = h * &p_dyn * h.transpose() + r;
    let s_inv = match s.try_inverse() {
        Some(inv) => inv,
        None => return state.clone(),
    };
    let k = &p_dyn * h.transpose() * &s_inv;
    let x_upd = &x_dyn + &k * y;
    let p_upd_dyn = (DMatrix::<f64>::identity(7, 7) - &k * h) * &p_dyn;

    let x_upd_sv = SVector::<f64, 7>::from_fn(|i, _| x_upd[i]);
    let p_upd = StateCov::from_fn(|i, j| (p_upd_dyn[(i, j)] + p_upd_dyn[(j, i)]) / 2.0);

    // Normalized innovation squared for monitoring.
    let s_inv_y = &s_inv * y;
    let innov = (y.dot(&s_inv_y) / n as f64).max(0.0).sqrt();

    let mut history = state.innovation_history.clone();
    history.push(innov);

    EkfState {
        x: x_upd_sv,
        p: p_upd,
        timestamp: state.timestamp,
        n_updates: state.n_updates + 1,
        innovation_history: history,
    }
}

/// EKF update with TDOA measurements.
pub fn update_tdoa(
    state: &EkfState,
    satellite_positions: &[Vector3<f64>],
    reference_position: &Vector3<f64>,
    tdoa_measurements_m: &[f64],
    measurement_sigma_m: f64,
) -> Result<EkfState> {
    let n = satellite_positions.len();
    if n == 0 || tdoa_measurements_m.len() != n {
        bail!("TDOA update requires matching non-empty arrays");
    }

    let r_pos = state.position_ecef();
    let cdt = state.x[6];

    let mut h_vec = DVector::zeros(n);
    let mut h_mat = DMatrix::zeros(n, 7);

    for i in 0..n {
        let d_rover = satellite_positions[i] - r_pos;
        let range_rover = d_rover.norm();
        let range_ref = (satellite_positions[i] - reference_position).norm();
        h_vec[i] = range_rover - range_ref + cdt;

        let e = -d_rover / range_rover;
        h_mat[(i, 0)] = e.x;
        h_mat[(i, 1)] = e.y;
        h_mat[(i, 2)] = e.z;
        h_mat[(i, 6)] = 1.0;
    }

    let z = DVector::from_column_slice(tdoa_measurements_m);
    let y = z - h_vec;
    let r = DMatrix::identity(n, n) * measurement_sigma_m * measurement_sigma_m;

    Ok(kalman_update(state, &h_mat, &y, &r))
}

/// EKF update with Doppler (range-rate) measurements.
pub fn update_doppler(
    state: &EkfState,
    satellite_positions: &[Vector3<f64>],
    satellite_velocities: &[Vector3<f64>],
    doppler_measurements_ms: &[f64],
    measurement_sigma_ms: f64,
) -> Result<EkfState> {
    let n = satellite_positions.len();
    if n == 0 || doppler_measurements_ms.len() != n {
        bail!("Doppler update requires matching non-empty arrays");
    }

    let r_pos = state.position_ecef();
    let v_recv = state.velocity_ecef();

    let mut h_vec = DVector::zeros(n);
    let mut h_mat = DMatrix::zeros(n, 7);

    for i in 0..n {
        let d = satellite_positions[i] - r_pos;
        let range = d.norm();
        let e_los = d / range;

        let rel_vel = satellite_velocities[i] - v_recv;
        h_vec[i] = rel_vel.dot(&e_los);

        h_mat[(i, 3)] = -e_los.x;
        h_mat[(i, 4)] = -e_los.y;
        h_mat[(i, 5)] = -e_los.z;
    }

    let z = DVector::from_column_slice(doppler_measurements_ms);
    let y = z - h_vec;
    let r = DMatrix::identity(n, n) * measurement_sigma_ms * measurement_sigma_ms;

    Ok(kalman_update(state, &h_mat, &y, &r))
}

/// Run EKF over a time series of TDOA measurements.
pub fn run_ekf_simulation(
    rover_ecef: Vector3<f64>,
    ref_ecef: Vector3<f64>,
    sat_positions_series: &[Vec<Vector3<f64>>],
    tdoa_series_m: &[Vec<f64>],
    dt_s: f64,
    measurement_sigma_m: f64,
    seed: u64,
) -> Result<Vec<EkfState>> {
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    let mut rng = StdRng::seed_from_u64(seed);
    let _ = &mut rng;

    let init_pos = rover_ecef; // deterministic initialization
    let mut state = create_ekf(init_pos, 100.0, 1.0, 300.0);
    let mut states = vec![state.clone()];

    for i in 0..sat_positions_series.len() {
        state = predict(&state, dt_s, 0.1, 0.01, 10.0);
        state = update_tdoa(
            &state,
            &sat_positions_series[i],
            &ref_ecef,
            &tdoa_series_m[i],
            measurement_sigma_m,
        )?;
        states.push(state.clone());
    }

    Ok(states)
}
