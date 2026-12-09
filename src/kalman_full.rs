//! Extended Kalman Filter — full multi-state LEO-PNT estimator.
//!

use anyhow::{anyhow, Result};
use nalgebra::{DMatrix, DVector, Vector3};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

pub const C_LIGHT: f64 = 299_792_458.0;
pub const KU_FREQ: f64 = 11.325e9;
pub const K_IONO: f64 = 40.3;

#[derive(Debug, Clone, Copy)]
pub struct StateBlock {
    pub offset: usize,
    pub size: usize,
}

impl StateBlock {
    pub fn range(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.size
    }
}

#[derive(Debug, Clone)]
pub struct StateLayout {
    pub pos: StateBlock,
    pub vel: StateBlock,
    pub clk_bias: StateBlock,
    pub clk_drift: StateBlock,
    pub tropo_zwd: StateBlock,
    pub tropo_grad: StateBlock,
    pub iono_vtec: StateBlock,
    pub sat_clk: StateBlock,
    pub hw_bias: StateBlock,
    pub n_total: usize,
    pub n_sats: usize,
    pub n_hw_biases: usize,
}

pub fn build_layout(n_sats: usize, n_hw_biases: usize) -> StateLayout {
    let mut o = 0usize;
    let mut block = |size: usize| {
        let b = StateBlock { offset: o, size };
        o += size;
        b
    };
    let pos = block(3);
    let vel = block(3);
    let clk_bias = block(1);
    let clk_drift = block(1);
    let tropo_zwd = block(1);
    let tropo_grad = block(2);
    let iono_vtec = block(n_sats);
    let sat_clk = block(n_sats);
    let hw_bias = block(n_hw_biases);

    StateLayout {
        pos,
        vel,
        clk_bias,
        clk_drift,
        tropo_zwd,
        tropo_grad,
        iono_vtec,
        sat_clk,
        hw_bias,
        n_total: o,
        n_sats,
        n_hw_biases,
    }
}

#[derive(Debug, Clone)]
pub struct FullEkfState {
    pub x: DVector<f64>,
    pub p: DMatrix<f64>,
    pub layout: StateLayout,
    pub timestamp: f64,
    pub n_updates: usize,
    pub sat_ids: Vec<i32>,
}

impl FullEkfState {
    pub fn position_ecef(&self) -> Vector3<f64> {
        let o = self.layout.pos.offset;
        Vector3::new(self.x[o], self.x[o + 1], self.x[o + 2])
    }

    pub fn velocity_ecef(&self) -> Vector3<f64> {
        let o = self.layout.vel.offset;
        Vector3::new(self.x[o], self.x[o + 1], self.x[o + 2])
    }

    pub fn clock_bias_m(&self) -> f64 {
        self.x[self.layout.clk_bias.offset]
    }

    pub fn clock_drift_mps(&self) -> f64 {
        self.x[self.layout.clk_drift.offset]
    }

    pub fn tropo_zwd_m(&self) -> f64 {
        self.x[self.layout.tropo_zwd.offset]
    }

    pub fn tropo_gradient(&self) -> [f64; 2] {
        let o = self.layout.tropo_grad.offset;
        [self.x[o], self.x[o + 1]]
    }

    pub fn iono_vtec(&self) -> Vec<f64> {
        self.layout.iono_vtec.range().map(|i| self.x[i]).collect()
    }

    pub fn sat_clock_offsets(&self) -> Vec<f64> {
        self.layout.sat_clk.range().map(|i| self.x[i]).collect()
    }

    pub fn hw_biases(&self) -> Vec<f64> {
        self.layout.hw_bias.range().map(|i| self.x[i]).collect()
    }

    pub fn position_sigma(&self) -> Vector3<f64> {
        let o = self.layout.pos.offset;
        Vector3::new(
            self.p[(o, o)].max(0.0).sqrt(),
            self.p[(o + 1, o + 1)].max(0.0).sqrt(),
            self.p[(o + 2, o + 2)].max(0.0).sqrt(),
        )
    }

    pub fn n_states(&self) -> usize {
        self.layout.n_total
    }

    pub fn sat_index(&self, norad_id: i32) -> Option<usize> {
        self.sat_ids.iter().position(|&id| id == norad_id)
    }
}

#[derive(Debug, Clone)]
pub struct ProcessNoise {
    pub q_pos: f64,
    pub q_vel: f64,
    pub q_clk_bias: f64,
    pub q_clk_drift: f64,
    pub q_tropo_zwd: f64,
    pub q_tropo_grad: f64,
    pub q_iono_vtec: f64,
    pub q_sat_clk: f64,
    pub q_hw_bias: f64,
}

impl Default for ProcessNoise {
    fn default() -> Self {
        Self {
            q_pos: 0.1,
            q_vel: 0.01,
            q_clk_bias: 10.0,
            q_clk_drift: 0.1,
            q_tropo_zwd: 1e-6,
            q_tropo_grad: 1e-8,
            q_iono_vtec: 0.01,
            q_sat_clk: 1.0,
            q_hw_bias: 1e-8,
        }
    }
}

fn set_block_diag(p: &mut DMatrix<f64>, block: StateBlock, sigma: f64) {
    for i in 0..block.size {
        p[(block.offset + i, block.offset + i)] = sigma * sigma;
    }
}

pub fn create_full_ekf(
    initial_position_ecef: Vector3<f64>,
    sat_ids: &[i32],
    n_hw_biases: usize,
    sigma_sat_clk: f64,
    sigma_iono_vtec: f64,
) -> FullEkfState {
    let n_sats = sat_ids.len();
    let layout = build_layout(n_sats, n_hw_biases);
    let n = layout.n_total;

    let mut x = DVector::zeros(n);
    x[layout.pos.offset] = initial_position_ecef.x;
    x[layout.pos.offset + 1] = initial_position_ecef.y;
    x[layout.pos.offset + 2] = initial_position_ecef.z;
    x[layout.tropo_zwd.offset] = 0.15;
    for i in 0..n_sats {
        x[layout.iono_vtec.offset + i] = 15.0;
    }

    let mut p = DMatrix::zeros(n, n);
    set_block_diag(&mut p, layout.pos, 100.0);
    set_block_diag(&mut p, layout.vel, 1.0);
    set_block_diag(&mut p, layout.clk_bias, 3000.0);
    set_block_diag(&mut p, layout.clk_drift, 30.0);
    set_block_diag(&mut p, layout.tropo_zwd, 0.3);
    set_block_diag(&mut p, layout.tropo_grad, 0.01);
    set_block_diag(&mut p, layout.iono_vtec, sigma_iono_vtec.max(0.01));
    set_block_diag(&mut p, layout.sat_clk, sigma_sat_clk.max(0.01));
    set_block_diag(&mut p, layout.hw_bias, 10.0);

    FullEkfState {
        x,
        p,
        layout,
        timestamp: 0.0,
        n_updates: 0,
        sat_ids: sat_ids.to_vec(),
    }
}

fn add_rw_noise(q: &mut DMatrix<f64>, block: StateBlock, qv: f64, dt: f64) {
    for i in 0..block.size {
        q[(block.offset + i, block.offset + i)] += qv * dt;
    }
}

pub fn predict_full(state: &FullEkfState, dt_s: f64, pn: Option<&ProcessNoise>) -> FullEkfState {
    let pn = pn.cloned().unwrap_or_default();
    let l = &state.layout;
    let n = l.n_total;

    let mut f = DMatrix::<f64>::identity(n, n);
    for i in 0..3 {
        f[(l.pos.offset + i, l.vel.offset + i)] = dt_s;
    }
    f[(l.clk_bias.offset, l.clk_drift.offset)] = dt_s;

    let mut q = DMatrix::zeros(n, n);
    for i in 0..3 {
        let pi = l.pos.offset + i;
        let vi = l.vel.offset + i;
        q[(pi, pi)] = pn.q_pos * dt_s + pn.q_vel * dt_s.powi(3) / 3.0;
        q[(vi, vi)] = pn.q_vel * dt_s;
        q[(pi, vi)] = pn.q_vel * dt_s * dt_s / 2.0;
        q[(vi, pi)] = q[(pi, vi)];
    }
    q[(l.clk_bias.offset, l.clk_bias.offset)] =
        pn.q_clk_bias * dt_s + pn.q_clk_drift * dt_s.powi(3) / 3.0;
    q[(l.clk_drift.offset, l.clk_drift.offset)] = pn.q_clk_drift * dt_s;
    let cb = q[(l.clk_bias.offset, l.clk_bias.offset)];
    let _ = cb;
    q[(l.clk_bias.offset, l.clk_drift.offset)] = pn.q_clk_drift * dt_s * dt_s / 2.0;
    q[(l.clk_drift.offset, l.clk_bias.offset)] = q[(l.clk_bias.offset, l.clk_drift.offset)];

    add_rw_noise(&mut q, l.tropo_zwd, pn.q_tropo_zwd, dt_s);
    add_rw_noise(&mut q, l.tropo_grad, pn.q_tropo_grad, dt_s);
    add_rw_noise(&mut q, l.iono_vtec, pn.q_iono_vtec, dt_s);
    add_rw_noise(&mut q, l.sat_clk, pn.q_sat_clk, dt_s);
    add_rw_noise(&mut q, l.hw_bias, pn.q_hw_bias, dt_s);

    let x_pred = &f * &state.x;
    let mut p_pred = &f * &state.p * f.transpose() + q;
    for i in 0..n {
        for j in 0..n {
            p_pred[(i, j)] = (p_pred[(i, j)] + p_pred[(j, i)]) / 2.0;
        }
    }

    FullEkfState {
        x: x_pred,
        p: p_pred,
        layout: l.clone(),
        timestamp: state.timestamp + dt_s,
        n_updates: state.n_updates,
        sat_ids: state.sat_ids.clone(),
    }
}

pub fn iono_delay_correction(vtec_tecu: f64, elevation_deg: f64, freq_hz: f64) -> f64 {
    let re = 6371.0;
    let z = (90.0 - elevation_deg).to_radians();
    let sin_zp = re / (re + 450.0) * z.sin();
    let m = 1.0 / (1.0 - sin_zp * sin_zp).sqrt();
    K_IONO * vtec_tecu * 1e16 * m / (freq_hz * freq_hz)
}

pub fn tropo_slant_delay(
    zwd_m: f64,
    grad_ns: f64,
    grad_ew: f64,
    elevation_deg: f64,
    azimuth_deg: f64,
) -> f64 {
    let el = elevation_deg.to_radians();
    let m_w = 1.0 / (el.sin() + 0.00146 / (el.tan() + 0.0232));
    let cot_el = 1.0 / el.max(0.01).tan();
    let az = azimuth_deg.to_radians();
    zwd_m * m_w + cot_el * (grad_ns * az.cos() + grad_ew * az.sin())
}

fn matrix_update(
    state: &FullEkfState,
    h: &DMatrix<f64>,
    y: &DVector<f64>,
    sigma: f64,
) -> Result<FullEkfState> {
    let p_ht = &state.p * h.transpose();
    let mut s = h * &p_ht;
    for i in 0..s.nrows() {
        s[(i, i)] += sigma * sigma;
    }
    let s_inv = s
        .try_inverse()
        .ok_or_else(|| anyhow!("singular innovation covariance"))?;
    let k = &p_ht * s_inv;
    let x_upd = &state.x + &k * y;
    let p_upd = &state.p - &k * h * &state.p;
    let n = p_upd.nrows();
    let p_sym = DMatrix::from_fn(n, n, |i, j| (p_upd[(i, j)] + p_upd[(j, i)]) / 2.0);

    Ok(FullEkfState {
        x: x_upd,
        p: p_sym,
        layout: state.layout.clone(),
        timestamp: state.timestamp,
        n_updates: state.n_updates + 1,
        sat_ids: state.sat_ids.clone(),
    })
}

pub fn update_tdoa_full(
    state: &FullEkfState,
    sat_positions: &[Vector3<f64>],
    sat_azimuths: &[f64],
    sat_elevations: &[f64],
    ref_position: &Vector3<f64>,
    tdoa_measurements_m: &[f64],
    measurement_sigma_m: f64,
    use_iono: bool,
    use_tropo: bool,
) -> Result<FullEkfState> {
    let l = &state.layout;
    let n = l.n_total;
    let n_obs = sat_positions.len();
    if n_obs == 0 || tdoa_measurements_m.len() != n_obs {
        return Err(anyhow!("TDOA update requires matching non-empty arrays"));
    }

    let r = state.position_ecef();
    let clk = state.x[l.clk_bias.offset];
    let mut h_vec = DVector::zeros(n_obs);
    let mut h_mat = DMatrix::zeros(n_obs, n);

    for i in 0..n_obs {
        let d_rover = sat_positions[i] - r;
        let range_rover = d_rover.norm();
        let range_ref = (sat_positions[i] - ref_position).norm();
        let e_los = -d_rover / range_rover;

        let mut h_i = range_rover - range_ref + clk;
        for k in 0..3 {
            h_mat[(i, l.pos.offset + k)] = e_los[k];
        }
        h_mat[(i, l.clk_bias.offset)] = 1.0;

        if i < l.n_sats {
            h_i += state.x[l.sat_clk.offset + i];
            h_mat[(i, l.sat_clk.offset + i)] = 1.0;
        }

        if use_tropo {
            let zwd = state.x[l.tropo_zwd.offset];
            let gns = state.x[l.tropo_grad.offset];
            let gew = state.x[l.tropo_grad.offset + 1];
            let el = sat_elevations[i];
            let az = sat_azimuths[i];
            h_i += tropo_slant_delay(zwd, gns, gew, el, az);

            let el_rad = el.to_radians();
            let m_w = 1.0 / (el_rad.sin() + 0.00146 / (el_rad.tan() + 0.0232));
            h_mat[(i, l.tropo_zwd.offset)] = m_w;
            let cot_el = 1.0 / el_rad.max(0.01).tan();
            let az_rad = az.to_radians();
            h_mat[(i, l.tropo_grad.offset)] = cot_el * az_rad.cos();
            h_mat[(i, l.tropo_grad.offset + 1)] = cot_el * az_rad.sin();
        }

        if use_iono && i < l.n_sats {
            let vtec = state.x[l.iono_vtec.offset + i];
            let el = sat_elevations[i];
            h_i += iono_delay_correction(vtec, el, KU_FREQ);

            let re = 6371.0;
            let z = (90.0 - el).to_radians();
            let sin_zp = re / (re + 450.0) * z.sin();
            let m = 1.0 / (1.0 - sin_zp * sin_zp).sqrt();
            h_mat[(i, l.iono_vtec.offset + i)] = K_IONO * 1e16 * m / (KU_FREQ * KU_FREQ);
        }

        if l.n_hw_biases > 0 {
            h_i += state.x[l.hw_bias.offset];
            h_mat[(i, l.hw_bias.offset)] = 1.0;
        }

        h_vec[i] = h_i;
    }

    let z = DVector::from_column_slice(tdoa_measurements_m);
    let y = z - h_vec;
    matrix_update(state, &h_mat, &y, measurement_sigma_m)
}

pub fn update_doppler_full(
    state: &FullEkfState,
    sat_positions: &[Vector3<f64>],
    sat_velocities: &[Vector3<f64>],
    doppler_measurements_mps: &[f64],
    measurement_sigma_mps: f64,
) -> Result<FullEkfState> {
    let l = &state.layout;
    let n = l.n_total;
    let n_obs = sat_positions.len();
    if n_obs == 0 || doppler_measurements_mps.len() != n_obs {
        return Err(anyhow!("Doppler update requires matching non-empty arrays"));
    }

    let r = state.position_ecef();
    let v = state.velocity_ecef();
    let mut h_vec = DVector::zeros(n_obs);
    let mut h_mat = DMatrix::zeros(n_obs, n);

    for i in 0..n_obs {
        let d = sat_positions[i] - r;
        let rng = d.norm();
        let e_los = d / rng;
        let rel_vel = sat_velocities[i] - v;
        h_vec[i] = rel_vel.dot(&e_los) + state.x[l.clk_drift.offset];
        for k in 0..3 {
            h_mat[(i, l.vel.offset + k)] = -e_los[k];
        }
        h_mat[(i, l.clk_drift.offset)] = 1.0;
    }

    let z = DVector::from_column_slice(doppler_measurements_mps);
    let y = z - h_vec;
    matrix_update(state, &h_mat, &y, measurement_sigma_mps)
}

fn scalar_update(state: &FullEkfState, index: usize, observed: f64, sigma: f64) -> FullEkfState {
    let n = state.layout.n_total;
    let mut h = DMatrix::zeros(1, n);
    h[(0, index)] = 1.0;
    let y = DVector::from_element(1, observed - state.x[index]);
    matrix_update(state, &h, &y, sigma).unwrap_or_else(|_| state.clone())
}

pub fn update_ztd_constraint(
    state: &FullEkfState,
    ztd_observed_m: f64,
    zhd_m: f64,
    sigma_m: f64,
) -> FullEkfState {
    let zwd_obs = ztd_observed_m - zhd_m;
    scalar_update(state, state.layout.tropo_zwd.offset, zwd_obs, sigma_m)
}

pub fn update_iono_constraint(
    state: &FullEkfState,
    sat_index: usize,
    vtec_observed_tecu: f64,
    sigma_tecu: f64,
) -> FullEkfState {
    if sat_index >= state.layout.n_sats {
        return state.clone();
    }
    scalar_update(
        state,
        state.layout.iono_vtec.offset + sat_index,
        vtec_observed_tecu,
        sigma_tecu,
    )
}

pub fn update_sat_clock_constraint(
    state: &FullEkfState,
    sat_index: usize,
    clock_offset_m: f64,
    sigma_m: f64,
) -> FullEkfState {
    if sat_index >= state.layout.n_sats {
        return state.clone();
    }
    scalar_update(
        state,
        state.layout.sat_clk.offset + sat_index,
        clock_offset_m,
        sigma_m,
    )
}

pub struct FullEkfSimulation {
    pub state: FullEkfState,
    pub position_errors: Vec<f64>,
    pub zwd_errors: Vec<f64>,
    pub vtec_errors: Vec<f64>,
    pub clock_errors: Vec<f64>,
    pub n_states: usize,
    pub n_epochs: usize,
    pub final_position_error_m: f64,
    pub final_zwd_error_m: f64,
}

pub fn simulate_full_ekf(
    n_sats: usize,
    n_epochs: usize,
    dt_s: f64,
    tdoa_sigma_m: f64,
    doppler_sigma_mps: f64,
    seed: u64,
) -> Result<FullEkfSimulation> {
    let mut rng = StdRng::seed_from_u64(seed);

    let true_pos = crate::core::coordinates::geodetic_to_ecef(59.92, 10.75, 30.0);
    let true_vel = Vector3::zeros();
    let true_clk_bias = 150.0;
    let true_clk_drift = 0.3;
    let true_zwd = 0.18;
    let true_vtec = 12.0;
    let ref_pos = crate::core::coordinates::geodetic_to_ecef(59.95, 10.80, 45.0);

    let r_orbit = 6371e3 + 550e3;
    let sat_ids: Vec<i32> = (40001..40001 + n_sats as i32).collect();
    let sat_az0: Vec<f64> = (0..n_sats).map(|_| rng.gen_range(0.0..360.0)).collect();
    let sat_el0: Vec<f64> = (0..n_sats).map(|_| rng.gen_range(25.0..85.0)).collect();

    let mut sat_vel_dir = DMatrix::zeros(n_sats, 3);
    for i in 0..n_sats {
        let x: f64 = rng.sample::<f64, _>(StandardNormal);
        let y: f64 = rng.sample::<f64, _>(StandardNormal);
        let z: f64 = rng.sample::<f64, _>(StandardNormal);
        let norm = (x * x + y * y + z * z).sqrt().max(1e-9);
        sat_vel_dir[(i, 0)] = x / norm;
        sat_vel_dir[(i, 1)] = y / norm;
        sat_vel_dir[(i, 2)] = z / norm;
    }

    let true_sat_clk: Vec<f64> = (0..n_sats)
        .map(|_| rng.sample::<f64, _>(StandardNormal) * 100.0)
        .collect();

    let init_pos = true_pos + Vector3::new(50.0, -40.0, 30.0);
    let mut state = create_full_ekf(init_pos, &sat_ids, 0, 200.0, 5.0);
    let mut pn = ProcessNoise::default();
    pn.q_sat_clk = 0.01;
    pn.q_iono_vtec = 0.001;

    let mut position_errors = Vec::with_capacity(n_epochs);
    let mut zwd_errors = Vec::with_capacity(n_epochs);
    let mut vtec_errors = Vec::with_capacity(n_epochs);
    let mut clock_errors = Vec::with_capacity(n_epochs);

    for epoch in 0..n_epochs {
        let t = epoch as f64 * dt_s;
        let true_bias_t = true_clk_bias + true_clk_drift * t;
        let true_zwd_t = true_zwd + 0.001 * (2.0 * std::f64::consts::PI * t / 300.0).sin();

        let mut sat_pos = Vec::with_capacity(n_sats);
        let mut sat_vel = Vec::with_capacity(n_sats);
        let mut sat_el = Vec::with_capacity(n_sats);
        let mut sat_az = Vec::with_capacity(n_sats);

        for j in 0..n_sats {
            let ang = sat_az0[j].to_radians() + 7500.0 / r_orbit * t;
            let el = sat_el0[j].to_radians();
            let pos = true_pos
                + r_orbit * Vector3::new(ang.cos() * el.cos(), ang.sin() * el.cos(), el.sin());
            sat_pos.push(pos);
            sat_vel.push(
                7500.0
                    * Vector3::new(
                        sat_vel_dir[(j, 0)],
                        sat_vel_dir[(j, 1)],
                        sat_vel_dir[(j, 2)],
                    ),
            );
            sat_el.push(sat_el0[j]);
            sat_az.push((sat_az0[j] + (7500.0 / r_orbit * t).to_degrees()) % 360.0);
        }

        let mut tdoa_true = vec![0.0; n_sats];
        for j in 0..n_sats {
            let range_rover = (sat_pos[j] - true_pos).norm();
            let range_ref = (sat_pos[j] - ref_pos).norm();
            let iono = iono_delay_correction(true_vtec, sat_el[j], KU_FREQ);
            let tropo = tropo_slant_delay(true_zwd_t, 0.0005, -0.0003, sat_el[j], sat_az[j]);
            tdoa_true[j] = range_rover - range_ref + true_bias_t + iono + tropo + true_sat_clk[j];
        }
        let tdoa_meas: Vec<f64> = tdoa_true
            .iter()
            .map(|v| v + rng.sample::<f64, _>(StandardNormal) * tdoa_sigma_m)
            .collect();

        let mut doppler_true = vec![0.0; n_sats];
        for j in 0..n_sats {
            let d = sat_pos[j] - true_pos;
            let e = d / d.norm();
            doppler_true[j] = (sat_vel[j] - true_vel).dot(&e) + true_clk_drift;
        }
        let doppler_meas: Vec<f64> = doppler_true
            .iter()
            .map(|v| v + rng.sample::<f64, _>(StandardNormal) * doppler_sigma_mps)
            .collect();

        state = predict_full(&state, dt_s, Some(&pn));
        state = update_tdoa_full(
            &state,
            &sat_pos,
            &sat_az,
            &sat_el,
            &ref_pos,
            &tdoa_meas,
            tdoa_sigma_m,
            true,
            true,
        )?;
        state = update_doppler_full(&state, &sat_pos, &sat_vel, &doppler_meas, doppler_sigma_mps)?;

        if epoch % 30 == 0 {
            let ztd_obs = 2.3 + true_zwd_t + rng.sample::<f64, _>(StandardNormal) * 0.005;
            state = update_ztd_constraint(&state, ztd_obs, 2.3, 0.01);
        }
        if epoch % 30 == 0 {
            for j in 0..n_sats {
                let vtec_obs = true_vtec + rng.sample::<f64, _>(StandardNormal) * 2.0;
                state = update_iono_constraint(&state, j, vtec_obs, 3.0);
            }
        }
        if epoch % 10 == 0 {
            for j in 0..n_sats {
                let clk_obs = true_sat_clk[j] + rng.sample::<f64, _>(StandardNormal) * 30.0;
                state = update_sat_clock_constraint(&state, j, clk_obs, 50.0);
            }
        }

        position_errors.push((state.position_ecef() - true_pos).norm());
        zwd_errors.push((state.tropo_zwd_m() - true_zwd_t).abs());
        let vtec_err = state
            .iono_vtec()
            .iter()
            .map(|v| (v - true_vtec).abs())
            .sum::<f64>()
            / n_sats.max(1) as f64;
        vtec_errors.push(vtec_err);
        clock_errors.push((state.clock_bias_m() - true_bias_t).abs());
    }

    let final_position_error_m = *position_errors.last().unwrap_or(&f64::NAN);
    let final_zwd_error_m = *zwd_errors.last().unwrap_or(&f64::NAN);

    Ok(FullEkfSimulation {
        n_states: state.n_states(),
        state,
        position_errors,
        zwd_errors,
        vtec_errors,
        clock_errors,
        n_epochs,
        final_position_error_m,
        final_zwd_error_m,
    })
}
