use nalgebra::Vector3;

use starlinkpnt::core::coordinates::geodetic_to_ecef;
use starlinkpnt::kalman_full::{
    build_layout, create_full_ekf, iono_delay_correction, predict_full, simulate_full_ekf,
    tropo_slant_delay, update_doppler_full, update_iono_constraint, update_sat_clock_constraint,
    update_tdoa_full, update_ztd_constraint, ProcessNoise,
};

const KU: f64 = 11.325e9;

fn state4() -> starlinkpnt::kalman_full::FullEkfState {
    let pos = geodetic_to_ecef(59.92, 10.75, 30.0);
    create_full_ekf(pos, &[1, 2, 3, 4], 0, 200.0, 5.0)
}

#[test]
fn layout_total_without_hw() {
    assert_eq!(build_layout(10, 0).n_total, 11 + 2 * 10);
}

#[test]
fn layout_total_with_hw() {
    assert_eq!(build_layout(10, 3).n_total, 11 + 2 * 10 + 3);
}

#[test]
fn layout_blocks_non_overlapping() {
    let l = build_layout(8, 2);
    let blocks = [
        l.pos,
        l.vel,
        l.clk_bias,
        l.clk_drift,
        l.tropo_zwd,
        l.tropo_grad,
        l.iono_vtec,
        l.sat_clk,
        l.hw_bias,
    ];
    let mut ranges: Vec<(usize, usize)> = blocks
        .iter()
        .map(|b| (b.offset, b.offset + b.size))
        .collect();
    ranges.sort();
    for w in ranges.windows(2) {
        assert!(w[0].1 <= w[1].0);
    }
}

#[test]
fn layout_covers_full_state() {
    let l = build_layout(6, 1);
    let total = l.pos.size
        + l.vel.size
        + l.clk_bias.size
        + l.clk_drift.size
        + l.tropo_zwd.size
        + l.tropo_grad.size
        + l.iono_vtec.size
        + l.sat_clk.size
        + l.hw_bias.size;
    assert_eq!(total, l.n_total);
}

#[test]
fn layout_satellite_blocks_sized() {
    let l = build_layout(12, 0);
    assert_eq!(l.iono_vtec.size, 12);
    assert_eq!(l.sat_clk.size, 12);
}

#[test]
fn create_state_vector_length() {
    let s = state4();
    assert_eq!(s.x.len(), s.layout.n_total);
}

#[test]
fn create_covariance_shape() {
    let s = state4();
    assert_eq!(s.p.nrows(), s.layout.n_total);
    assert_eq!(s.p.ncols(), s.layout.n_total);
}

#[test]
fn create_initial_position() {
    let pos = Vector3::new(1e6, 2e6, 3e6);
    let s = create_full_ekf(pos, &[1, 2], 0, 200.0, 5.0);
    assert_eq!(s.position_ecef(), pos);
}

#[test]
fn create_tropo_default() {
    let s = state4();
    assert!((s.tropo_zwd_m() - 0.15).abs() < 1e-12);
}

#[test]
fn create_vtec_default() {
    let s = state4();
    assert!(s.iono_vtec().iter().all(|v| (*v - 15.0).abs() < 1e-12));
}

#[test]
fn create_sat_ids() {
    let s = state4();
    assert_eq!(s.sat_ids, vec![1, 2, 3, 4]);
}

#[test]
fn accessor_position_sigma_initial() {
    let s = state4();
    let sig = s.position_sigma();
    assert!((sig.x - 100.0).abs() < 1e-6);
}

#[test]
fn accessor_clock_starts_zero() {
    let s = state4();
    assert_eq!(s.clock_bias_m(), 0.0);
    assert_eq!(s.clock_drift_mps(), 0.0);
}

#[test]
fn accessor_tropo_gradient() {
    let s = state4();
    assert_eq!(s.tropo_gradient(), [0.0, 0.0]);
}

#[test]
fn accessor_iono_and_sat_clk_lengths() {
    let s = state4();
    assert_eq!(s.iono_vtec().len(), 4);
    assert_eq!(s.sat_clock_offsets().len(), 4);
    assert!(s.hw_biases().is_empty());
}

#[test]
fn sat_index_found() {
    let s = state4();
    assert_eq!(s.sat_index(3), Some(2));
}

#[test]
fn sat_index_missing() {
    let s = state4();
    assert_eq!(s.sat_index(99), None);
}

#[test]
fn predict_timestamp_advances() {
    let s = state4();
    assert_eq!(predict_full(&s, 2.0, None).timestamp, 2.0);
}

#[test]
fn predict_integrates_velocity_into_position() {
    let mut s = state4();
    let o = s.layout.vel.offset;
    s.x[o] = 1.0;
    let p = predict_full(&s, 2.0, None);
    assert!((p.position_ecef().x - s.position_ecef().x - 2.0).abs() < 1e-9);
}

#[test]
fn predict_grows_covariance() {
    let s = state4();
    let p = predict_full(&s, 1.0, None);
    let o = s.layout.pos.offset;
    assert!(p.p[(o, o)] >= s.p[(o, o)]);
}

#[test]
fn iono_delay_positive() {
    assert!(iono_delay_correction(12.0, 30.0, KU) > 0.0);
}

#[test]
fn iono_delay_grows_at_low_elevation() {
    let high = iono_delay_correction(12.0, 80.0, KU);
    let low = iono_delay_correction(12.0, 15.0, KU);
    assert!(low > high);
}

#[test]
fn tropo_delay_zenith_equals_zwd() {
    let d = tropo_slant_delay(0.2, 0.0, 0.0, 90.0, 0.0);
    assert!((d - 0.2).abs() < 1e-6);
}

#[test]
fn tropo_delay_positive() {
    assert!(tropo_slant_delay(0.2, 0.001, -0.001, 20.0, 45.0) > 0.0);
}

#[test]
fn process_noise_default() {
    let pn = ProcessNoise::default();
    assert!(pn.q_pos > 0.0 && pn.q_iono_vtec > 0.0);
}

fn tdoa_scenario() -> (
    starlinkpnt::kalman_full::FullEkfState,
    Vec<Vector3<f64>>,
    Vector3<f64>,
    Vec<f64>,
) {
    let s = state4();
    let pos = s.position_ecef();
    let reference = geodetic_to_ecef(59.95, 10.80, 45.0);
    let offsets = [
        Vector3::new(0.0, 0.0, 550e3),
        Vector3::new(3e6, 0.0, 4e6),
        Vector3::new(-3e6, 1e6, 4e6),
        Vector3::new(0.0, -3e6, 4e6),
    ];
    let sats: Vec<Vector3<f64>> = offsets.iter().map(|o| pos + o).collect();
    let tdoa: Vec<f64> = sats
        .iter()
        .map(|sat| (sat - pos).norm() - (sat - &reference).norm())
        .collect();
    (s, sats, reference, tdoa)
}

#[test]
fn update_tdoa_full_runs() {
    let (s, sats, reference, tdoa) = tdoa_scenario();
    let az = vec![0.0; sats.len()];
    let el = vec![60.0; sats.len()];
    let out = update_tdoa_full(&s, &sats, &az, &el, &reference, &tdoa, 3.0, false, false).unwrap();
    assert!(out.x.iter().all(|v| v.is_finite()));
    assert_eq!(out.n_updates, s.n_updates + 1);
}

#[test]
fn update_tdoa_full_with_atmosphere_runs() {
    let (s, sats, reference, tdoa) = tdoa_scenario();
    let az = vec![45.0; sats.len()];
    let el = vec![45.0; sats.len()];
    let out = update_tdoa_full(&s, &sats, &az, &el, &reference, &tdoa, 3.0, true, true).unwrap();
    assert!(out.x.iter().all(|v| v.is_finite()));
}

#[test]
fn update_doppler_full_runs() {
    let (s, sats, _, _) = tdoa_scenario();
    let vels: Vec<Vector3<f64>> = sats
        .iter()
        .map(|_| Vector3::new(7000.0, 0.0, 0.0))
        .collect();
    let dop = vec![0.0; sats.len()];
    let out = update_doppler_full(&s, &sats, &vels, &dop, 0.5).unwrap();
    assert!(out.x.iter().all(|v| v.is_finite()));
}

#[test]
fn ztd_constraint_moves_toward_observation() {
    let s = state4();
    let out = update_ztd_constraint(&s, 2.5, 2.3, 0.01);
    let before = s.tropo_zwd_m();
    let after = out.tropo_zwd_m();
    assert!((after - 0.2).abs() < (before - 0.2).abs());
}

#[test]
fn iono_constraint_updates_vtec() {
    let s = state4();
    let before = s.iono_vtec()[0];
    let out = update_iono_constraint(&s, 0, 25.0, 1.0);
    assert!((out.iono_vtec()[0] - 25.0).abs() < (before - 25.0).abs());
}

#[test]
fn sat_clock_constraint_updates_offset() {
    let s = state4();
    let out = update_sat_clock_constraint(&s, 0, 100.0, 1.0);
    assert!(out.sat_clock_offsets()[0] > 0.0);
}

#[test]
fn simulate_full_ekf_fields_finite() {
    let r = simulate_full_ekf(8, 15, 1.0, 3.0, 0.5, 42).unwrap();
    assert_eq!(r.position_errors.len(), 15);
    assert_eq!(r.zwd_errors.len(), 15);
    assert_eq!(r.n_states, 11 + 2 * 8);
    assert!(r.final_position_error_m.is_finite());
    assert!(r.final_zwd_error_m.is_finite());
}
