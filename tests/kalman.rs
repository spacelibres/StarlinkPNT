use starlinkpnt::core::coordinates::geodetic_to_ecef;
use starlinkpnt::kalman::{create_ekf, predict, update_tdoa};

#[test]
fn create_and_predict() {
    let pos = geodetic_to_ecef(59.92, 10.75, 30.0);
    let state = create_ekf(pos, 100.0, 1.0, 300.0);
    assert_eq!(state.x.len(), 7);
    assert_eq!(state.p.nrows(), 7);

    let pred = predict(&state, 1.0, 0.1, 0.01, 10.0);
    assert_eq!(pred.timestamp, 1.0);
    assert!((pred.position_ecef() - pos).norm() < 1e-6);
}

#[test]
fn tdoa_update_reduces_error() {
    let true_pos = geodetic_to_ecef(59.92, 10.75, 30.0);
    let reference = geodetic_to_ecef(59.95, 10.80, 45.0);

    // Four satellites around the receiver.
    let offsets = [
        [0.0, 0.0, 550_000.0],
        [3_000_000.0, 0.0, 4_000_000.0],
        [-3_000_000.0, 1_000_000.0, 4_000_000.0],
        [0.0, -3_000_000.0, 4_000_000.0],
    ];
    let sats: Vec<_> = offsets
        .iter()
        .map(|o| true_pos + nalgebra::Vector3::from_row_slice(o))
        .collect();

    let tdoa_m: Vec<f64> = sats
        .iter()
        .map(|s: &nalgebra::Vector3<f64>| (s - true_pos).norm() - (s - reference).norm())
        .collect();

    let initial = true_pos + nalgebra::Vector3::new(500.0, -500.0, 200.0);
    let mut state = create_ekf(initial, 1000.0, 1.0, 300.0);
    let before = (state.position_ecef() - true_pos).norm();

    for _ in 0..10 {
        state = update_tdoa(&state, &sats, &reference, &tdoa_m, 1.0).unwrap();
    }

    let after = (state.position_ecef() - true_pos).norm();
    assert!(
        after < before,
        "expected error to shrink: {before} -> {after}"
    );
}
