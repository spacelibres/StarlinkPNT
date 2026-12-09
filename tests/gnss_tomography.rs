use approx::assert_relative_eq;
use nalgebra::DVector;

use starlinkpnt::gnss::tomography::{
    build_observation_matrix, create_grid, refractivity_to_delay, simulate_tomography,
    solve_tomography, trace_ray, SlantObservation, VoxelGrid,
};

fn grid() -> VoxelGrid {
    create_grid(59.92, 10.79, 0.3, 2, None)
}

fn obs(az: f64, el: f64) -> SlantObservation {
    SlantObservation {
        station_lat: 59.92,
        station_lon: 10.79,
        station_alt_km: 0.1,
        azimuth_deg: az,
        elevation_deg: el,
        slant_wet_delay_m: 0.0,
        sigma_m: 0.005,
    }
}

#[test]
fn grid_n_lat() {
    assert_eq!(grid().n_lat(), 2);
}

#[test]
fn grid_n_lon() {
    assert_eq!(grid().n_lon(), 2);
}

#[test]
fn grid_n_layers() {
    assert_eq!(grid().n_layers(), 6);
}

#[test]
fn grid_n_voxels() {
    assert_eq!(grid().n_voxels(), 24);
}

#[test]
fn grid_layer_thickness_sum() {
    let sum: f64 = grid().layer_thicknesses_m().iter().sum();
    assert_relative_eq!(sum, 16_000.0, epsilon = 1e-6);
}

#[test]
fn grid_layer_thickness_len() {
    assert_eq!(grid().layer_thicknesses_m().len(), 6);
}

#[test]
fn voxel_index_formula() {
    let g = grid();
    assert_eq!(g.voxel_index(1, 1, 2), 2 * 4 + 1 * 2 + 1);
}

#[test]
fn voxel_indices_unique() {
    let g = grid();
    let mut seen = std::collections::HashSet::new();
    for k in 0..g.n_layers() {
        for i in 0..g.n_lat() {
            for j in 0..g.n_lon() {
                assert!(seen.insert(g.voxel_index(i, j, k)));
            }
        }
    }
    assert_eq!(seen.len(), g.n_voxels());
}

#[test]
fn voxel_center_values() {
    let (lat, lon, h) = grid().voxel_center(0, 0, 0);
    assert_relative_eq!(lat, 59.92 - 0.3 + 0.15, epsilon = 1e-9);
    assert_relative_eq!(lon, 10.79 - 0.3 + 0.15, epsilon = 1e-9);
    assert_relative_eq!(h, 0.5, epsilon = 1e-9);
}

#[test]
fn create_grid_custom_layers() {
    let g = create_grid(0.0, 0.0, 1.0, 1, Some(&[2.0, 4.0]));
    assert_eq!(g.n_layers(), 2);
    assert_eq!(g.n_voxels(), 2);
}

#[test]
fn trace_ray_nonempty() {
    let g = grid();
    let path = trace_ray(&g, &obs(0.0, 45.0), 16.0, 0.1);
    assert!(!path.is_empty());
}

#[test]
fn trace_ray_positive_lengths() {
    let g = grid();
    let path = trace_ray(&g, &obs(45.0, 40.0), 16.0, 0.1);
    assert!(path.values().all(|v| *v > 0.0));
}

#[test]
fn trace_ray_horizontal_empty() {
    let g = grid();
    let path = trace_ray(&g, &obs(0.0, 0.5), 16.0, 0.1);
    assert!(path.is_empty());
}

#[test]
fn trace_ray_step_multiple() {
    let g = grid();
    let path = trace_ray(&g, &obs(30.0, 50.0), 16.0, 0.1);
    for v in path.values() {
        let steps = (v / 100.0).round();
        assert_relative_eq!(*v, steps * 100.0, epsilon = 1e-9);
    }
}

#[test]
fn build_matrix_shape() {
    let g = grid();
    let obss = vec![
        obs(0.0, 45.0),
        obs(90.0, 30.0),
        obs(180.0, 60.0),
        obs(270.0, 20.0),
    ];
    let (a, y, w) = build_observation_matrix(&g, &obss);
    assert_eq!(a.nrows(), 4);
    assert_eq!(a.ncols(), g.n_voxels());
    assert_eq!(y.len(), 4);
    assert_eq!(w.len(), 4);
}

#[test]
fn build_matrix_y_matches_observation() {
    let g = grid();
    let mut o = obs(0.0, 45.0);
    o.slant_wet_delay_m = 0.123;
    let (_, y, _) = build_observation_matrix(&g, &[o]);
    assert_relative_eq!(y[0], 0.123, epsilon = 1e-12);
}

#[test]
fn build_matrix_weights_inverse_variance() {
    let g = grid();
    let (_, _, w) = build_observation_matrix(&g, &[obs(0.0, 45.0)]);
    assert_relative_eq!(w[0], 1.0 / 0.005f64.powi(2), epsilon = 1e-6);
}

#[test]
fn build_matrix_nonnegative_entries() {
    let g = grid();
    let (a, _, _) = build_observation_matrix(&g, &[obs(0.0, 45.0)]);
    assert!(a.iter().all(|v| *v >= 0.0));
}

#[test]
fn solve_empty_errors() {
    assert!(solve_tomography(&grid(), &[], 0.1).is_err());
}

fn constant_field_case() -> (VoxelGrid, Vec<SlantObservation>) {
    let g = grid();
    let true_field = vec![50.0f64; g.n_voxels()];
    let mut obss = Vec::new();
    for az in [0.0, 90.0, 180.0, 270.0] {
        for el in [20.0, 40.0, 60.0, 80.0] {
            let mut o = obs(az, el);
            let ray = trace_ray(&g, &o, 16.0, 0.1);
            o.slant_wet_delay_m = ray.iter().map(|(idx, p)| true_field[*idx] * 1e-6 * p).sum();
            obss.push(o);
        }
    }
    (g, obss)
}

#[test]
fn solve_synthetic_finite() {
    let (g, obss) = constant_field_case();
    let x = solve_tomography(&g, &obss, 0.01).unwrap();
    assert!(x.iter().all(|v| v.is_finite()));
}

#[test]
fn solve_synthetic_nonnegative() {
    let (g, obss) = constant_field_case();
    let x = solve_tomography(&g, &obss, 0.01).unwrap();
    assert!(x.iter().all(|v| *v >= 0.0));
}

#[test]
fn solve_synthetic_reasonable_mean() {
    let (g, obss) = constant_field_case();
    let x = solve_tomography(&g, &obss, 0.01).unwrap();
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    assert!(mean > 0.0 && mean < 500.0);
}

#[test]
fn refractivity_to_delay_shape() {
    let g = grid();
    let zwd = refractivity_to_delay(&vec![10.0; g.n_voxels()], &g);
    assert_eq!(zwd.len(), g.n_lat() * g.n_lon());
}

#[test]
fn refractivity_to_delay_constant() {
    let g = grid();
    let zwd = refractivity_to_delay(&vec![100.0; g.n_voxels()], &g);
    assert_relative_eq!(zwd[0], 1.6, epsilon = 1e-6);
}

#[test]
fn simulate_fields_len() {
    let r = simulate_tomography(59.92, 10.79, 6, 20, 2, 0.005, 0.3, 0.1, 42).unwrap();
    assert_eq!(r.true_field.len(), r.solved_field.len());
    assert_eq!(r.true_field.len(), r.grid.n_voxels());
}

#[test]
fn simulate_rms_finite() {
    let r = simulate_tomography(59.92, 10.79, 6, 20, 2, 0.005, 0.3, 0.1, 42).unwrap();
    assert!(r.rms_error_ppm.is_finite());
}

#[test]
fn simulate_correlation_bounded() {
    let r = simulate_tomography(59.92, 10.79, 6, 20, 2, 0.005, 0.3, 0.1, 42).unwrap();
    assert!(r.correlation >= -1.0 && r.correlation <= 1.0);
}

#[test]
fn simulate_n_observations() {
    let r = simulate_tomography(59.92, 10.79, 6, 20, 2, 0.005, 0.3, 0.1, 42).unwrap();
    assert_eq!(r.n_observations, 6 * 20);
}

#[test]
fn simulate_grid_dims() {
    let r = simulate_tomography(59.92, 10.79, 4, 10, 2, 0.005, 0.3, 0.1, 42).unwrap();
    assert_eq!(r.grid.n_lat(), 2);
    assert_eq!(r.grid.n_lon(), 2);
    assert_eq!(r.grid.n_layers(), 6);
}

#[test]
fn simulate_seed_reproducible() {
    let a = simulate_tomography(59.92, 10.79, 6, 20, 2, 0.005, 0.3, 0.1, 7).unwrap();
    let b = simulate_tomography(59.92, 10.79, 6, 20, 2, 0.005, 0.3, 0.1, 7).unwrap();
    assert_relative_eq!(a.rms_error_ppm, b.rms_error_ppm, epsilon = 1e-9);
    assert_relative_eq!(a.true_field[0], b.true_field[0], epsilon = 1e-12);
}

#[test]
fn solution_nonnegative_vector() {
    let (g, obss) = constant_field_case();
    let x = solve_tomography(&g, &obss, 0.1).unwrap();
    let v = DVector::from_iterator(x.len(), x.iter().copied());
    assert!(v.iter().all(|e| *e >= 0.0));
}
