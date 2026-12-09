//! Atmospheric tomography: 3D wet refractivity from slant observations.
//!

use anyhow::{bail, Result};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use std::collections::HashMap;

pub const DEFAULT_LAYER_TOPS_KM: [f64; 6] = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0];

#[derive(Debug, Clone)]
pub struct VoxelGrid {
    pub lat_edges: Vec<f64>,
    pub lon_edges: Vec<f64>,
    pub height_edges_km: Vec<f64>,
}

impl VoxelGrid {
    pub fn n_lat(&self) -> usize {
        self.lat_edges.len().saturating_sub(1)
    }
    pub fn n_lon(&self) -> usize {
        self.lon_edges.len().saturating_sub(1)
    }
    pub fn n_layers(&self) -> usize {
        self.height_edges_km.len().saturating_sub(1)
    }
    pub fn n_voxels(&self) -> usize {
        self.n_lat() * self.n_lon() * self.n_layers()
    }
    pub fn layer_thicknesses_m(&self) -> Vec<f64> {
        self.height_edges_km
            .windows(2)
            .map(|w| (w[1] - w[0]) * 1000.0)
            .collect()
    }
    pub fn voxel_index(&self, i_lat: usize, i_lon: usize, i_layer: usize) -> usize {
        i_layer * self.n_lat() * self.n_lon() + i_lat * self.n_lon() + i_lon
    }
    pub fn voxel_center(&self, i_lat: usize, i_lon: usize, i_layer: usize) -> (f64, f64, f64) {
        (
            (self.lat_edges[i_lat] + self.lat_edges[i_lat + 1]) / 2.0,
            (self.lon_edges[i_lon] + self.lon_edges[i_lon + 1]) / 2.0,
            (self.height_edges_km[i_layer] + self.height_edges_km[i_layer + 1]) / 2.0,
        )
    }
}

pub fn create_grid(
    center_lat: f64,
    center_lon: f64,
    extent_deg: f64,
    n_horizontal: usize,
    layer_tops_km: Option<&[f64]>,
) -> VoxelGrid {
    let make_edges = |center: f64| -> Vec<f64> {
        (0..=n_horizontal)
            .map(|i| center - extent_deg + 2.0 * extent_deg * i as f64 / n_horizontal.max(1) as f64)
            .collect()
    };
    let mut height_edges = vec![0.0];
    let tops: &[f64] = layer_tops_km.unwrap_or(&DEFAULT_LAYER_TOPS_KM);
    height_edges.extend_from_slice(tops);
    VoxelGrid {
        lat_edges: make_edges(center_lat),
        lon_edges: make_edges(center_lon),
        height_edges_km: height_edges,
    }
}

#[derive(Debug, Clone)]
pub struct SlantObservation {
    pub station_lat: f64,
    pub station_lon: f64,
    pub station_alt_km: f64,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub slant_wet_delay_m: f64,
    pub sigma_m: f64,
}

/// Ray-march through the voxel grid, returning path length per voxel.
pub fn trace_ray(
    grid: &VoxelGrid,
    obs: &SlantObservation,
    max_height_km: f64,
    step_km: f64,
) -> HashMap<usize, f64> {
    let az = obs.azimuth_deg.to_radians();
    let el = obs.elevation_deg.to_radians();
    let de = az.sin() * el.cos();
    let dn = az.cos() * el.cos();
    let du = el.sin();

    let km_per_deg_lat = 111.32;
    let km_per_deg_lon = 111.32 * obs.station_lat.to_radians().cos();

    let dlat_per_km = dn / km_per_deg_lat;
    let dlon_per_km = if km_per_deg_lon > 1.0 {
        de / km_per_deg_lon
    } else {
        0.0
    };
    let dh_per_km = du;

    let mut path = HashMap::new();
    if dh_per_km < 0.01 {
        return path;
    }

    let n_steps = (((max_height_km - obs.station_alt_km) / (step_km * dh_per_km)).ceil() as usize)
        .min(100_000);

    let mut lat = obs.station_lat;
    let mut lon = obs.station_lon;
    let mut h = obs.station_alt_km;

    for _ in 0..n_steps {
        lat += dlat_per_km * step_km;
        lon += dlon_per_km * step_km;
        h += dh_per_km * step_km;
        if h > max_height_km || h < 0.0 {
            break;
        }

        let i_lat = upper_bound(&grid.lat_edges, lat).wrapping_sub(1);
        let i_lon = upper_bound(&grid.lon_edges, lon).wrapping_sub(1);
        let i_layer = upper_bound(&grid.height_edges_km, h).wrapping_sub(1);

        if i_lat < grid.n_lat() && i_lon < grid.n_lon() && i_layer < grid.n_layers() {
            let idx = grid.voxel_index(i_lat, i_lon, i_layer);
            *path.entry(idx).or_insert(0.0) += step_km * 1000.0;
        }
    }

    path
}

fn upper_bound(edges: &[f64], value: f64) -> usize {
    for (i, e) in edges.iter().enumerate() {
        if *e > value {
            return i;
        }
    }
    edges.len()
}

pub fn build_observation_matrix(
    grid: &VoxelGrid,
    observations: &[SlantObservation],
) -> (DMatrix<f64>, DVector<f64>, Vec<f64>) {
    let n_obs = observations.len();
    let n_vox = grid.n_voxels();
    let mut a = DMatrix::zeros(n_obs, n_vox);
    let mut y = DVector::zeros(n_obs);
    let mut w = vec![0.0f64; n_obs];

    for (i, obs) in observations.iter().enumerate() {
        for (idx, path_m) in trace_ray(grid, obs, 16.0, 0.1) {
            a[(i, idx)] = path_m * 1e-6;
        }
        y[i] = obs.slant_wet_delay_m;
        w[i] = 1.0 / obs.sigma_m.max(1e-9).powi(2);
    }
    (a, y, w)
}

/// Solve for wet refractivity using damped normal equations.
pub fn solve_tomography(
    grid: &VoxelGrid,
    observations: &[SlantObservation],
    damping: f64,
) -> Result<Vec<f64>> {
    if observations.is_empty() {
        bail!("no observations");
    }
    let (a, y, w) = build_observation_matrix(grid, observations);
    let mut ata = a.transpose() * &a;
    let mut aty = a.transpose() * &y;

    // Apply observation weights (diagonal).
    for i in 0..w.len() {
        // Weighted normal equations: A^T W A, A^T W y.
        if (w[i] - 1.0).abs() > 1e-12 {
            // Rebuild contributions for this observation.
            for p in 0..a.ncols() {
                let aip = a[(i, p)];
                if aip == 0.0 {
                    continue;
                }
                for q in 0..a.ncols() {
                    let aiq = a[(i, q)];
                    if aiq != 0.0 {
                        ata[(p, q)] += (w[i] - 1.0) * aip * aiq;
                    }
                }
                aty[p] += (w[i] - 1.0) * aip * y[i];
            }
        }
    }

    for i in 0..ata.nrows() {
        ata[(i, i)] += damping.max(1e-12);
    }

    let n = ata.nrows();
    let x = ata.lu().solve(&aty).unwrap_or_else(|| DVector::zeros(n));
    Ok(x.iter().map(|v| v.max(0.0)).collect())
}

/// Convert refractivity field to zenith wet delay per column.
pub fn refractivity_to_delay(refractivity_ppm: &[f64], grid: &VoxelGrid) -> Vec<f64> {
    let thicknesses = grid.layer_thicknesses_m();
    let n_lat = grid.n_lat();
    let n_lon = grid.n_lon();
    let mut zwd = vec![0.0f64; n_lat * n_lon];

    for k in 0..grid.n_layers() {
        for i in 0..n_lat {
            for j in 0..n_lon {
                let idx = grid.voxel_index(i, j, k);
                zwd[i * n_lon + j] += refractivity_ppm[idx] * 1e-6 * thicknesses[k];
            }
        }
    }
    zwd
}

pub struct TomographyResult {
    pub grid: VoxelGrid,
    pub true_field: Vec<f64>,
    pub solved_field: Vec<f64>,
    pub n_stations: usize,
    pub n_observations: usize,
    pub rms_error_ppm: f64,
    pub correlation: f64,
}

pub fn simulate_tomography(
    center_lat: f64,
    center_lon: f64,
    n_stations: usize,
    n_satellites: usize,
    n_horizontal: usize,
    noise_m: f64,
    extent_deg: f64,
    damping: f64,
    seed: u64,
) -> Result<TomographyResult> {
    let mut rng = StdRng::seed_from_u64(seed);
    let grid = create_grid(center_lat, center_lon, extent_deg, n_horizontal, None);

    let mut true_field = vec![0.0f64; grid.n_voxels()];
    for k in 0..grid.n_layers() {
        let h_center = (grid.height_edges_km[k] + grid.height_edges_km[k + 1]) / 2.0;
        let base = 80.0 * (-h_center / 2.2).exp();
        for i in 0..grid.n_lat() {
            for j in 0..grid.n_lon() {
                let var: f64 = 1.0 + 0.2 * rng.sample::<f64, _>(StandardNormal);
                let idx = grid.voxel_index(i, j, k);
                true_field[idx] = (base * var).max(0.0);
            }
        }
    }

    let mut stations = Vec::new();
    for i in 0..n_stations.saturating_sub(1) {
        let angle = 2.0 * std::f64::consts::PI * i as f64 / (n_stations.max(2) - 1) as f64;
        let r = extent_deg * 0.4;
        stations.push((
            center_lat + r * angle.cos(),
            center_lon + r * angle.sin(),
            0.1,
        ));
    }
    stations.push((center_lat, center_lon, 0.1));

    let mut observations = Vec::new();
    for (s_lat, s_lon, s_alt) in &stations {
        for _ in 0..n_satellites {
            let az: f64 = rng.gen_range(0.0..360.0);
            let el: f64 = rng.gen_range(15.0..85.0);
            let temp = SlantObservation {
                station_lat: *s_lat,
                station_lon: *s_lon,
                station_alt_km: *s_alt,
                azimuth_deg: az,
                elevation_deg: el,
                slant_wet_delay_m: 0.0,
                sigma_m: noise_m,
            };
            let ray = trace_ray(&grid, &temp, 16.0, 0.1);
            let mut true_delay: f64 = ray
                .iter()
                .map(|(idx, path_m)| true_field[*idx] * 1e-6 * path_m)
                .sum();
            true_delay += rng.sample::<f64, _>(StandardNormal) * noise_m;

            observations.push(SlantObservation {
                slant_wet_delay_m: true_delay,
                ..temp
            });
        }
    }

    let solved_field = solve_tomography(&grid, &observations, damping)?;

    let rms_error_ppm = (solved_field
        .iter()
        .zip(true_field.iter())
        .map(|(s, t)| (s - t).powi(2))
        .sum::<f64>()
        / true_field.len().max(1) as f64)
        .sqrt();

    let mean_s = solved_field.iter().sum::<f64>() / solved_field.len().max(1) as f64;
    let mean_t = true_field.iter().sum::<f64>() / true_field.len().max(1) as f64;
    let cov = solved_field
        .iter()
        .zip(true_field.iter())
        .map(|(s, t)| (s - mean_s) * (t - mean_t))
        .sum::<f64>();
    let var_s = solved_field
        .iter()
        .map(|s| (s - mean_s).powi(2))
        .sum::<f64>();
    let var_t = true_field.iter().map(|t| (t - mean_t).powi(2)).sum::<f64>();
    let correlation = if var_s > 0.0 && var_t > 0.0 {
        cov / (var_s.sqrt() * var_t.sqrt())
    } else {
        0.0
    };

    Ok(TomographyResult {
        grid,
        true_field,
        solved_field,
        n_stations,
        n_observations: observations.len(),
        rms_error_ppm,
        correlation,
    })
}
