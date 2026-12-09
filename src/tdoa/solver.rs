//! TDOA-based position solver.
//!
//!
//! Observation equation:
//!   dRho_i = |sat_i - rover| - |sat_i - ref| + c*dt_rover
//!
//! Besides the point solution we propagate a *formal* position covariance.
//! Two modes are supported:
//!
//! * relative weights (`weights`): the covariance is scaled by the a-posteriori
//!   variance factor `chi2 / dof` (classic least-squares, absolute scale from
//!   the residuals).
//! * absolute weights (`solve_position_tdoa_with_sigma`): weights are `1/sigma_i^2`
//!   in metres, so the covariance already carries an absolute scale; it is only
//!   inflated when the residuals show model mismatch (`max(1, chi2/dof)`).

use anyhow::{bail, Result};
use nalgebra::{DMatrix, DVector, Matrix3, Matrix4, Vector3, Vector4};

use crate::core::coordinates::{ecef_to_geodetic, enu_rotation};
use crate::core::C;

/// Result of a TDOA position solution.
pub struct TdoaSolution {
    pub position_ecef: Vector3<f64>,
    pub clock_bias_s: f64,
    pub residuals_m: Vec<f64>,
    /// Unweighted RMS of the post-fit residuals [m].
    pub rms_m: f64,
    /// Weighted RMS of the post-fit residuals [m].
    pub weighted_rms_m: f64,
    pub gdop: f64,
    pub pdop: f64,
    /// Diagonal of the weighted hat matrix per measurement (0..1). A value
    /// close to 1 means the measurement largely determines its own residual.
    pub leverage: Vec<f64>,
    /// Formal position covariance in ECEF + clock [m^2].
    pub covariance: Option<Matrix4<f64>>,
    /// Formal horizontal 1-sigma [m] (east + north combined).
    pub sigma_h_m: f64,
    /// Formal vertical 1-sigma [m].
    pub sigma_v_m: f64,
    /// Formal 3D 1-sigma [m].
    pub sigma_3d_m: f64,
    /// A-posteriori variance factor (>= 1). ~1 means the noise model fits.
    pub variance_factor: f64,
    pub n_satellites: usize,
    pub converged: bool,
}

fn residual_and_jacobian(
    state: &Vector4<f64>,
    satellite_positions: &[Vector3<f64>],
    reference_position: &Vector3<f64>,
    tdoa_measurements_m: &[f64],
) -> (DVector<f64>, DMatrix<f64>) {
    let n = satellite_positions.len();
    let pos = Vector3::new(state[0], state[1], state[2]);
    let cdt = state[3];

    let mut residuals = DVector::zeros(n);
    let mut jac = DMatrix::zeros(n, 4);

    for i in 0..n {
        let d = satellite_positions[i] - pos; // sat - rover
        let range_rover = d.norm();
        let range_ref = (satellite_positions[i] - reference_position).norm();

        residuals[i] = range_rover - range_ref + cdt - tdoa_measurements_m[i];

        // d(range_rover)/d(pos) = (pos - sat) / range = -d / range
        let e = -d / range_rover;
        jac[(i, 0)] = e.x;
        jac[(i, 1)] = e.y;
        jac[(i, 2)] = e.z;
        jac[(i, 3)] = 1.0;
    }

    (residuals, jac)
}

/// Solve rover position from TDOA measurements with optional relative weights.
pub fn solve_position_tdoa(
    satellite_positions: &[Vector3<f64>],
    reference_position: &Vector3<f64>,
    tdoa_measurements_s: &[f64],
    initial_guess: Option<&Vector3<f64>>,
    weights: Option<&[f64]>,
) -> Result<TdoaSolution> {
    solve_internal(
        satellite_positions,
        reference_position,
        tdoa_measurements_s,
        initial_guess,
        weights,
        false,
    )
}

/// Solve with absolute per-measurement 1-sigma uncertainties [m].
///
/// The weights become `1 / sigma_i^2`, so the resulting covariance is a genuine
/// absolute 1-sigma estimate (optionally inflated by `max(1, chi2/dof)` when the
/// residuals indicate model mismatch).
pub fn solve_position_tdoa_with_sigma(
    satellite_positions: &[Vector3<f64>],
    reference_position: &Vector3<f64>,
    tdoa_measurements_s: &[f64],
    initial_guess: Option<&Vector3<f64>>,
    measurement_sigma_m: &[f64],
) -> Result<TdoaSolution> {
    if measurement_sigma_m.len() != satellite_positions.len() {
        bail!("measurement_sigma_m length must match satellite_positions");
    }
    let weights: Vec<f64> = measurement_sigma_m
        .iter()
        .map(|s| {
            if s.is_finite() && *s > 0.0 {
                1.0 / (s * s)
            } else {
                0.0
            }
        })
        .collect();
    solve_internal(
        satellite_positions,
        reference_position,
        tdoa_measurements_s,
        initial_guess,
        Some(&weights),
        true,
    )
}

fn solve_internal(
    satellite_positions: &[Vector3<f64>],
    reference_position: &Vector3<f64>,
    tdoa_measurements_s: &[f64],
    initial_guess: Option<&Vector3<f64>>,
    weights: Option<&[f64]>,
    absolute_weights: bool,
) -> Result<TdoaSolution> {
    let n_sats = satellite_positions.len();
    if n_sats < 4 {
        bail!("Need >= 4 satellites, got {n_sats}");
    }
    if tdoa_measurements_s.len() != n_sats {
        bail!("tdoa_measurements_s length must match satellite_positions");
    }
    if let Some(w) = weights {
        if w.len() != n_sats {
            bail!("weights length must match satellite_positions");
        }
    }

    let tdoa_m: Vec<f64> = tdoa_measurements_s.iter().map(|t| t * C).collect();
    let start = initial_guess.copied().unwrap_or(*reference_position);
    let mut x = Vector4::new(start.x, start.y, start.z, 0.0);

    let mut converged = false;

    for _ in 0..100 {
        let (r, j) = residual_and_jacobian(&x, satellite_positions, reference_position, &tdoa_m);

        let mut jtj = DMatrix::zeros(4, 4);
        let mut jtr = DVector::zeros(4);

        for i in 0..n_sats {
            let w = weights.map(|w| w[i]).unwrap_or(1.0);
            for a in 0..4 {
                jtr[a] += w * j[(i, a)] * r[i];
                for b in 0..4 {
                    jtj[(a, b)] += w * j[(i, a)] * j[(i, b)];
                }
            }
        }

        // Levenberg-style damping for numerical robustness.
        for a in 0..4 {
            jtj[(a, a)] += 1e-9;
        }

        let step = match jtj.lu().solve(&(-jtr)) {
            Some(s) => s,
            None => break,
        };
        let step_fixed = Vector4::new(step[0], step[1], step[2], step[3]);
        x += step_fixed;

        // Relative to the ECEF coordinate magnitude: an absolute metre-scale
        // threshold sits below the rounding noise of the iteration.
        if step_fixed.norm() <= 1e-10 * (1.0 + x.norm()) {
            converged = true;
            break;
        }
        if !x.iter().all(|v| v.is_finite()) {
            break;
        }
    }

    let (residuals, j_final) =
        residual_and_jacobian(&x, satellite_positions, reference_position, &tdoa_m);

    // Geometry-only DOP (unit weights), independent of the measurement noise.
    let (gdop, pdop) = match (j_final.transpose() * &j_final).try_inverse() {
        Some(q) => (
            q.trace().max(0.0).sqrt(),
            (q[(0, 0)] + q[(1, 1)] + q[(2, 2)]).max(0.0).sqrt(),
        ),
        None => (f64::NAN, f64::NAN),
    };

    // Weighted normal matrix and weighted residual sum.
    let mut nmat: DMatrix<f64> = DMatrix::zeros(4, 4);
    let mut chi2: f64 = 0.0;
    let mut sum_w: f64 = 0.0;
    for i in 0..n_sats {
        let w = weights.map(|w| w[i]).unwrap_or(1.0);
        chi2 += w * residuals[i] * residuals[i];
        sum_w += w;
        for a in 0..4 {
            for b in 0..4 {
                nmat[(a, b)] += w * j_final[(i, a)] * j_final[(i, b)];
            }
        }
    }

    let dof = n_sats.saturating_sub(4) as f64;
    let raw_factor = if dof > 0.0 && chi2.is_finite() {
        chi2 / dof
    } else {
        1.0
    };
    // Absolute weights already have physical units; only inflate on mismatch.
    // Relative weights derive the absolute scale from the residual spread.
    let variance_factor = if absolute_weights {
        raw_factor.max(1.0)
    } else {
        raw_factor
    };
    let scale = variance_factor;

    let q = nmat.try_inverse();
    let covariance = q
        .as_ref()
        .map(|q| Matrix4::from_fn(|i, j| q[(i, j)] * scale));

    let leverage: Vec<f64> = q.as_ref().map_or_else(
        || vec![f64::NAN; n_sats],
        |q| {
            let q4 = Matrix4::from_fn(|i, j| q[(i, j)]);
            (0..n_sats)
                .map(|i| {
                    let w = weights.map(|w| w[i]).unwrap_or(1.0);
                    let ji: Vector4<f64> = Vector4::new(
                        j_final[(i, 0)],
                        j_final[(i, 1)],
                        j_final[(i, 2)],
                        j_final[(i, 3)],
                    );
                    (w * ji.dot(&(q4 * ji))).clamp(0.0, 1.0)
                })
                .collect()
        },
    );

    let (sigma_h_m, sigma_v_m, sigma_3d_m) = if let Some(q) = q.as_ref() {
        let position = Vector3::new(x[0], x[1], x[2]);
        let (lat, lon, _) = ecef_to_geodetic(position.x, position.y, position.z);
        let rot = enu_rotation(lat, lon);
        let cov_ecef = Matrix3::from_fn(|i, j| q[(i, j)] * scale);
        let cov_enu = rot * cov_ecef * rot.transpose();
        let h = (cov_enu[(0, 0)] + cov_enu[(1, 1)]).max(0.0).sqrt();
        let v = cov_enu[(2, 2)].max(0.0).sqrt();
        let d3 = (cov_ecef[(0, 0)] + cov_ecef[(1, 1)] + cov_ecef[(2, 2)])
            .max(0.0)
            .sqrt();
        (h, v, d3)
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    };

    let rms_m = (residuals.iter().map(|r| r * r).sum::<f64>() / n_sats as f64).sqrt();
    let weighted_rms_m = if sum_w > 0.0 {
        (chi2 / sum_w).max(0.0).sqrt()
    } else {
        rms_m
    };

    Ok(TdoaSolution {
        position_ecef: Vector3::new(x[0], x[1], x[2]),
        clock_bias_s: x[3] / C,
        residuals_m: residuals.iter().copied().collect(),
        rms_m,
        weighted_rms_m,
        gdop,
        pdop,
        leverage,
        covariance,
        sigma_h_m,
        sigma_v_m,
        sigma_3d_m,
        variance_factor,
        n_satellites: n_sats,
        converged,
    })
}

/// Form double-differences to eliminate receiver clock bias.
pub fn double_difference_tdoa(tdoa_rover_ref: &[f64], reference_satellite_idx: usize) -> Vec<f64> {
    let ref_val = tdoa_rover_ref[reference_satellite_idx];
    tdoa_rover_ref
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != reference_satellite_idx)
        .map(|(_, v)| v - ref_val)
        .collect()
}

/// Dilution of precision for a given satellite geometry.
pub struct Dop {
    pub gdop: f64,
    pub pdop: f64,
    pub hdop: f64,
    pub vdop: f64,
    pub tdop: f64,
}

/// Compute dilution of precision (ECEF based; hdop/vdop are ECEF components).
pub fn compute_dop(satellite_positions: &[Vector3<f64>], station_position: &Vector3<f64>) -> Dop {
    let n = satellite_positions.len();
    let mut h = DMatrix::zeros(n, 4);
    for i in 0..n {
        let d = station_position - satellite_positions[i];
        let range = d.norm();
        let e = d / range;
        h[(i, 0)] = e.x;
        h[(i, 1)] = e.y;
        h[(i, 2)] = e.z;
        h[(i, 3)] = 1.0;
    }

    match (h.transpose() * &h).try_inverse() {
        Some(q) => Dop {
            gdop: q.trace().max(0.0).sqrt(),
            pdop: (q[(0, 0)] + q[(1, 1)] + q[(2, 2)]).max(0.0).sqrt(),
            hdop: (q[(0, 0)] + q[(1, 1)]).max(0.0).sqrt(),
            vdop: q[(2, 2)].max(0.0).sqrt(),
            tdop: q[(3, 3)].max(0.0).sqrt(),
        },
        None => Dop {
            gdop: f64::NAN,
            pdop: f64::NAN,
            hdop: f64::NAN,
            vdop: f64::NAN,
            tdop: f64::NAN,
        },
    }
}
