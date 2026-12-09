//! SGP4 propagation and satellite position/velocity computation.
//!

use anyhow::{anyhow, Result};
use chrono::{DateTime, Duration, Utc};
use nalgebra::Vector3;
use sgp4::{Constants, Elements, MinutesSinceEpoch};

use crate::orbit::tle::tle_epoch;

/// An SGP4 satellite plus its TLE epoch.
pub struct Satellite {
    pub elements: Elements,
    pub constants: Constants,
    pub epoch: DateTime<Utc>,
}

/// Create SGP4 satellite object from TLE lines.
pub fn create_satellite(line1: &str, line2: &str) -> Result<Satellite> {
    let elements = Elements::from_tle(None, line1.as_bytes(), line2.as_bytes())
        .map_err(|e| anyhow!("SGP4 TLE parse error: {e}"))?;
    let constants =
        Constants::from_elements(&elements).map_err(|e| anyhow!("SGP4 constants error: {e}"))?;
    let epoch = tle_epoch(line1)?;
    Ok(Satellite {
        elements,
        constants,
        epoch,
    })
}

/// Julian date from a UTC datetime.
pub fn julian_date(dt: &DateTime<Utc>) -> f64 {
    dt.timestamp_millis() as f64 / 86_400_000.0 + 2_440_587.5
}

/// Propagate satellite to datetime. Returns (position_ecef_m, velocity_ecef_ms).
pub fn propagate(sat: &Satellite, dt: DateTime<Utc>) -> Result<(Vector3<f64>, Vector3<f64>)> {
    let minutes = (dt - sat.epoch).num_milliseconds() as f64 / 60_000.0;
    let pred = sat
        .constants
        .propagate(MinutesSinceEpoch(minutes))
        .map_err(|e| anyhow!("SGP4 propagation error: {e}"))?;

    let r_teme = Vector3::new(pred.position[0], pred.position[1], pred.position[2]) * 1000.0;
    let v_teme = Vector3::new(pred.velocity[0], pred.velocity[1], pred.velocity[2]) * 1000.0;
    let jd = julian_date(&dt);

    Ok((teme_to_ecef(&r_teme, jd), teme_to_ecef(&v_teme, jd)))
}

/// Propagate satellite over a time range.
pub fn propagate_range(
    sat: &Satellite,
    t_start: DateTime<Utc>,
    t_end: DateTime<Utc>,
    step_s: f64,
) -> Result<(Vec<f64>, Vec<Vector3<f64>>, Vec<Vector3<f64>>)> {
    let duration_s = (t_end - t_start).num_milliseconds() as f64 / 1000.0;
    let n_steps = (duration_s / step_s) as usize + 1;

    let mut times = Vec::with_capacity(n_steps);
    let mut positions = Vec::with_capacity(n_steps);
    let mut velocities = Vec::with_capacity(n_steps);

    for i in 0..n_steps {
        let dt = t_start + Duration::milliseconds((i as f64 * step_s * 1000.0).round() as i64);
        let (r, v) = propagate(sat, dt)?;
        times.push(dt.timestamp_millis() as f64 / 1000.0);
        positions.push(r);
        velocities.push(v);
    }

    Ok((times, positions, velocities))
}

/// Greenwich Mean Sidereal Time [rad] from Julian Date.
pub fn gmst(jd_ut1: f64) -> f64 {
    let t = (jd_ut1 - 2_451_545.0) / 36_525.0;
    let gmst_sec = 67_310.548_41 + (876_600.0 * 3600.0 + 8_640_184.812_866) * t + 0.093_104 * t * t
        - 6.2e-6 * t * t * t;
    (gmst_sec.rem_euclid(86_400.0)) / 86_400.0 * 2.0 * std::f64::consts::PI
}

/// Rotate TEME vector to ECEF using GMST (simplified, no polar motion).
pub fn teme_to_ecef(vec_teme: &Vector3<f64>, jd_ut1: f64) -> Vector3<f64> {
    let theta = gmst(jd_ut1);
    let (sin_t, cos_t) = theta.sin_cos();
    Vector3::new(
        cos_t * vec_teme.x + sin_t * vec_teme.y,
        -sin_t * vec_teme.x + cos_t * vec_teme.y,
        vec_teme.z,
    )
}
