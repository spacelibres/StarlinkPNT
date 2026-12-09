//! Doppler prediction model for Starlink signals.
//!

use anyhow::Result;
use chrono::{DateTime, Duration, Utc};

use crate::core::{self, C};
use crate::orbit::propagator::{create_satellite, propagate};
use crate::core::coordinates::geodetic_to_ecef;

/// Result of a Doppler prediction over a pass.
pub struct DopplerPrediction {
    pub times: Vec<f64>,
    pub doppler_hz: Vec<f64>,
    pub range_m: Vec<f64>,
    pub range_rate_ms: Vec<f64>,
}

/// Predict Doppler shift for a Starlink satellite pass.
///
/// Returns times [unix s], Doppler [Hz] (negative = approaching),
/// range [m], and range-rate [m/s] (positive = receding).
pub fn predict_doppler(
    line1: &str,
    line2: &str,
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    t_start: Option<DateTime<Utc>>,
    duration_s: f64,
    step_s: f64,
    freq_hz: f64,
) -> Result<DopplerPrediction> {
    let t_start = t_start.unwrap_or_else(Utc::now);
    let sat = create_satellite(line1, line2)?;
    let station_ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m);

    let n_steps = (duration_s / step_s) as usize + 1;
    let mut out = DopplerPrediction {
        times: Vec::with_capacity(n_steps),
        doppler_hz: Vec::with_capacity(n_steps),
        range_m: Vec::with_capacity(n_steps),
        range_rate_ms: Vec::with_capacity(n_steps),
    };

    for i in 0..n_steps {
        let dt = t_start + Duration::milliseconds((i as f64 * step_s * 1000.0).round() as i64);
        let (pos_ecef, vel_ecef) = propagate(&sat, dt)?;

        let dx = pos_ecef - station_ecef;
        let r = dx.norm();
        let unit = dx / r;
        let range_rate = vel_ecef.dot(&unit);

        out.times.push(dt.timestamp_millis() as f64 / 1000.0);
        out.doppler_hz.push(-freq_hz * range_rate / C);
        out.range_m.push(r);
        out.range_rate_ms.push(range_rate);
    }

    Ok(out)
}

/// Convert observed Doppler shift to range rate [m/s].
pub fn doppler_to_range_rate(doppler_hz: f64, freq_hz: f64) -> f64 {
    -doppler_hz * C / freq_hz
}

/// Convert range rate [m/s] to Doppler shift [Hz].
pub fn range_rate_to_doppler(range_rate_ms: f64, freq_hz: f64) -> f64 {
    -freq_hz * range_rate_ms / C
}

/// Maximum expected Doppler shift from Starlink at zenith pass [Hz].
pub fn max_doppler_starlink(freq_hz: f64) -> f64 {
    freq_hz * core::starlink_velocity_ms() / C
}
