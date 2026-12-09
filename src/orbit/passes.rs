//! Starlink pass prediction: find visible satellites above minimum elevation.
//!
//!
//! The `*_from_entries` variants are pure (no filesystem/network) so they can
//! be used from WASM with TLE text supplied by the browser.

use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use nalgebra::Vector3;
use std::path::Path;

use crate::core::coordinates::{elevation_azimuth, geodetic_to_ecef};
use crate::orbit::propagator::{create_satellite, propagate};
use crate::orbit::tle::{extract_norad_id, get_latest_tle, parse_tle_file};

/// A single satellite pass over a station.
#[derive(Debug, Clone)]
pub struct SatellitePass {
    pub norad_id: i32,
    pub name: String,
    pub rise_time: DateTime<Utc>,
    pub peak_time: DateTime<Utc>,
    pub set_time: DateTime<Utc>,
    pub peak_elevation_deg: f64,
    pub peak_azimuth_deg: f64,
    pub duration_s: f64,
}

/// Satellite currently visible from a station.
#[derive(Debug, Clone)]
pub struct VisibleSatellite {
    pub norad_id: i32,
    pub name: String,
    pub elevation_deg: f64,
    pub azimuth_deg: f64,
    pub range_m: f64,
    pub range_rate_ms: f64,
    pub position_ecef: Vector3<f64>,
    pub velocity_ecef: Vector3<f64>,
}

fn resolve_tle_path(tle_path: Option<&Path>) -> Result<std::path::PathBuf> {
    if let Some(p) = tle_path {
        return Ok(p.to_path_buf());
    }
    get_latest_tle(None)
        .ok_or_else(|| anyhow::anyhow!("No TLE file found. Run 'starlinkpnt fetch-tle' first."))
}

/// Find all satellites visible from a station at a given time (pure).
pub fn find_visible_satellites_from_entries(
    entries: &[(String, String, String)],
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    dt: DateTime<Utc>,
    min_elevation_deg: f64,
) -> Vec<VisibleSatellite> {
    let station_ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m);
    let mut visible = Vec::new();

    for (name, line1, line2) in entries {
        let sat = match create_satellite(line1, line2) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let (pos_ecef, vel_ecef) = match propagate(&sat, dt) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let (elev, azim) = elevation_azimuth(&station_ecef, &pos_ecef, lat_deg, lon_deg);
        if elev >= min_elevation_deg {
            let dx = pos_ecef - station_ecef;
            let range_m = dx.norm();
            let unit = dx / range_m;
            let range_rate = vel_ecef.dot(&unit);

            visible.push(VisibleSatellite {
                norad_id: extract_norad_id(line1).unwrap_or(-1),
                name: name.clone(),
                elevation_deg: elev,
                azimuth_deg: azim,
                range_m,
                range_rate_ms: range_rate,
                position_ecef: pos_ecef,
                velocity_ecef: vel_ecef,
            });
        }
    }

    visible.sort_by(|a, b| b.elevation_deg.partial_cmp(&a.elevation_deg).unwrap());
    visible
}

/// Find all Starlink satellites visible from a station at a given time.
pub fn find_visible_satellites(
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    dt: Option<DateTime<Utc>>,
    min_elevation_deg: f64,
    tle_path: Option<&Path>,
) -> Result<Vec<VisibleSatellite>> {
    let dt = dt.unwrap_or_else(Utc::now);
    let path = resolve_tle_path(tle_path)?;
    let entries = parse_tle_file(&path)?;
    Ok(find_visible_satellites_from_entries(
        &entries,
        lat_deg,
        lon_deg,
        alt_m,
        dt,
        min_elevation_deg,
    ))
}

/// Predict passes over a station for a time window (pure).
pub fn predict_passes_from_entries(
    entries: &[(String, String, String)],
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    t_start: DateTime<Utc>,
    hours: f64,
    min_elevation_deg: f64,
    step_s: f64,
) -> Vec<SatellitePass> {
    let station_ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m);
    let t_end = t_start + Duration::milliseconds((hours * 3600.0 * 1000.0).round() as i64);

    let total_s = (t_end - t_start).num_milliseconds() as f64 / 1000.0;
    let n_steps = (total_s / step_s) as usize + 1;
    let mut passes = Vec::new();

    for (name, line1, line2) in entries {
        let sat = match create_satellite(line1, line2) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let norad_id = extract_norad_id(line1).unwrap_or(-1);

        let mut was_visible = false;
        let mut rise_time: Option<DateTime<Utc>> = None;
        let mut peak_elev = 0.0f64;
        let mut peak_azim = 0.0f64;
        let mut peak_time = t_start;

        for i in 0..n_steps {
            let dt = t_start + Duration::milliseconds((i as f64 * step_s * 1000.0).round() as i64);
            let (pos_ecef, _) = match propagate(&sat, dt) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let (elev, azim) = elevation_azimuth(&station_ecef, &pos_ecef, lat_deg, lon_deg);

            if elev >= min_elevation_deg {
                if !was_visible {
                    rise_time = Some(dt);
                    peak_elev = elev;
                    peak_azim = azim;
                    peak_time = dt;
                    was_visible = true;
                } else if elev > peak_elev {
                    peak_elev = elev;
                    peak_azim = azim;
                    peak_time = dt;
                }
            } else if was_visible {
                if let Some(rise) = rise_time {
                    let set_time = dt;
                    let duration = (set_time - rise).num_milliseconds() as f64 / 1000.0;
                    if peak_elev >= min_elevation_deg {
                        passes.push(SatellitePass {
                            norad_id,
                            name: name.clone(),
                            rise_time: rise,
                            peak_time,
                            set_time,
                            peak_elevation_deg: peak_elev,
                            peak_azimuth_deg: peak_azim,
                            duration_s: duration,
                        });
                    }
                }
                was_visible = false;
                rise_time = None;
                peak_elev = 0.0;
            }
        }
    }

    passes.sort_by(|a, b| a.rise_time.cmp(&b.rise_time));
    passes
}

/// Predict satellite passes over a station for a time window.
pub fn predict_passes(
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    t_start: Option<DateTime<Utc>>,
    hours: f64,
    min_elevation_deg: f64,
    step_s: f64,
    tle_path: Option<&Path>,
) -> Result<Vec<SatellitePass>> {
    let t_start = t_start.unwrap_or_else(Utc::now);
    let path = resolve_tle_path(tle_path)?;
    let entries = parse_tle_file(&path)?;
    Ok(predict_passes_from_entries(
        &entries,
        lat_deg,
        lon_deg,
        alt_m,
        t_start,
        hours,
        min_elevation_deg,
        step_s,
    ))
}
