//! Ionosphere model and IONEX TEC maps.
//!

use chrono::{NaiveDate, TimeZone, Utc};

pub const K_IONO: f64 = 40.3; // m^3/s^2
pub const IPP_HEIGHT_KM: f64 = 450.0;

#[derive(Debug, Clone, Default)]
pub struct IonexMap {
    pub epoch_unix: f64,
    pub lat_grid: Vec<f64>,
    pub lon_grid: Vec<f64>,
    /// Row-major [n_lat * n_lon] vertical TEC [TECU].
    pub tec: Vec<f64>,
    pub n_lat: usize,
    pub n_lon: usize,
}

#[derive(Debug, Clone)]
pub struct IonexProduct {
    pub maps: Vec<IonexMap>,
    pub interval_s: f64,
    pub exponent: i32,
}

impl Default for IonexProduct {
    fn default() -> Self {
        Self {
            maps: Vec::new(),
            interval_s: 7200.0,
            exponent: -1,
        }
    }
}

fn epoch_unix(year: i32, month: u32, day: u32, hour: u32, min: u32, sec: u32) -> f64 {
    let date =
        NaiveDate::from_ymd_opt(year, month, day).and_then(|d| d.and_hms_opt(hour, min, sec));
    match date {
        Some(dt) => Utc.from_utc_datetime(&dt).timestamp_millis() as f64 / 1000.0,
        None => 0.0,
    }
}

/// Parse an IONEX file (TEC maps).
pub fn parse_ionex_text(text: &str) -> IonexProduct {
    let mut product = IonexProduct::default();
    let mut lat_start: f64 = 0.0;
    let mut lat_end: f64 = 0.0;
    let mut lat_step: f64 = 0.0;
    let mut lon_start: f64 = 0.0;
    let mut lon_end: f64 = 0.0;
    let mut lon_step: f64 = 0.0;

    let mut in_tec = false;
    let mut rows: Vec<Vec<i32>> = Vec::new();
    let mut row_lats: Vec<f64> = Vec::new();
    let mut current_epoch: Option<f64> = None;

    for line in text.lines() {
        let label = if line.len() > 60 {
            line[60..].trim()
        } else {
            ""
        };

        if label == "EXPONENT" {
            product.exponent = line[..60.min(line.len())].trim().parse().unwrap_or(-1);
        } else if label == "INTERVAL" {
            product.interval_s = line[..60.min(line.len())].trim().parse().unwrap_or(7200.0);
        } else if label.contains("LAT1 / LAT2 / DLAT") {
            let parts: Vec<f64> = line
                .split_whitespace()
                .filter_map(|t| t.parse::<f64>().ok())
                .collect();
            if parts.len() >= 3 {
                lat_start = parts[0];
                lat_end = parts[1];
                lat_step = parts[2];
            }
        } else if label.contains("LON1 / LON2 / DLON") {
            let parts: Vec<f64> = line
                .split_whitespace()
                .filter_map(|t| t.parse::<f64>().ok())
                .collect();
            if parts.len() >= 3 {
                lon_start = parts[0];
                lon_end = parts[1];
                lon_step = parts[2];
            }
        } else if label == "START OF TEC MAP" {
            in_tec = true;
            rows.clear();
            row_lats.clear();
            current_epoch = None;
        } else if in_tec && label == "EPOCH OF CURRENT MAP" {
            let parts: Vec<i32> = line
                .split_whitespace()
                .filter_map(|t| t.parse::<i32>().ok())
                .collect();
            if parts.len() >= 6 {
                current_epoch = Some(epoch_unix(
                    parts[0],
                    parts[1] as u32,
                    parts[2] as u32,
                    parts[3] as u32,
                    parts[4] as u32,
                    parts[5] as u32,
                ));
            }
        } else if in_tec && label.contains("LAT/LON1/LON2/DLON/H") {
            let lat = line
                .split_whitespace()
                .next()
                .and_then(|t| t.parse::<f64>().ok());
            if let Some(lat) = lat {
                row_lats.push(lat);
                rows.push(Vec::new());
            }
        } else if in_tec && label == "END OF TEC MAP" {
            if let Some(epoch) = current_epoch {
                let n_lat = row_lats.len();
                let n_lon = if lon_step.abs() > 1e-9 {
                    (((lon_end - lon_start) / lon_step).round() as usize) + 1
                } else {
                    rows.first().map(|r| r.len()).unwrap_or(0)
                };
                if n_lat > 0 && n_lon > 0 {
                    let mut tec = Vec::with_capacity(n_lat * n_lon);
                    for row in &rows {
                        for k in 0..n_lon {
                            let v = row.get(k).copied().unwrap_or(0);
                            tec.push(v as f64 * 10f64.powi(product.exponent));
                        }
                    }
                    let lon_grid: Vec<f64> = (0..n_lon)
                        .map(|i| lon_start + i as f64 * lon_step)
                        .collect();
                    product.maps.push(IonexMap {
                        epoch_unix: epoch,
                        lat_grid: row_lats.clone(),
                        lon_grid,
                        tec,
                        n_lat,
                        n_lon,
                    });
                }
            }
            in_tec = false;
            rows.clear();
            row_lats.clear();
        } else if in_tec && current_epoch.is_some() && !rows.is_empty() && label.is_empty() {
            let vals: Vec<i32> = line
                .split_whitespace()
                .filter_map(|t| t.parse::<i32>().ok())
                .collect();
            if !vals.is_empty() {
                rows.last_mut().unwrap().extend(vals);
            }
        }
    }

    let _ = (lat_start, lat_end, lat_step);
    product
}

fn spatial_interp(map: &IonexMap, lat_deg: f64, lon_deg: f64) -> f64 {
    if map.n_lat == 0 || map.n_lon == 0 || map.tec.len() < map.n_lat * map.n_lon {
        return 0.0;
    }

    let lat = lat_deg.clamp(
        map.lat_grid.iter().cloned().fold(f64::INFINITY, f64::min),
        map.lat_grid
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max),
    );
    let lon = lon_deg.clamp(
        map.lon_grid.iter().cloned().fold(f64::INFINITY, f64::min),
        map.lon_grid
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max),
    );

    // Find bracketing latitude band (grid may be decreasing).
    let mut ilat = 0usize;
    let mut found = false;
    for i in 0..map.n_lat.saturating_sub(1) {
        let a = map.lat_grid[i];
        let b = map.lat_grid[i + 1];
        if (lat <= a && lat >= b) || (lat >= a && lat <= b) {
            ilat = i;
            found = true;
            break;
        }
    }
    if !found {
        ilat = map.n_lat.saturating_sub(2);
    }

    let mut ilon = 0usize;
    let mut found_lon = false;
    for i in 0..map.n_lon.saturating_sub(1) {
        if lon >= map.lon_grid[i] && lon <= map.lon_grid[i + 1] {
            ilon = i;
            found_lon = true;
            break;
        }
    }
    if !found_lon {
        ilon = map.n_lon.saturating_sub(2);
    }

    let lat0 = map.lat_grid[ilat];
    let lat1 = map.lat_grid[ilat + 1];
    let lon0 = map.lon_grid[ilon];
    let lon1 = map.lon_grid[ilon + 1];
    let wlat = if (lat1 - lat0).abs() > 1e-12 {
        (lat - lat0) / (lat1 - lat0)
    } else {
        0.5
    };
    let wlon = if (lon1 - lon0).abs() > 1e-12 {
        (lon - lon0) / (lon1 - lon0)
    } else {
        0.5
    };

    let idx = |i: usize, j: usize| i * map.n_lon + j;
    let t00 = map.tec[idx(ilat, ilon)];
    let t01 = map.tec[idx(ilat, ilon + 1)];
    let t10 = map.tec[idx(ilat + 1, ilon)];
    let t11 = map.tec[idx(ilat + 1, ilon + 1)];

    let tec = t00 * (1.0 - wlat) * (1.0 - wlon)
        + t01 * (1.0 - wlat) * wlon
        + t10 * wlat * (1.0 - wlon)
        + t11 * wlat * wlon;
    tec.max(0.0)
}

/// Interpolate vertical TEC at a position and time.
pub fn interpolate_tec(product: &IonexProduct, lat_deg: f64, lon_deg: f64, t_unix: f64) -> f64 {
    if product.maps.is_empty() {
        return 0.0;
    }
    let mut maps = product.maps.clone();
    maps.sort_by(|a, b| a.epoch_unix.partial_cmp(&b.epoch_unix).unwrap());

    if t_unix <= maps[0].epoch_unix {
        return spatial_interp(&maps[0], lat_deg, lon_deg);
    }
    if t_unix >= maps[maps.len() - 1].epoch_unix {
        return spatial_interp(&maps[maps.len() - 1], lat_deg, lon_deg);
    }

    for i in 0..maps.len() - 1 {
        let t0 = maps[i].epoch_unix;
        let t1 = maps[i + 1].epoch_unix;
        if t_unix >= t0 && t_unix <= t1 {
            let w = if (t1 - t0).abs() > 1e-9 {
                (t_unix - t0) / (t1 - t0)
            } else {
                0.5
            };
            let tec0 = spatial_interp(&maps[i], lat_deg, lon_deg);
            let tec1 = spatial_interp(&maps[i + 1], lat_deg, lon_deg);
            return tec0 * (1.0 - w) + tec1 * w;
        }
    }
    0.0
}

/// Ionospheric delay from vertical TEC: delay = 40.3 * VTEC / f^2 [m].
pub fn iono_delay_m(tec_tecu: f64, freq_hz: f64) -> f64 {
    K_IONO * tec_tecu * 1e16 / (freq_hz * freq_hz)
}

/// Ionospheric obliquity (mapping) factor.
pub fn obliquity_factor(elevation_deg: f64, ipp_height_km: f64, earth_radius_km: f64) -> f64 {
    let elev = elevation_deg.to_radians();
    let sin_zp = earth_radius_km * elev.cos() / (earth_radius_km + ipp_height_km);
    let sin_zp = sin_zp.min(0.9999);
    1.0 / (1.0 - sin_zp * sin_zp).sqrt()
}

/// Slant ionospheric delay.
pub fn slant_iono_delay_m(tec_tecu: f64, elevation_deg: f64, freq_hz: f64) -> f64 {
    iono_delay_m(tec_tecu, freq_hz) * obliquity_factor(elevation_deg, IPP_HEIGHT_KM, 6371.0)
}

/// Delay difference between two frequencies.
pub fn iono_delay_difference(
    tec_tecu: f64,
    elevation_deg: f64,
    freq1_hz: f64,
    freq2_hz: f64,
) -> f64 {
    slant_iono_delay_m(tec_tecu, elevation_deg, freq1_hz)
        - slant_iono_delay_m(tec_tecu, elevation_deg, freq2_hz)
}

/// Reference delays at L1 and Ku-band.
pub fn typical_ku_iono_delay(tec_tecu: f64, elevation_deg: f64, ku_freq_hz: f64) -> [f64; 6] {
    let l1 = 1575.42e6;
    let m = obliquity_factor(elevation_deg, IPP_HEIGHT_KM, 6371.0);
    let vtec_l1 = iono_delay_m(tec_tecu, l1);
    let vtec_ku = iono_delay_m(tec_tecu, ku_freq_hz);
    [
        tec_tecu,
        elevation_deg,
        m,
        vtec_l1,
        vtec_l1 * m,
        vtec_ku * m,
    ]
}
