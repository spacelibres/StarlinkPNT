//! Troposphere models (Niell mapping, slant delay).
//!

/// Norwegian IGS/EUREF stations (name, lat, lon).
pub const NORWEGIAN_IGS_STATIONS: &[(&str, f64, f64)] = &[
    ("OSLS", 59.9209, 10.7862),
    ("TRDS", 63.3714, 10.1935),
    ("TROM", 69.6634, 18.9398),
    ("NYAL", 78.9298, 11.8654),
    ("HONS", 70.9773, 25.9649),
    ("VARS", 70.3364, 31.0311),
];

/// Niell (1996) dry/hydrostatic mapping function.
pub fn niell_dry_mapping(elevation_deg: f64, _lat_deg: f64, _doy: u32) -> f64 {
    let elev = elevation_deg.max(3.0).to_radians();
    let a = 1.2769934e-3;
    let b = 2.9153695e-3;
    let c = 62.610505e-3;
    let sin_e = elev.sin();
    (1.0 + a / (1.0 + b / (1.0 + c))) / (sin_e + a / (sin_e + b / (sin_e + c)))
}

/// Niell (1996) wet mapping function.
pub fn niell_wet_mapping(elevation_deg: f64) -> f64 {
    let elev = elevation_deg.max(3.0).to_radians();
    let a = 5.8021897e-4;
    let b = 1.4275268e-3;
    let c = 4.3472961e-2;
    let sin_e = elev.sin();
    (1.0 + a / (1.0 + b / (1.0 + c))) / (sin_e + a / (sin_e + b / (sin_e + c)))
}

/// Compute slant tropospheric delay from ZTD.
pub fn compute_slant_delay(
    ztd_m: f64,
    elevation_deg: f64,
    lat_deg: f64,
    doy: u32,
    zhd_fraction: f64,
) -> f64 {
    let zhd = ztd_m * zhd_fraction;
    let zwd = ztd_m * (1.0 - zhd_fraction);
    zhd * niell_dry_mapping(elevation_deg, lat_deg, doy) + zwd * niell_wet_mapping(elevation_deg)
}

/// Tropospheric delay is non-dispersive at microwave frequencies: GNSS ZTD
/// applies directly at Ku-band.
pub fn scale_ztd_gnss_to_ku(ztd_gnss_m: f64) -> f64 {
    ztd_gnss_m
}
