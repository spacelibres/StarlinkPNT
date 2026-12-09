//! Coordinate transformations: geodetic <-> ECEF <-> ENU.
//!

use nalgebra::{Matrix3, Vector3};

// WGS84 parameters
pub const WGS84_A: f64 = 6_378_137.0; // Semi-major axis [m]
pub const WGS84_F: f64 = 1.0 / 298.257223563; // Flattening
pub const WGS84_E2: f64 = 2.0 * WGS84_F - WGS84_F * WGS84_F; // First eccentricity squared

/// Convert geodetic (WGS84) to ECEF coordinates. Returns [X, Y, Z] in meters.
pub fn geodetic_to_ecef(lat_deg: f64, lon_deg: f64, alt_m: f64) -> Vector3<f64> {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();

    let n = WGS84_A / (1.0 - WGS84_E2 * sin_lat * sin_lat).sqrt();

    Vector3::new(
        (n + alt_m) * cos_lat * cos_lon,
        (n + alt_m) * cos_lat * sin_lon,
        (n * (1.0 - WGS84_E2) + alt_m) * sin_lat,
    )
}

/// Convert ECEF to geodetic (WGS84). Returns (lat_deg, lon_deg, alt_m).
pub fn ecef_to_geodetic(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    let lon = y.atan2(x);
    let p = (x * x + y * y).sqrt();

    // Iterative solution (Bowring)
    let mut lat = z.atan2(p * (1.0 - WGS84_E2));
    for _ in 0..10 {
        let sin_lat = lat.sin();
        let n = WGS84_A / (1.0 - WGS84_E2 * sin_lat * sin_lat).sqrt();
        let lat_new = (z + WGS84_E2 * n * sin_lat).atan2(p);
        if (lat_new - lat).abs() < 1e-12 {
            lat = lat_new;
            break;
        }
        lat = lat_new;
    }

    let sin_lat = lat.sin();
    let cos_lat = lat.cos();
    let n = WGS84_A / (1.0 - WGS84_E2 * sin_lat * sin_lat).sqrt();
    let alt = if cos_lat.abs() > 1e-10 {
        p / cos_lat - n
    } else {
        z.abs() - n * (1.0 - WGS84_E2)
    };

    (lat.to_degrees(), lon.to_degrees(), alt)
}

/// Rotation matrix from ECEF to ENU at a geodetic latitude/longitude.
pub fn enu_rotation(ref_lat_deg: f64, ref_lon_deg: f64) -> Matrix3<f64> {
    let lat = ref_lat_deg.to_radians();
    let lon = ref_lon_deg.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();

    Matrix3::new(
        -sin_lon,
        cos_lon,
        0.0,
        -sin_lat * cos_lon,
        -sin_lat * sin_lon,
        cos_lat,
        cos_lat * cos_lon,
        cos_lat * sin_lon,
        sin_lat,
    )
}

/// Convert ECEF difference vector to ENU at reference point.
pub fn ecef_to_enu(dx: &Vector3<f64>, ref_lat_deg: f64, ref_lon_deg: f64) -> Vector3<f64> {
    enu_rotation(ref_lat_deg, ref_lon_deg) * dx
}

/// Compute elevation and azimuth [deg] from station to satellite.
pub fn elevation_azimuth(
    station_ecef: &Vector3<f64>,
    sat_ecef: &Vector3<f64>,
    station_lat_deg: f64,
    station_lon_deg: f64,
) -> (f64, f64) {
    let dx = sat_ecef - station_ecef;
    let enu = ecef_to_enu(&dx, station_lat_deg, station_lon_deg);
    let (e, n, u) = (enu.x, enu.y, enu.z);

    let horizontal = (e * e + n * n).sqrt();
    let elevation = u.atan2(horizontal).to_degrees();
    let azimuth = e.atan2(n).to_degrees().rem_euclid(360.0);

    (elevation, azimuth)
}

/// Euclidean distance between two 3D points.
pub fn distance(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    (a - b).norm()
}

/// Next power of two >= n.
pub fn next_power_of_two(n: usize) -> usize {
    n.next_power_of_two()
}
