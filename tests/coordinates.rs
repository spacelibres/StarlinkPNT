use approx::assert_relative_eq;
use starlinkpnt::core::coordinates::{
    distance, ecef_to_enu, ecef_to_geodetic, elevation_azimuth, geodetic_to_ecef,
};

#[test]
fn geodetic_ecef_roundtrip() {
    let (lat, lon, alt) = (59.92, 10.79, 50.0);
    let ecef = geodetic_to_ecef(lat, lon, alt);
    let (lat2, lon2, alt2) = ecef_to_geodetic(ecef.x, ecef.y, ecef.z);
    assert_relative_eq!(lat2, lat, epsilon = 1e-9);
    assert_relative_eq!(lon2, lon, epsilon = 1e-9);
    assert_relative_eq!(alt2, alt, epsilon = 1e-3);
}

#[test]
fn enu_up_is_local_vertical() {
    let lat = 59.92;
    let lon = 10.79;
    let origin = geodetic_to_ecef(lat, lon, 0.0);
    let above = geodetic_to_ecef(lat, lon, 100.0);
    let enu = ecef_to_enu(&(above - origin), lat, lon);
    assert!(enu.z > 99.0 && enu.z < 101.0);
    assert!(enu.x.abs() < 1e-6);
    assert!(enu.y.abs() < 1e-6);
}

#[test]
fn elevation_azimuth_overhead() {
    let lat = 59.92;
    let lon = 10.79;
    let station = geodetic_to_ecef(lat, lon, 0.0);
    let sat = geodetic_to_ecef(lat, lon, 550_000.0);
    let (elev, _az) = elevation_azimuth(&station, &sat, lat, lon);
    assert!(elev > 89.9);
}

#[test]
fn distance_is_euclidean() {
    let a = nalgebra::Vector3::new(1.0, 2.0, 3.0);
    let b = nalgebra::Vector3::new(4.0, 6.0, 3.0);
    assert_relative_eq!(distance(&a, &b), 5.0);
}
