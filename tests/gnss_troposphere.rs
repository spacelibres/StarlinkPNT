use approx::assert_relative_eq;

use starlinkpnt::gnss::troposphere::{
    compute_slant_delay, niell_dry_mapping, niell_wet_mapping, scale_ztd_gnss_to_ku,
    NORWEGIAN_IGS_STATIONS,
};

#[test]
fn dry_mapping_zenith_is_one() {
    assert_relative_eq!(niell_dry_mapping(90.0, 59.9, 70), 1.0, epsilon = 1e-9);
}

#[test]
fn wet_mapping_zenith_is_one() {
    assert_relative_eq!(niell_wet_mapping(90.0), 1.0, epsilon = 1e-9);
}

#[test]
fn dry_mapping_grows_at_low_elevation() {
    assert!(niell_dry_mapping(10.0, 59.9, 70) > niell_dry_mapping(60.0, 59.9, 70));
}

#[test]
fn wet_mapping_grows_at_low_elevation() {
    assert!(niell_wet_mapping(10.0) > niell_wet_mapping(60.0));
}

#[test]
fn mapping_finite_at_horizon() {
    assert!(niell_dry_mapping(0.0, 59.9, 70).is_finite());
    assert!(niell_wet_mapping(0.0).is_finite());
}

#[test]
fn slant_zenith_equals_ztd() {
    let d = compute_slant_delay(2.4, 90.0, 59.9, 70, 0.9);
    assert_relative_eq!(d, 2.4, epsilon = 1e-9);
}

#[test]
fn slant_positive() {
    assert!(compute_slant_delay(2.4, 30.0, 59.9, 70, 0.9) > 0.0);
}

#[test]
fn slant_exceeds_ztd_at_low_elevation() {
    let d = compute_slant_delay(2.4, 15.0, 59.9, 70, 0.9);
    assert!(d > 2.4);
}

#[test]
fn scale_gnss_to_ku_is_identity() {
    assert_eq!(scale_ztd_gnss_to_ku(2.4), 2.4);
}

#[test]
fn station_list_has_oslo() {
    assert!(NORWEGIAN_IGS_STATIONS.iter().any(|(n, _, _)| *n == "OSLS"));
}

#[test]
fn station_list_has_six_entries() {
    assert_eq!(NORWEGIAN_IGS_STATIONS.len(), 6);
}
