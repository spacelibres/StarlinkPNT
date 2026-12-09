use approx::assert_relative_eq;

use starlinkpnt::gnss::ionosphere::{
    interpolate_tec, iono_delay_difference, iono_delay_m, obliquity_factor, parse_ionex_text,
    slant_iono_delay_m, typical_ku_iono_delay, IPP_HEIGHT_KM, K_IONO,
};

fn ionex_line(content: &str, label: &str) -> String {
    let mut s = content.to_string();
    while s.len() < 60 {
        s.push(' ');
    }
    s.push_str(label);
    s
}

fn synthetic_ionex() -> String {
    let mut lines = Vec::new();
    lines.push(ionex_line("     0", "EXPONENT"));
    lines.push(ionex_line("     2    -2     2", "LAT1 / LAT2 / DLAT"));
    lines.push(ionex_line("     0     4     2", "LON1 / LON2 / DLON"));
    lines.push(ionex_line("", "START OF TEC MAP"));
    lines.push(ionex_line(
        "  2026     1     1     0     0     0",
        "EPOCH OF CURRENT MAP",
    ));
    for (lat, row) in [
        (2.0, [10, 20, 30]),
        (0.0, [40, 50, 60]),
        (-2.0, [70, 80, 90]),
    ] {
        lines.push(ionex_line(&format!("{lat:6.1}"), "LAT/LON1/LON2/DLON/H"));
        lines.push(format!("{} {} {}", row[0], row[1], row[2]));
    }
    lines.push(ionex_line("", "END OF TEC MAP"));
    lines.join("\n")
}

#[test]
fn delay_positive() {
    assert!(iono_delay_m(20.0, 1575.42e6) > 0.0);
}

#[test]
fn l1_reference_delay() {
    let d = iono_delay_m(20.0, 1575.42e6);
    assert_relative_eq!(d, 3.25, epsilon = 0.05);
}

#[test]
fn ku_delay_much_smaller_than_l1() {
    let l1 = iono_delay_m(20.0, 1575.42e6);
    let ku = iono_delay_m(20.0, 11.325e9);
    assert!(ku < l1 / 40.0);
}

#[test]
fn obliquity_zenith_is_one() {
    assert_relative_eq!(
        obliquity_factor(90.0, IPP_HEIGHT_KM, 6371.0),
        1.0,
        epsilon = 1e-9
    );
}

#[test]
fn obliquity_at_least_one() {
    assert!(obliquity_factor(20.0, IPP_HEIGHT_KM, 6371.0) >= 1.0);
}

#[test]
fn obliquity_grows_at_low_elevation() {
    assert!(
        obliquity_factor(10.0, IPP_HEIGHT_KM, 6371.0)
            > obliquity_factor(60.0, IPP_HEIGHT_KM, 6371.0)
    );
}

#[test]
fn slant_exceeds_vertical() {
    assert!(slant_iono_delay_m(20.0, 20.0, 1.57542e9) > iono_delay_m(20.0, 1.57542e9));
}

#[test]
fn delay_difference_positive() {
    assert!(iono_delay_difference(20.0, 30.0, 1.57542e9, 11.325e9) > 0.0);
}

#[test]
fn typical_ku_array() {
    let a = typical_ku_iono_delay(20.0, 30.0, 11.325e9);
    assert_eq!(a.len(), 6);
    assert!(a[2] >= 1.0);
    assert!(a[5] > 0.0);
}

#[test]
fn k_iono_constant() {
    assert_eq!(K_IONO, 40.3);
}

#[test]
fn parse_empty_ionex() {
    let p = parse_ionex_text("");
    assert_eq!(p.maps.len(), 0);
}

#[test]
fn parse_synthetic_grid_dimensions() {
    let p = parse_ionex_text(&synthetic_ionex());
    assert_eq!(p.maps.len(), 1);
    assert_eq!(p.maps[0].n_lat, 3);
    assert_eq!(p.maps[0].n_lon, 3);
}

#[test]
fn parse_synthetic_tec_values() {
    let p = parse_ionex_text(&synthetic_ionex());
    let m = &p.maps[0];
    assert_eq!(
        m.tec,
        vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
    );
    assert_eq!(m.lat_grid, vec![2.0, 0.0, -2.0]);
    assert_eq!(m.lon_grid, vec![0.0, 2.0, 4.0]);
}

#[test]
fn interpolate_tec_center_value() {
    let p = parse_ionex_text(&synthetic_ionex());
    let t = p.maps[0].epoch_unix;
    let tec = interpolate_tec(&p, 1.0, 1.0, t);
    assert_relative_eq!(tec, 30.0, epsilon = 1e-6);
}

#[test]
fn interpolate_tec_before_epoch_uses_first_map() {
    let p = parse_ionex_text(&synthetic_ionex());
    let tec = interpolate_tec(&p, 1.0, 1.0, 0.0);
    assert_relative_eq!(tec, 30.0, epsilon = 1e-6);
}

#[test]
fn interpolate_tec_clamps_out_of_grid() {
    let p = parse_ionex_text(&synthetic_ionex());
    let t = p.maps[0].epoch_unix;
    let tec = interpolate_tec(&p, 89.0, 179.0, t);
    assert!(tec.is_finite() && tec >= 0.0);
}
