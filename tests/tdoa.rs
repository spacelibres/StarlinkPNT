use nalgebra::Vector3;
use num_complex::Complex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

use starlinkpnt::core::coordinates::{ecef_to_enu, geodetic_to_ecef};
use starlinkpnt::core::{C, EARTH_RADIUS_M, STARLINK_ALTITUDE_M};
use starlinkpnt::tdoa::correlator::cross_correlate_tdoa;
use starlinkpnt::tdoa::solver::{solve_position_tdoa, solve_position_tdoa_with_sigma};

fn random_iq(n: usize, rng: &mut StdRng) -> Vec<Complex<f64>> {
    (0..n)
        .map(|_| {
            let re: f64 = rng.sample::<f64, _>(StandardNormal);
            let im: f64 = rng.sample::<f64, _>(StandardNormal);
            Complex::new(re, im)
        })
        .collect()
}

#[test]
fn zero_delay() {
    let mut rng = StdRng::seed_from_u64(42);
    let sig = random_iq(8192, &mut rng);
    let res = cross_correlate_tdoa(&sig, &sig, 1e6, None);
    assert!(res.tdoa_s.abs() < 1e-6);
    assert!(res.peak_snr > 5.0);
}

#[test]
fn known_delay_magnitude() {
    let mut rng = StdRng::seed_from_u64(42);
    let n = 16384;
    let sig = random_iq(n, &mut rng);
    let d = 50usize;
    let mut delayed = vec![Complex::new(0.0, 0.0); n];
    delayed[d..].copy_from_slice(&sig[..n - d]);

    let fs = 10e6;
    let res = cross_correlate_tdoa(&sig, &delayed, fs, None);
    let expected = d as f64 / fs;
    assert!((res.tdoa_s.abs() - expected).abs() < 2.0 / fs);
}

#[test]
fn solver_recovers_position_noise_free() {
    let rover = geodetic_to_ecef(59.92, 10.79, 50.0);
    let reference = geodetic_to_ecef(59.90, 10.75, 40.0);
    let mut rng = StdRng::seed_from_u64(7);
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;

    let mut sats = Vec::new();
    for _ in 0..12 {
        let theta: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);
        let phi: f64 = rng.gen_range(-0.3..0.3) + 59.92f64.to_radians();
        sats.push(Vector3::new(
            r_orbit * phi.cos() * theta.cos(),
            r_orbit * phi.cos() * theta.sin(),
            r_orbit * phi.sin(),
        ));
    }

    let tdoa: Vec<f64> = sats
        .iter()
        .map(|s| ((s - rover).norm() - (s - reference).norm()) / C)
        .collect();

    let sol = solve_position_tdoa(&sats, &reference, &tdoa, Some(&reference), None).unwrap();
    assert!((sol.position_ecef - rover).norm() < 1.0);
    assert!(sol.converged);
    // trace(H) equals the number of estimated parameters for weighted LSQ.
    let trace: f64 = sol.leverage.iter().sum();
    assert!((trace - 4.0).abs() < 1e-6, "leverage trace {trace}");
    assert!(sol.leverage.iter().all(|&h| (0.0..1.0).contains(&h)));
}

#[test]
fn leverage_grows_with_fewer_satellites() {
    let reference = geodetic_to_ecef(59.90, 10.75, 40.0);
    let mut rng = StdRng::seed_from_u64(7);
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;
    let mut sats = Vec::new();
    for _ in 0..12 {
        let theta: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);
        let phi: f64 = rng.gen_range(-0.3..0.3) + 59.92f64.to_radians();
        sats.push(Vector3::new(
            r_orbit * phi.cos() * theta.cos(),
            r_orbit * phi.cos() * theta.sin(),
            r_orbit * phi.sin(),
        ));
    }
    let tdoa: Vec<f64> = sats
        .iter()
        .map(|s| ((s - reference).norm() - (s - reference).norm()) / C)
        .collect();
    let many = solve_position_tdoa(&sats, &reference, &tdoa, Some(&reference), None).unwrap();
    let few =
        solve_position_tdoa(&sats[..5], &reference, &tdoa[..5], Some(&reference), None).unwrap();
    // Same information spread over fewer measurements: each one matters more,
    // so its residual is shrunk further (mean leverage = parameters / n).
    assert!((few.leverage.iter().sum::<f64>() - 4.0).abs() < 1e-6);
    assert!((many.leverage.iter().sum::<f64>() - 4.0).abs() < 1e-6);
    assert!(
        few.leverage.iter().sum::<f64>() / 5.0 > many.leverage.iter().sum::<f64>() / 12.0 * 2.0
    );
}

#[test]
fn clock_bias_is_recovered() {
    let rover = geodetic_to_ecef(59.92, 10.79, 50.0);
    let reference = geodetic_to_ecef(59.90, 10.75, 40.0);
    let mut rng = StdRng::seed_from_u64(7);
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;
    let mut sats = Vec::new();
    for _ in 0..12 {
        let theta: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);
        let phi: f64 = rng.gen_range(-0.3..0.3) + 59.92f64.to_radians();
        sats.push(Vector3::new(
            r_orbit * phi.cos() * theta.cos(),
            r_orbit * phi.cos() * theta.sin(),
            r_orbit * phi.sin(),
        ));
    }
    let clock = 1.5e-6_f64;
    let tdoa: Vec<f64> = sats
        .iter()
        .map(|s| ((s - rover).norm() - (s - reference).norm()) / C + clock)
        .collect();
    let sol = solve_position_tdoa(&sats, &reference, &tdoa, Some(&reference), None).unwrap();
    assert!((sol.position_ecef - rover).norm() < 1.0);
    assert!((sol.clock_bias_s - clock).abs() < 1e-9);
}

#[test]
fn doppler_compensation_restores_the_peak() {
    use starlinkpnt::signal::iq_simulator::{simulate_two_station_iq, OfdmConfig};
    use starlinkpnt::tdoa::correlator::compensate_doppler_difference;

    let config = OfdmConfig {
        sample_rate: 5.6e6,
        ..Default::default()
    };
    let (iq_a, iq_b, true_tdoa) = simulate_two_station_iq(
        &config,
        4e-4,
        600e3,
        600e3 + 900.0,
        50e3,
        50e3 - 20e3,
        20.0,
        20.0,
        3,
    );
    let plain = cross_correlate_tdoa(&iq_a, &iq_b, config.sample_rate, None);
    let comp = compensate_doppler_difference(&iq_a, &iq_b, config.sample_rate, true_tdoa, 30e3);
    let fixed = cross_correlate_tdoa(&iq_a, &comp.iq_b, config.sample_rate, None);

    // FFT resolution is fs / nfft (about 1.4 kHz for this short capture).
    assert!(
        (comp.delta_hz - 20e3).abs() < 1.5e3,
        "delta {}",
        comp.delta_hz
    );
    assert!((fixed.tdoa_s - true_tdoa).abs() < 1.0 / config.sample_rate);
    assert!(fixed.peak_snr > plain.peak_snr + 3.0);
}

#[test]
fn windowed_search_rejects_ambiguity_outside_window() {
    let mut rng = StdRng::seed_from_u64(42);
    let n = 16384;
    let sig = random_iq(n, &mut rng);
    let d = 50usize;
    let mut delayed = vec![Complex::new(0.0, 0.0); n];
    delayed[d..].copy_from_slice(&sig[..n - d]);
    let fs = 10e6;
    let truth = d as f64 / fs;

    use starlinkpnt::tdoa::correlator::cross_correlate_tdoa_in_window;
    let hit = cross_correlate_tdoa_in_window(&sig, &delayed, fs, truth, 2.0 / fs);
    assert!((hit.tdoa_s - truth).abs() < 1.0 / fs);

    // A prediction far from the truth pins the answer inside the window.
    let miss = cross_correlate_tdoa_in_window(&sig, &delayed, fs, truth + 40.0 / fs, 2.0 / fs);
    assert!((miss.tdoa_s - truth).abs() > 30.0 / fs);
}

#[test]
fn weighted_covariance_matches_empirical_error() {
    // Fixed, well-conditioned geometry.
    let rover = geodetic_to_ecef(59.92, 10.79, 50.0);
    let reference = geodetic_to_ecef(59.90, 10.75, 40.0);
    let mut rng = StdRng::seed_from_u64(7);
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;
    let mut sats = Vec::new();
    for _ in 0..10 {
        let theta: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);
        let phi: f64 = rng.gen_range(-0.3..0.3) + 59.92f64.to_radians();
        sats.push(Vector3::new(
            r_orbit * phi.cos() * theta.cos(),
            r_orbit * phi.cos() * theta.sin(),
            r_orbit * phi.sin(),
        ));
    }
    let tdoa_true: Vec<f64> = sats
        .iter()
        .map(|s| ((s - rover).norm() - (s - reference).norm()) / C)
        .collect();

    let sigma_m = 5.0_f64;
    let sigma_s = sigma_m / C;
    let trials = 400;
    let mut err_h_sq = 0.0;
    let mut pred_h_sq = 0.0;
    let mut err_v_sq = 0.0;
    let mut pred_v_sq = 0.0;
    let mut used = 0;

    for _ in 0..trials {
        let measured: Vec<f64> = tdoa_true
            .iter()
            .map(|t| t + rng.sample::<f64, _>(StandardNormal) * sigma_s)
            .collect();
        let sigmas = vec![sigma_m; sats.len()];
        let sol =
            solve_position_tdoa_with_sigma(&sats, &reference, &measured, Some(&reference), &sigmas)
                .unwrap();
        if !sol.sigma_h_m.is_finite() {
            continue;
        }
        let enu = ecef_to_enu(&(sol.position_ecef - rover), 59.92, 10.79);
        let eh = (enu.x * enu.x + enu.y * enu.y).sqrt();
        let ev = enu.z.abs();
        err_h_sq += eh * eh;
        pred_h_sq += sol.sigma_h_m * sol.sigma_h_m;
        err_v_sq += ev * ev;
        pred_v_sq += sol.sigma_v_m * sol.sigma_v_m;
        used += 1;
    }

    let act_h = (err_h_sq / used as f64).sqrt();
    let pred_h = (pred_h_sq / used as f64).sqrt();
    let act_v = (err_v_sq / used as f64).sqrt();
    let pred_v = (pred_v_sq / used as f64).sqrt();

    let ratio_h = act_h / pred_h;
    let ratio_v = act_v / pred_v;
    assert!(
        ratio_h > 0.6 && ratio_h < 1.5,
        "horizontal calibration off: actual {act_h:.2} m vs predicted {pred_h:.2} m (ratio {ratio_h:.2})"
    );
    assert!(
        ratio_v > 0.5 && ratio_v < 1.8,
        "vertical calibration off: actual {act_v:.2} m vs predicted {pred_v:.2} m (ratio {ratio_v:.2})"
    );
}
