use num_complex::Complex;

use starlinkpnt::signal::quality::{
    compute_evm, compute_iq_stats, compute_spectral_quality, quality_report, IqStats,
};

const FS: f64 = 2.4e6;

fn tone(freq: f64, n: usize, amp: f64) -> Vec<Complex<f64>> {
    (0..n)
        .map(|i| {
            let ph = 2.0 * std::f64::consts::PI * freq * (i as f64 / FS);
            Complex::new(amp * ph.cos(), amp * ph.sin())
        })
        .collect()
}

fn noise(n: usize, power: f64, seed: u64) -> Vec<Complex<f64>> {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(seed);
    let sigma = (power / 2.0).sqrt();
    (0..n)
        .map(|_| {
            let re: f64 = rng.gen_range(-1.0..1.0);
            let im: f64 = rng.gen_range(-1.0..1.0);
            Complex::new(re * sigma * 1.7, im * sigma * 1.7)
        })
        .collect()
}

fn add(a: &[Complex<f64>], b: &[Complex<f64>]) -> Vec<Complex<f64>> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

fn signal(n: usize, snr: f64) -> Vec<Complex<f64>> {
    add(&tone(200e3, n, 1.0), &noise(n, 1.0 / snr, 1))
}

#[test]
fn stats_n_samples() {
    let s = compute_iq_stats(&noise(1024, 0.01, 1));
    assert_eq!(s.n_samples, 1024);
}

#[test]
fn stats_mean_power_negative_for_noise() {
    let s = compute_iq_stats(&noise(65536, 0.01, 2));
    assert!(s.mean_power_dbfs < 0.0);
}

#[test]
fn stats_peak_ge_mean() {
    let s = compute_iq_stats(&signal(65536, 100.0));
    assert!(s.peak_power_dbfs >= s.mean_power_dbfs);
}

#[test]
fn stats_crest_factor_positive() {
    let s = compute_iq_stats(&signal(65536, 100.0));
    assert!(s.crest_factor_db >= 0.0);
}

#[test]
fn stats_crest_zero_for_constant_amplitude() {
    let iq: Vec<Complex<f64>> = (0..4096)
        .map(|i| {
            let ph = 2.0 * std::f64::consts::PI * i as f64 / 64.0;
            Complex::new(ph.cos(), ph.sin())
        })
        .collect();
    let s = compute_iq_stats(&iq);
    assert!(s.crest_factor_db.abs() < 1e-6);
}

#[test]
fn stats_dc_offset_real() {
    let iq = vec![Complex::new(0.5, 0.2); 1024];
    let s = compute_iq_stats(&iq);
    assert!((s.dc_offset_i - 0.5).abs() < 1e-6);
    assert!((s.dc_offset_q - 0.2).abs() < 1e-6);
}

#[test]
fn stats_iq_imbalance_two_to_one() {
    let n = 4096;
    let iq: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            let t = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            Complex::new(2.0 * t.sin(), 1.0 * t.cos())
        })
        .collect();
    let s = compute_iq_stats(&iq);
    assert!((s.iq_imbalance - 2.0).abs() < 0.05);
}

#[test]
fn stats_phase_error_45_degrees() {
    let n = 4096;
    let iq: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            let x = (2.0 * std::f64::consts::PI * i as f64 / 64.0).sin();
            Complex::new(x, x)
        })
        .collect();
    let s = compute_iq_stats(&iq);
    assert!((s.iq_phase_error_deg - 45.0).abs() < 1.0);
}

#[test]
fn stats_clipping_for_large_constant() {
    let iq = vec![Complex::new(10.0, 0.0); 1024];
    let s = compute_iq_stats(&iq);
    assert!(s.clipping_ratio > 0.5);
}

#[test]
fn stats_clipping_ratio_bounded() {
    let s = compute_iq_stats(&signal(8192, 100.0));
    assert!((0.0..=1.0).contains(&s.clipping_ratio));
}

#[test]
fn stats_returns_struct() {
    let s: IqStats = compute_iq_stats(&signal(1024, 100.0));
    assert!(s.mean_power_dbfs.is_finite());
}

#[test]
fn spectral_noise_floor_finite() {
    let q = compute_spectral_quality(&signal(65536, 100.0), FS, 2048).unwrap();
    assert!(q.noise_floor_db.is_finite());
}

#[test]
fn spectral_peak_snr_high_for_tone() {
    let q = compute_spectral_quality(&signal(65536, 1000.0), FS, 2048).unwrap();
    assert!(q.peak_snr_db > 15.0);
}

#[test]
fn spectral_sfdr_nonnegative() {
    let q = compute_spectral_quality(&signal(65536, 100.0), FS, 2048).unwrap();
    assert!(q.spurious_free_dynamic_range_db >= 0.0);
}

#[test]
fn spectral_obw_positive() {
    let q = compute_spectral_quality(&signal(65536, 100.0), FS, 2048).unwrap();
    assert!(q.occupied_bandwidth_hz > 0.0);
}

#[test]
fn spectral_channel_power_finite() {
    let q = compute_spectral_quality(&signal(65536, 100.0), FS, 2048).unwrap();
    assert!(q.channel_power_db.is_finite());
}

#[test]
fn spectral_flatness_finite() {
    let q = compute_spectral_quality(&signal(65536, 100.0), FS, 2048).unwrap();
    assert!(q.spectral_flatness.is_finite());
}

#[test]
fn evm_rms_nonnegative() {
    let e = compute_evm(&signal(65536, 100.0), FS, None, 256).unwrap();
    assert!(e.evm_rms_percent >= 0.0);
}

#[test]
fn evm_peak_ge_rms() {
    let e = compute_evm(&signal(65536, 100.0), FS, None, 256).unwrap();
    assert!(e.evm_peak_percent >= e.evm_rms_percent);
}

#[test]
fn evm_db_finite() {
    let e = compute_evm(&signal(65536, 100.0), FS, None, 256).unwrap();
    assert!(e.evm_db.is_finite());
}

#[test]
fn evm_symbol_count() {
    let e = compute_evm(&signal(65536, 100.0), FS, None, 256).unwrap();
    assert_eq!(e.n_symbols, 65536 / 256);
}

#[test]
fn evm_short_signal_zero_symbols() {
    let e = compute_evm(&signal(128, 100.0), FS, None, 256).unwrap();
    assert_eq!(e.n_symbols, 0);
    assert_eq!(e.evm_rms_percent, 0.0);
}

#[test]
fn evm_with_small_nfft_works() {
    let e = compute_evm(&signal(1024, 100.0), FS, None, 64).unwrap();
    assert_eq!(e.n_symbols, 16);
}

#[test]
fn report_full_has_evm() {
    let r = quality_report(&signal(65536, 100.0), FS, true, 2048).unwrap();
    assert!(r.evm.is_some());
}

#[test]
fn report_without_evm() {
    let r = quality_report(&signal(65536, 100.0), FS, false, 2048).unwrap();
    assert!(r.evm.is_none());
}

#[test]
fn report_timestamp_finite() {
    let r = quality_report(&signal(4096, 100.0), FS, false, 1024).unwrap();
    assert!(r.timestamp_unix.is_finite());
}

#[test]
fn report_pure_noise_weak_mean_power() {
    let r = quality_report(&noise(65536, 0.01, 3), FS, false, 2048).unwrap();
    assert!(r.iq_stats.mean_power_dbfs < -10.0);
}

#[test]
fn report_strong_signal_high_snr() {
    let r = quality_report(&signal(65536, 1000.0), FS, false, 2048).unwrap();
    assert!(r.spectral.peak_snr_db > 15.0);
}

#[test]
fn report_nfft_parameter_changes_bins() {
    let r1 = quality_report(&signal(65536, 100.0), FS, false, 512).unwrap();
    let r2 = quality_report(&signal(65536, 100.0), FS, false, 4096).unwrap();
    assert_ne!(
        r1.spectral.occupied_bandwidth_hz,
        r2.spectral.occupied_bandwidth_hz
    );
}
