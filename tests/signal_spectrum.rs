use approx::assert_relative_eq;
use num_complex::Complex;

use starlinkpnt::signal::spectrum::{
    compute_psd, compute_waterfall, estimate_occupied_bandwidth, find_peaks, measure_channel_power,
    SpectrumResult,
};

fn tone(freq: f64, fs: f64, n: usize, amp: f64) -> Vec<Complex<f64>> {
    (0..n)
        .map(|i| {
            let ph = 2.0 * std::f64::consts::PI * freq * (i as f64 / fs);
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

#[test]
fn psd_length_equals_nfft() {
    let iq = tone(100e3, 1e6, 65536, 1.0);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    assert_eq!(spec.power_dbfs.len(), 4096);
    assert_eq!(spec.freqs_hz.len(), 4096);
}

#[test]
fn psd_rbw_is_fs_over_nfft() {
    let iq = tone(100e3, 1e6, 65536, 1.0);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    assert_relative_eq!(spec.rbw_hz, 1e6 / 4096.0, epsilon = 1e-6);
}

#[test]
fn psd_peak_at_tone_frequency() {
    let iq = tone(100e3, 1e6, 65536, 1.0);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    assert!((spec.peak_freq_hz() - 100e3).abs() < 1e3);
}

#[test]
fn psd_center_freq_shift() {
    let iq = tone(100e3, 1e6, 65536, 1.0);
    let spec = compute_psd(&iq, 1e6, 4096, Some(1.5e9)).unwrap();
    assert!((spec.peak_freq_hz() - (1.5e9 + 100e3)).abs() < 1e3);
    assert_eq!(spec.center_freq_hz, Some(1.5e9));
}

#[test]
fn psd_noise_floor_below_peak() {
    let iq = tone(100e3, 1e6, 65536, 1.0);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    assert!(spec.noise_floor_db < spec.peak_power_db());
}

#[test]
fn psd_short_input_errors() {
    let iq = vec![Complex::new(0.0, 0.0); 4];
    assert!(compute_psd(&iq, 1e6, 4096, None).is_err());
}

#[test]
fn psd_invalid_sample_rate_errors() {
    let iq = tone(100e3, 1e6, 1024, 1.0);
    assert!(compute_psd(&iq, 0.0, 256, None).is_err());
}

#[test]
fn spectrum_snr_accessor() {
    let spec = SpectrumResult {
        freqs_hz: vec![0.0, 1.0, 2.0],
        power_dbfs: vec![-100.0, -20.0, -90.0],
        rbw_hz: 1.0,
        noise_floor_db: -100.0,
        center_freq_hz: None,
    };
    assert_eq!(spec.peak_power_db(), -20.0);
    assert_relative_eq!(spec.snr_db(), 80.0);
    assert_eq!(spec.peak_freq_hz(), 1.0);
}

#[test]
fn waterfall_shape() {
    let iq = tone(100e3, 1e6, 32768, 1.0);
    let wf = compute_waterfall(&iq, 1e6, 512, 0.5, None, 2000).unwrap();
    assert_eq!(wf.n_freq, 512);
    assert!(wf.n_time > 0);
    assert_eq!(wf.power_dbfs.len(), wf.n_freq * wf.n_time);
}

#[test]
fn waterfall_duration_positive() {
    let iq = tone(100e3, 1e6, 32768, 1.0);
    let wf = compute_waterfall(&iq, 1e6, 512, 0.5, None, 2000).unwrap();
    assert!(wf.duration_s() > 0.0);
}

#[test]
fn waterfall_power_accessor_matches_flat() {
    let iq = tone(100e3, 1e6, 16384, 1.0);
    let wf = compute_waterfall(&iq, 1e6, 256, 0.5, None, 2000).unwrap();
    let v = wf.power(10, 2);
    assert_eq!(v, wf.power_dbfs[10 * wf.n_time + 2]);
}

#[test]
fn find_peaks_detects_tone() {
    let iq = tone(100e3, 1e6, 65536, 1.0);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    let peaks = find_peaks(&spec, 6.0, 10e3, 50);
    assert!(!peaks.is_empty());
    assert!((peaks[0].freq_hz - 100e3).abs() < 2e3);
}

#[test]
fn find_peaks_snr_positive() {
    let iq = tone(100e3, 1e6, 65536, 1.0);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    let peaks = find_peaks(&spec, 6.0, 10e3, 50);
    assert!(peaks[0].snr_db > 10.0);
    assert!(peaks[0].bandwidth_hz > 0.0);
}

#[test]
fn find_peaks_respects_max_peaks() {
    let iq = noise(65536, 0.01, 1);
    let spec = compute_psd(&iq, 1e6, 1024, None).unwrap();
    let peaks = find_peaks(&spec, 1.0, 1e3, 3);
    assert!(peaks.len() <= 3);
}

#[test]
fn find_peaks_min_distance_limits_close_tones() {
    let a = tone(100e3, 1e6, 65536, 1.0);
    let b = tone(105e3, 1e6, 65536, 1.0);
    let iq = add(&a, &b);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    let close = find_peaks(&spec, 6.0, 10e3, 50);
    let wide = find_peaks(&spec, 6.0, 1e3, 50);
    assert!(close.len() <= wide.len());
}

#[test]
fn find_peaks_high_threshold_empty_for_noise() {
    let iq = noise(65536, 0.01, 2);
    let spec = compute_psd(&iq, 1e6, 1024, None).unwrap();
    let peaks = find_peaks(&spec, 80.0, 1e3, 50);
    assert!(peaks.is_empty());
}

#[test]
fn channel_power_on_stronger_than_off() {
    let iq = add(&tone(100e3, 1e6, 65536, 1.0), &noise(65536, 0.001, 3));
    let on = measure_channel_power(&iq, 1e6, 100e3, 50e3, 4096).unwrap();
    let off = measure_channel_power(&iq, 1e6, -300e3, 50e3, 4096).unwrap();
    assert!(on.channel_power_db > off.channel_power_db + 10.0);
}

#[test]
fn channel_power_outside_spectrum_errors() {
    let iq = tone(100e3, 1e6, 8192, 1.0);
    assert!(measure_channel_power(&iq, 1e6, 5e6, 50e3, 4096).is_err());
}

#[test]
fn obw_tone_is_narrow() {
    let iq = add(&tone(100e3, 1e6, 65536, 10.0), &noise(65536, 0.0001, 4));
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    let obw = estimate_occupied_bandwidth(&spec, 0.99);
    assert!(obw < 100e3);
}

#[test]
fn obw_noise_is_wide() {
    let iq = noise(65536, 0.01, 5);
    let spec = compute_psd(&iq, 1e6, 4096, None).unwrap();
    let obw = estimate_occupied_bandwidth(&spec, 0.99);
    assert!(obw > 500e3);
}

#[test]
fn obw_bounded_by_bandwidth() {
    let iq = tone(100e3, 1e6, 32768, 1.0);
    let spec = compute_psd(&iq, 1e6, 2048, None).unwrap();
    let obw = estimate_occupied_bandwidth(&spec, 0.99);
    assert!(obw >= 0.0 && obw <= 1e6);
}
