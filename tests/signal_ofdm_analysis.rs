use rand::rngs::StdRng;
use rand::SeedableRng;

use num_complex::Complex;
use starlinkpnt::signal::iq_simulator::{generate_ofdm_frame, OfdmConfig};
use starlinkpnt::signal::ofdm_analysis::{
    autocorrelation_cp_detect, detect_frame_boundaries, estimate_subcarrier_spacing_fft,
    find_symbol_duration,
};

fn ofdm_signal() -> Vec<Complex<f64>> {
    let cfg = OfdmConfig {
        n_fft: 256,
        n_used: 200,
        cp_length: 32,
        n_symbols: 80,
        sample_rate: 1e6,
        snr_db: 100.0,
        center_freq_hz: 1.0,
    };
    let mut rng = StdRng::seed_from_u64(7);
    generate_ofdm_frame(&cfg, None, &mut rng)
}

#[test]
fn autocorr_short_errors() {
    let iq = vec![Complex::new(0.0, 0.0); 8];
    assert!(autocorrelation_cp_detect(&iq, 1e6, None).is_err());
}

#[test]
fn autocorr_delays_length() {
    let iq = ofdm_signal();
    let cp = autocorrelation_cp_detect(&iq, 1e6, Some(400)).unwrap();
    assert_eq!(cp.delays_s.len(), 400);
    assert_eq!(cp.correlation.len(), 400);
}

#[test]
fn autocorr_correlation_finite() {
    let iq = ofdm_signal();
    let cp = autocorrelation_cp_detect(&iq, 1e6, Some(400)).unwrap();
    assert!(cp.correlation.iter().all(|c| c.is_finite()));
}

#[test]
fn autocorr_detects_cp_peak() {
    let iq = ofdm_signal();
    let cp = autocorrelation_cp_detect(&iq, 1e6, Some(400)).unwrap();
    let max_val = cp.correlation.iter().cloned().fold(0.0f64, f64::max);
    assert!(max_val > 0.1);
    let peak_idx = cp
        .correlation
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    assert!((180..=320).contains(&peak_idx));
}

#[test]
fn find_symbol_duration_recovers_useful_period() {
    let iq = ofdm_signal();
    let cp = autocorrelation_cp_detect(&iq, 1e6, Some(400)).unwrap();
    let params = find_symbol_duration(&cp.delays_s, &cp.correlation, 0.05);
    let t_u = params.t_useful_s.expect("expected useful symbol period");
    assert!(t_u > 150e-6 && t_u < 350e-6, "t_u={t_u}");
    assert!(params.subcarrier_spacing_hz.unwrap() > 0.0);
}

#[test]
fn find_symbol_duration_empty_is_none() {
    let params = find_symbol_duration(&[], &[], 0.05);
    assert!(params.t_useful_s.is_none());
    assert!(params.t_symbol_s.is_none());
    assert!(params.peaks_s.is_empty());
}

#[test]
fn subcarrier_spacing_returns_spectrum() {
    let iq = ofdm_signal();
    let (freqs, power, spacing) = estimate_subcarrier_spacing_fft(&iq, 1e6, 4096).unwrap();
    assert_eq!(freqs.len(), 4096);
    assert_eq!(power.len(), 4096);
    if let Some(s) = spacing {
        assert!(s > 0.0);
    }
}

#[test]
fn frame_boundaries_detect_power_step() {
    let n = 10_000;
    let mut iq = vec![Complex::new(0.0, 0.0); n];
    for (i, z) in iq.iter_mut().enumerate().skip(5000) {
        let _ = i;
        *z = Complex::new(1.0, 0.0);
    }
    let boundaries = detect_frame_boundaries(&iq, 1e6, 1e-3, 3.0);
    assert!(boundaries.iter().any(|b| (*b - 5e-3).abs() < 1.5e-3));
}

#[test]
fn frame_boundaries_empty_for_flat_signal() {
    let iq = vec![Complex::new(1.0, 0.0); 10_000];
    let boundaries = detect_frame_boundaries(&iq, 1e6, 1e-3, 3.0);
    assert!(boundaries.is_empty());
}
