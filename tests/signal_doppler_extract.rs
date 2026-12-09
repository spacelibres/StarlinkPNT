use num_complex::Complex;

use starlinkpnt::signal::doppler_extract::{
    compute_spectrogram, extract_doppler_fft, extract_doppler_pll,
};

fn tone(freq: f64, fs: f64, n: usize) -> Vec<Complex<f64>> {
    (0..n)
        .map(|i| {
            let ph = 2.0 * std::f64::consts::PI * freq * (i as f64 / fs);
            Complex::new(ph.cos(), ph.sin())
        })
        .collect()
}

#[test]
fn extract_short_signal_errors() {
    let iq = tone(100e3, 1e6, 100);
    assert!(extract_doppler_fft(&iq, 1e6, 4096, 0.5).is_err());
}

#[test]
fn extract_returns_matching_lengths() {
    let iq = tone(100e3, 1e6, 65536);
    let r = extract_doppler_fft(&iq, 1e6, 4096, 0.5).unwrap();
    assert_eq!(r.times_s.len(), r.freq_offsets_hz.len());
    assert!(!r.times_s.is_empty());
}

#[test]
fn extract_finds_tone_frequency() {
    let iq = tone(100e3, 1e6, 65536);
    let r = extract_doppler_fft(&iq, 1e6, 4096, 0.5).unwrap();
    let mean = r.freq_offsets_hz.iter().sum::<f64>() / r.freq_offsets_hz.len() as f64;
    assert!((mean - 100e3).abs() < 1e3);
}

#[test]
fn more_overlap_gives_more_points() {
    let iq = tone(100e3, 1e6, 65536);
    let a = extract_doppler_fft(&iq, 1e6, 4096, 0.5).unwrap();
    let b = extract_doppler_fft(&iq, 1e6, 4096, 0.75).unwrap();
    assert!(b.times_s.len() > a.times_s.len());
}

#[test]
fn extract_negative_frequency() {
    let iq = tone(-80e3, 1e6, 32768);
    let r = extract_doppler_fft(&iq, 1e6, 2048, 0.5).unwrap();
    let mean = r.freq_offsets_hz.iter().sum::<f64>() / r.freq_offsets_hz.len() as f64;
    assert!((mean + 80e3).abs() < 2e3);
}

#[test]
fn pll_tracks_initial_frequency() {
    let iq = tone(100e3, 1e6, 8192);
    let r = extract_doppler_pll(&iq, 1e6, 1000.0, 100e3);
    assert_eq!(r.times_s.len(), iq.len());
    let last = *r.freq_offsets_hz.last().unwrap();
    assert!((last - 100e3).abs() < 5e3);
}

#[test]
fn pll_times_are_monotonic() {
    let iq = tone(50e3, 1e6, 2048);
    let r = extract_doppler_pll(&iq, 1e6, 500.0, 50e3);
    assert!(r.times_s.windows(2).all(|w| w[1] > w[0]));
}

#[test]
fn spectrogram_shape() {
    let iq = tone(100e3, 1e6, 32768);
    let (freqs, times, power) = compute_spectrogram(&iq, 1e6, 512).unwrap();
    assert_eq!(freqs.len(), 512);
    assert!(!times.is_empty());
    assert_eq!(power.len(), freqs.len() * times.len());
}
