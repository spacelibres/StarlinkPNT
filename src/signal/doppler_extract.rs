//! Doppler extraction from IQ recordings.
//!

use anyhow::{bail, Result};
use num_complex::Complex;
use rustfft::FftPlanner;

#[derive(Debug, Clone)]
pub struct DopplerTrack {
    pub times_s: Vec<f64>,
    pub freq_offsets_hz: Vec<f64>,
}

fn hann(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

/// Sliding-FFT Doppler tracking with parabolic interpolation.
pub fn extract_doppler_fft(
    iq: &[Complex<f64>],
    sample_rate: f64,
    window_samples: usize,
    overlap_fraction: f64,
) -> Result<DopplerTrack> {
    if window_samples < 8 || iq.len() < window_samples {
        bail!("signal shorter than FFT window");
    }
    let step =
        ((window_samples as f64) * (1.0 - overlap_fraction.clamp(0.0, 0.95))).max(1.0) as usize;
    let n_windows = (iq.len() - window_samples) / step + 1;
    let window = hann(window_samples);

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(window_samples);
    let half = window_samples / 2;

    let mut times_s = Vec::with_capacity(n_windows);
    let mut freq_offsets_hz = Vec::with_capacity(n_windows);

    for w in 0..n_windows {
        let start = w * step;
        let mut buf: Vec<Complex<f64>> = (0..window_samples)
            .map(|k| iq[start + k] * window[k])
            .collect();
        fft.process(&mut buf);

        let power: Vec<f64> = buf.iter().map(|z| z.norm_sqr()).collect();
        let peak = power
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);

        let signed_bin = if peak <= half {
            peak as f64
        } else {
            peak as f64 - window_samples as f64
        };
        let mut freq = signed_bin * sample_rate / window_samples as f64;
        if peak > 0 && peak + 1 < power.len() {
            let a = (power[peak - 1] + 1e-30).ln();
            let b = (power[peak] + 1e-30).ln();
            let c = (power[peak + 1] + 1e-30).ln();
            let denom = a - 2.0 * b + c;
            if denom.abs() > 1e-30 {
                let delta = 0.5 * (a - c) / denom;
                freq += delta * sample_rate / window_samples as f64;
            }
        }

        times_s.push((start + window_samples / 2) as f64 / sample_rate);
        freq_offsets_hz.push(freq);
    }

    Ok(DopplerTrack {
        times_s,
        freq_offsets_hz,
    })
}

/// Second-order software PLL Doppler tracker.
pub fn extract_doppler_pll(
    iq: &[Complex<f64>],
    sample_rate: f64,
    loop_bandwidth_hz: f64,
    initial_freq_hz: f64,
) -> DopplerTrack {
    let n = iq.len();
    let mut times_s = Vec::with_capacity(n);
    let mut freq_offsets_hz = Vec::with_capacity(n);

    let mut phase = 0.0f64;
    let mut freq = initial_freq_hz;
    let omega = 2.0 * std::f64::consts::PI * loop_bandwidth_hz;
    let zeta = 0.707;
    let k1 = 2.0 * zeta * omega / sample_rate;
    let k2 = (omega / sample_rate) * (omega / sample_rate);
    let dt = 1.0 / sample_rate;

    for (i, z) in iq.iter().enumerate() {
        let nco = Complex::from_polar(1.0, -phase);
        let mixed = z * nco;
        let phase_error = mixed.arg();

        freq += k2 * phase_error;
        phase += 2.0 * std::f64::consts::PI * freq * dt + k1 * phase_error;

        times_s.push(i as f64 / sample_rate);
        freq_offsets_hz.push(freq);
    }

    DopplerTrack {
        times_s,
        freq_offsets_hz,
    }
}

/// Spectrogram power (flat row-major) via the spectrum module.
pub fn compute_spectrogram(
    iq: &[Complex<f64>],
    sample_rate: f64,
    nfft: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let wf = crate::signal::spectrum::compute_waterfall(iq, sample_rate, nfft, 0.5, None, 2000)?;
    Ok((wf.freqs_hz, wf.times_s, wf.power_dbfs))
}
