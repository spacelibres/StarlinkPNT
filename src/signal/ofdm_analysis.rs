//! Blind OFDM analysis: CP autocorrelation, symbol timing, subcarrier spacing.
//!

use anyhow::{bail, Result};
use num_complex::Complex;
use rustfft::FftPlanner;

use crate::signal::spectrum::compute_psd;

#[derive(Debug, Clone)]
pub struct SymbolParams {
    pub t_symbol_s: Option<f64>,
    pub t_useful_s: Option<f64>,
    pub t_cp_s: Option<f64>,
    pub subcarrier_spacing_hz: Option<f64>,
    pub peaks_s: Vec<f64>,
}

pub struct CpDetection {
    pub delays_s: Vec<f64>,
    pub correlation: Vec<f64>,
}

fn autocorr_real(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let nfft = (2 * n).next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(nfft);
    let inv = planner.plan_fft_inverse(nfft);

    let mut buf = vec![Complex::new(0.0, 0.0); nfft];
    for i in 0..n {
        buf[i] = Complex::new(x[i], 0.0);
    }
    fwd.process(&mut buf);
    for z in buf.iter_mut() {
        *z = Complex::new(z.norm_sqr(), 0.0);
    }
    inv.process(&mut buf);

    let scale = 1.0 / nfft as f64;
    let zero = buf[0].re * scale;
    (0..n)
        .map(|i| {
            if zero != 0.0 {
                buf[i].re * scale / zero
            } else {
                0.0
            }
        })
        .collect()
}

/// Detect OFDM cyclic prefix via autocorrelation. Returns delays [s] and
/// normalized correlation magnitude.
pub fn autocorrelation_cp_detect(
    iq: &[Complex<f64>],
    sample_rate: f64,
    max_delay_samples: Option<usize>,
) -> Result<CpDetection> {
    if iq.len() < 64 {
        bail!("IQ too short for CP detection");
    }
    let n = iq.len().min(262_144);
    let nfft = (2 * n).next_power_of_two();

    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(nfft);
    let inv = planner.plan_fft_inverse(nfft);

    let mut buf = vec![Complex::new(0.0, 0.0); nfft];
    buf[..n].copy_from_slice(&iq[..n]);
    fwd.process(&mut buf);
    for z in buf.iter_mut() {
        *z = Complex::new(z.norm_sqr(), 0.0);
    }
    inv.process(&mut buf);

    let power: f64 = iq[..n].iter().map(|z| z.norm_sqr()).sum();
    let max_delay = max_delay_samples
        .unwrap_or((200e-6 * sample_rate) as usize)
        .min(n / 2)
        .max(1);

    let scale = 1.0 / nfft as f64;
    let mut delays_s = Vec::with_capacity(max_delay);
    let mut correlation = Vec::with_capacity(max_delay);
    for l in 1..=max_delay {
        delays_s.push(l as f64 / sample_rate);
        correlation.push(if power > 0.0 {
            (buf[l].re * scale) / power
        } else {
            0.0
        });
    }

    Ok(CpDetection {
        delays_s,
        correlation,
    })
}

/// Find OFDM symbol parameters from the autocorrelation peaks.
pub fn find_symbol_duration(
    delays_s: &[f64],
    correlation: &[f64],
    min_prominence: f64,
) -> SymbolParams {
    // Local maxima, then filter by prominence (mirrors scipy.signal.find_peaks).
    let mut candidates = Vec::new();
    for i in 1..correlation.len().saturating_sub(1) {
        if correlation[i] > correlation[i - 1] && correlation[i] >= correlation[i + 1] {
            candidates.push(i);
        }
    }

    let prominence = |idx: usize| -> f64 {
        let peak = correlation[idx];
        let mut left_min = peak;
        for i in (0..idx).rev() {
            if correlation[i] > peak {
                break;
            }
            left_min = left_min.min(correlation[i]);
        }
        let mut right_min = peak;
        for i in idx + 1..correlation.len() {
            if correlation[i] > peak {
                break;
            }
            right_min = right_min.min(correlation[i]);
        }
        peak - left_min.max(right_min)
    };

    let mut peaks_idx: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&i| correlation[i] > 0.0 && prominence(i) >= min_prominence)
        .collect();
    if peaks_idx.is_empty() {
        peaks_idx = candidates;
    }

    if peaks_idx.is_empty() {
        return SymbolParams {
            t_symbol_s: None,
            t_useful_s: None,
            t_cp_s: None,
            subcarrier_spacing_hz: None,
            peaks_s: Vec::new(),
        };
    }

    peaks_idx.sort_unstable();
    let peak_times: Vec<f64> = peaks_idx.iter().map(|&i| delays_s[i]).collect();

    // The CP correlation peak is the strongest periodic peak, not merely the first
    // local maximum (band-limited OFDM has small side lobes at short lags).
    let best = peaks_idx
        .iter()
        .copied()
        .max_by(|&a, &b| correlation[a].partial_cmp(&correlation[b]).unwrap())
        .unwrap();
    let t_u = delays_s[best];

    // The correlation stays elevated over the CP length, so scan the half-height
    // plateau to the right of the peak to estimate T_CP.
    let half = correlation[best] * 0.5;
    let mut right = best;
    while right + 1 < correlation.len() && correlation[right + 1] > half {
        right += 1;
    }
    let t_cp = (delays_s[right] - delays_s[best]).max(0.0);
    let t_symbol = t_u + t_cp;
    let subcarrier = if t_u > 0.0 { 1.0 / t_u } else { 0.0 };

    SymbolParams {
        t_symbol_s: Some(t_symbol),
        t_useful_s: Some(t_u),
        t_cp_s: Some(t_cp),
        subcarrier_spacing_hz: Some(subcarrier),
        peaks_s: peak_times,
    }
}

/// Estimate subcarrier spacing from PSD periodicity.
pub fn estimate_subcarrier_spacing_fft(
    iq: &[Complex<f64>],
    sample_rate: f64,
    nfft: usize,
) -> Result<(Vec<f64>, Vec<f64>, Option<f64>)> {
    let spec = compute_psd(iq, sample_rate, nfft, None)?;
    let psd: Vec<f64> = spec
        .power_dbfs
        .iter()
        .map(|p| 10.0f64.powf(p / 10.0))
        .collect();
    let ac = autocorr_real(&psd);
    let df = (spec.freqs_hz[1] - spec.freqs_hz[0]).abs().max(1e-9);
    let min_idx = ((1e3 / df).ceil() as usize).max(1);

    let mut spacing = None;
    for i in min_idx.max(1)..ac.len().saturating_sub(1) {
        if ac[i] > ac[i - 1] && ac[i] >= ac[i + 1] && ac[i] > 0.01 {
            spacing = Some(i as f64 * df);
            break;
        }
    }

    Ok((spec.freqs_hz, spec.power_dbfs, spacing))
}

/// Detect frame boundaries from power-envelope transitions.
pub fn detect_frame_boundaries(
    iq: &[Complex<f64>],
    sample_rate: f64,
    symbol_duration_s: f64,
    threshold_db: f64,
) -> Vec<f64> {
    let symbol_samples = (symbol_duration_s * sample_rate).round().max(1.0) as usize;
    let n_symbols = iq.len() / symbol_samples;
    if n_symbols < 2 {
        return Vec::new();
    }

    let mut power_db = Vec::with_capacity(n_symbols);
    for i in 0..n_symbols {
        let seg = &iq[i * symbol_samples..(i + 1) * symbol_samples];
        let p = seg.iter().map(|z| z.norm_sqr()).sum::<f64>() / symbol_samples as f64;
        power_db.push(10.0 * (p + 1e-30).log10());
    }

    let mut boundaries = Vec::new();
    for i in 1..power_db.len() {
        if (power_db[i] - power_db[i - 1]).abs() > threshold_db {
            boundaries.push(i as f64 * symbol_duration_s);
        }
    }
    boundaries
}
