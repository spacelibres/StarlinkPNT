//! Signal quality metrics — EVM, I/Q statistics, OFDM diagnostics.
//!

use anyhow::Result;
use num_complex::Complex;
use rustfft::FftPlanner;

use crate::signal::spectrum::{compute_psd, estimate_occupied_bandwidth, find_peaks};

#[derive(Debug, Clone)]
pub struct IqStats {
    pub n_samples: usize,
    pub mean_power_dbfs: f64,
    pub peak_power_dbfs: f64,
    pub crest_factor_db: f64,
    pub dc_offset_i: f64,
    pub dc_offset_q: f64,
    pub iq_imbalance: f64,
    pub iq_phase_error_deg: f64,
    pub clipping_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct SpectralQuality {
    pub noise_floor_db: f64,
    pub peak_snr_db: f64,
    pub spurious_free_dynamic_range_db: f64,
    pub occupied_bandwidth_hz: f64,
    pub channel_power_db: f64,
    pub spectral_flatness: f64,
}

#[derive(Debug, Clone)]
pub struct EvmResult {
    pub evm_rms_percent: f64,
    pub evm_peak_percent: f64,
    pub evm_db: f64,
    pub n_symbols: usize,
}

#[derive(Debug, Clone)]
pub struct QualityReport {
    pub iq_stats: IqStats,
    pub spectral: SpectralQuality,
    pub evm: Option<EvmResult>,
    pub timestamp_unix: f64,
}

fn mean_std(v: &[f64]) -> (f64, f64) {
    let n = v.len().max(1) as f64;
    let m = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n;
    (m, var.sqrt())
}

pub fn compute_iq_stats(iq: &[Complex<f64>]) -> IqStats {
    let n = iq.len();
    let power: Vec<f64> = iq.iter().map(|z| z.norm_sqr()).collect();
    let mean_power = power.iter().sum::<f64>() / n.max(1) as f64;
    let peak_power = power.iter().cloned().fold(0.0, f64::max);
    let mean_power_dbfs = 10.0 * (mean_power + 1e-30).log10();
    let peak_power_dbfs = 10.0 * (peak_power + 1e-30).log10();

    let re: Vec<f64> = iq.iter().map(|z| z.re).collect();
    let im: Vec<f64> = iq.iter().map(|z| z.im).collect();
    let (dc_i, std_i) = mean_std(&re);
    let (dc_q, std_q) = mean_std(&im);
    let iq_imbalance = if std_q > 0.0 {
        std_i / std_q
    } else {
        f64::INFINITY
    };

    let corr = re.iter().zip(im.iter()).map(|(a, b)| a * b).sum::<f64>() / n.max(1) as f64;
    let phase_err = (2.0 * corr).atan2(std_i * std_i - std_q * std_q) / 2.0;

    let threshold = 0.95 * peak_power.sqrt();
    let clipping = iq.iter().filter(|z| z.norm() > threshold).count() as f64 / n.max(1) as f64;

    IqStats {
        n_samples: n,
        mean_power_dbfs,
        peak_power_dbfs,
        crest_factor_db: peak_power_dbfs - mean_power_dbfs,
        dc_offset_i: dc_i,
        dc_offset_q: dc_q,
        iq_imbalance,
        iq_phase_error_deg: phase_err.to_degrees(),
        clipping_ratio: clipping,
    }
}

pub fn compute_spectral_quality(
    iq: &[Complex<f64>],
    sample_rate: f64,
    nfft: usize,
) -> Result<SpectralQuality> {
    let spec = compute_psd(iq, sample_rate, nfft, None)?;
    let peaks = find_peaks(&spec, 3.0, 10e3, 50);

    let sfdr = if peaks.len() >= 2 {
        peaks[0].power_db - peaks[1].power_db
    } else if peaks.len() == 1 {
        peaks[0].snr_db
    } else {
        0.0
    };

    let obw = estimate_occupied_bandwidth(&spec, 0.99);
    let channel_power = 10.0
        * (iq.iter().map(|z| z.norm_sqr()).sum::<f64>() / iq.len().max(1) as f64 + 1e-30).log10();

    let center = spec.peak_freq_hz();
    let half = obw / 2.0;
    let mut in_band = Vec::new();
    for (i, f) in spec.freqs_hz.iter().enumerate() {
        if (*f >= center - half) && (*f <= center + half) {
            in_band.push(spec.power_dbfs[i]);
        }
    }
    let flatness = if in_band.len() > 1 {
        let (m, s) = mean_std(&in_band);
        s / (m.abs() + 1e-10)
    } else {
        0.0
    };

    Ok(SpectralQuality {
        noise_floor_db: spec.noise_floor_db,
        peak_snr_db: spec.snr_db(),
        spurious_free_dynamic_range_db: sfdr,
        occupied_bandwidth_hz: obw,
        channel_power_db: channel_power,
        spectral_flatness: flatness,
    })
}

/// Estimate EVM against a normalized QPSK constellation.
pub fn compute_evm(
    iq: &[Complex<f64>],
    sample_rate: f64,
    symbol_rate: Option<f64>,
    nfft_ofdm: usize,
) -> Result<EvmResult> {
    let symbol_rate = symbol_rate.unwrap_or(sample_rate / nfft_ofdm as f64);
    let samples_per_symbol = (sample_rate / symbol_rate).round().max(1.0) as usize;
    let n_symbols = iq.len() / samples_per_symbol;
    if n_symbols == 0 {
        return Ok(EvmResult {
            evm_rms_percent: 0.0,
            evm_peak_percent: 0.0,
            evm_db: -100.0,
            n_symbols: 0,
        });
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nfft_ofdm);

    let ref_pts = [
        Complex::new(1.0, 1.0) / 2.0f64.sqrt(),
        Complex::new(1.0, -1.0) / 2.0f64.sqrt(),
        Complex::new(-1.0, 1.0) / 2.0f64.sqrt(),
        Complex::new(-1.0, -1.0) / 2.0f64.sqrt(),
    ];

    let mut errors = Vec::new();
    for s in 0..n_symbols {
        let mut buf: Vec<Complex<f64>> = (0..nfft_ofdm)
            .map(|k| iq[s * samples_per_symbol + k])
            .collect();
        fft.process(&mut buf);
        let rms = (buf.iter().map(|z| z.norm_sqr()).sum::<f64>() / buf.len() as f64).sqrt();
        if rms <= 0.0 {
            continue;
        }
        for z in &buf {
            let z = z / rms;
            let nearest = ref_pts
                .iter()
                .min_by(|a, b| (z - *a).norm().partial_cmp(&(z - *b).norm()).unwrap())
                .copied()
                .unwrap();
            errors.push((z - nearest).norm() / nearest.norm());
        }
    }

    if errors.is_empty() {
        return Ok(EvmResult {
            evm_rms_percent: 0.0,
            evm_peak_percent: 0.0,
            evm_db: -100.0,
            n_symbols,
        });
    }

    let evm_rms = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
    let evm_peak = errors.iter().cloned().fold(0.0, f64::max);
    Ok(EvmResult {
        evm_rms_percent: evm_rms * 100.0,
        evm_peak_percent: evm_peak * 100.0,
        evm_db: 20.0 * (evm_rms + 1e-30).log10(),
        n_symbols,
    })
}

pub fn quality_report(
    iq: &[Complex<f64>],
    sample_rate: f64,
    compute_evm_flag: bool,
    nfft: usize,
) -> Result<QualityReport> {
    let iq_stats = compute_iq_stats(iq);
    let spectral = compute_spectral_quality(iq, sample_rate, nfft)?;
    let evm = if compute_evm_flag && iq.len() >= 256 {
        Some(compute_evm(iq, sample_rate, None, 256)?)
    } else {
        None
    };

    Ok(QualityReport {
        iq_stats,
        spectral,
        evm,
        timestamp_unix: now_unix(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn now_unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(target_arch = "wasm32")]
fn now_unix() -> f64 {
    // `SystemTime::now` is unsupported on wasm32-unknown-unknown.
    0.0
}
