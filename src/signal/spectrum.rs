//! Spectrum analysis engine (Welch PSD / waterfall / peaks).
//!

use anyhow::{bail, Result};
use num_complex::Complex;
use rustfft::FftPlanner;

#[derive(Debug, Clone)]
pub struct SpectrumResult {
    pub freqs_hz: Vec<f64>,
    pub power_dbfs: Vec<f64>,
    pub rbw_hz: f64,
    pub noise_floor_db: f64,
    pub center_freq_hz: Option<f64>,
}

impl SpectrumResult {
    pub fn peak_freq_hz(&self) -> f64 {
        let idx = self
            .power_dbfs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.freqs_hz[idx]
    }

    pub fn peak_power_db(&self) -> f64 {
        self.power_dbfs.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn snr_db(&self) -> f64 {
        self.peak_power_db() - self.noise_floor_db
    }
}

#[derive(Debug, Clone)]
pub struct WaterfallResult {
    pub freqs_hz: Vec<f64>,
    pub times_s: Vec<f64>,
    /// Flattened row-major: index = freq_bin * n_time + time_bin.
    pub power_dbfs: Vec<f64>,
    pub rbw_hz: f64,
    pub n_freq: usize,
    pub n_time: usize,
    pub center_freq_hz: Option<f64>,
}

impl WaterfallResult {
    pub fn power(&self, freq_bin: usize, time_bin: usize) -> f64 {
        self.power_dbfs[freq_bin * self.n_time + time_bin]
    }

    pub fn duration_s(&self) -> f64 {
        if self.times_s.len() < 2 {
            0.0
        } else {
            self.times_s[self.times_s.len() - 1] - self.times_s[0]
        }
    }
}

#[derive(Debug, Clone)]
pub struct PeakInfo {
    pub freq_hz: f64,
    pub power_db: f64,
    pub snr_db: f64,
    pub bandwidth_hz: f64,
}

#[derive(Debug, Clone)]
pub struct ChannelPower {
    pub channel_power_db: f64,
    pub noise_power_db: f64,
    pub snr_db: f64,
}

fn hann(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

fn noise_floor(power_db: &[f64]) -> f64 {
    let mut sorted = power_db.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = (sorted.len() / 4).max(1);
    sorted[..n].iter().sum::<f64>() / n as f64
}

/// Welch PSD with Hann window and 50% overlap.
pub fn compute_psd(
    iq: &[Complex<f64>],
    sample_rate: f64,
    nfft: usize,
    center_freq: Option<f64>,
) -> Result<SpectrumResult> {
    if iq.len() < 8 || sample_rate <= 0.0 {
        bail!("IQ too short or invalid sample rate");
    }
    let nfft = nfft.max(16).next_power_of_two();
    let window = hann(nfft);
    let win_power: f64 = window.iter().map(|w| w * w).sum();

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nfft);

    let step = (nfft / 2).max(1);
    let mut acc = vec![0.0f64; nfft];
    let mut count = 0usize;
    let mut start = 0usize;

    while start < iq.len() {
        let avail = (iq.len() - start).min(nfft);
        if avail < nfft && count > 0 {
            break;
        }
        let mut buf = vec![Complex::new(0.0, 0.0); nfft];
        for k in 0..avail {
            buf[k] = iq[start + k] * window[k];
        }
        fft.process(&mut buf);
        for k in 0..nfft {
            acc[k] += buf[k].norm_sqr();
        }
        count += 1;
        start += step;
    }

    if count == 0 {
        bail!("no complete FFT segment");
    }

    let scale = 1.0 / (sample_rate * win_power * count as f64);
    let half = nfft / 2;
    let mut freqs_hz = Vec::with_capacity(nfft);
    let mut power_dbfs = Vec::with_capacity(nfft);
    for i in 0..nfft {
        let k = (i + half) % nfft;
        let f = (i as f64 - half as f64) * sample_rate / nfft as f64
            + center_freq.unwrap_or(0.0);
        freqs_hz.push(f);
        power_dbfs.push(10.0 * (acc[k] * scale + 1e-30).log10());
    }

    let nf = noise_floor(&power_dbfs);
    Ok(SpectrumResult {
        freqs_hz,
        power_dbfs,
        rbw_hz: sample_rate / nfft as f64,
        noise_floor_db: nf,
        center_freq_hz: center_freq,
    })
}

/// Spectrogram (waterfall) with configurable resolution.
pub fn compute_waterfall(
    iq: &[Complex<f64>],
    sample_rate: f64,
    nfft: usize,
    overlap_frac: f64,
    center_freq: Option<f64>,
    max_time_bins: usize,
) -> Result<WaterfallResult> {
    if iq.len() < 8 || sample_rate <= 0.0 {
        bail!("IQ too short or invalid sample rate");
    }
    let nfft = nfft.max(16).next_power_of_two();
    let window = hann(nfft);
    let win_power: f64 = window.iter().map(|w| w * w).sum();
    let overlap = ((nfft as f64) * overlap_frac.clamp(0.0, 0.95)) as usize;
    let mut step = (nfft - overlap).max(1);

    if max_time_bins > 0 && iq.len() / step > max_time_bins {
        step = (iq.len() / max_time_bins).max(1);
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nfft);

    let half = nfft / 2;
    let freqs_hz: Vec<f64> = (0..nfft)
        .map(|i| {
            (i as f64 - half as f64) * sample_rate / nfft as f64 + center_freq.unwrap_or(0.0)
        })
        .collect();

    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut times_s = Vec::new();
    let mut start = 0usize;
    while start + nfft <= iq.len() {
        let mut buf: Vec<Complex<f64>> = (0..nfft).map(|k| iq[start + k] * window[k]).collect();
        fft.process(&mut buf);
        let scale = 1.0 / (sample_rate * win_power);
        let mut col = Vec::with_capacity(nfft);
        for i in 0..nfft {
            let k = (i + half) % nfft;
            col.push(10.0 * (buf[k].norm_sqr() * scale + 1e-30).log10());
        }
        columns.push(col);
        times_s.push((start + nfft / 2) as f64 / sample_rate);
        start += step;
    }

    if columns.is_empty() {
        bail!("no complete waterfall segment");
    }

    let n_freq = nfft;
    let n_time = columns.len();
    let mut power_dbfs = vec![0.0f64; n_freq * n_time];
    for (t, col) in columns.iter().enumerate() {
        for f in 0..n_freq {
            power_dbfs[f * n_time + t] = col[f];
        }
    }

    Ok(WaterfallResult {
        freqs_hz,
        times_s,
        power_dbfs,
        rbw_hz: sample_rate / nfft as f64,
        n_freq,
        n_time,
        center_freq_hz: center_freq,
    })
}

/// Find spectral peaks above the noise floor.
pub fn find_peaks(
    spectrum: &SpectrumResult,
    min_snr_db: f64,
    min_distance_hz: f64,
    max_peaks: usize,
) -> Vec<PeakInfo> {
    let n = spectrum.power_dbfs.len();
    if n < 3 {
        return Vec::new();
    }
    let step = (spectrum.freqs_hz[1] - spectrum.freqs_hz[0]).abs().max(1e-9);
    let min_bins = ((min_distance_hz / step).round() as usize).max(1);
    let threshold = spectrum.noise_floor_db + min_snr_db;

    let mut candidates: Vec<usize> = Vec::new();
    for i in 1..n - 1 {
        let p = spectrum.power_dbfs[i];
        if p > threshold
            && p >= spectrum.power_dbfs[i - 1]
            && p > spectrum.power_dbfs[i + 1]
        {
            candidates.push(i);
        }
    }
    candidates.sort_by(|&a, &b| {
        spectrum.power_dbfs[b]
            .partial_cmp(&spectrum.power_dbfs[a])
            .unwrap()
    });

    let mut accepted: Vec<usize> = Vec::new();
    for idx in candidates {
        if accepted
            .iter()
            .all(|&j| (idx as isize - j as isize).unsigned_abs() >= min_bins)
        {
            accepted.push(idx);
        }
        if accepted.len() >= max_peaks {
            break;
        }
    }

    let mut peaks = Vec::with_capacity(accepted.len());
    for idx in accepted {
        let power = spectrum.power_dbfs[idx];
        let half = power - 3.0;
        let mut left = idx;
        while left > 0 && spectrum.power_dbfs[left] > half {
            left -= 1;
        }
        let mut right = idx;
        while right + 1 < n && spectrum.power_dbfs[right] > half {
            right += 1;
        }
        let bw = (spectrum.freqs_hz[right] - spectrum.freqs_hz[left]).abs();
        peaks.push(PeakInfo {
            freq_hz: spectrum.freqs_hz[idx],
            power_db: power,
            snr_db: power - spectrum.noise_floor_db,
            bandwidth_hz: bw.max(step),
        });
    }
    peaks
}

/// Measure power inside a channel.
pub fn measure_channel_power(
    iq: &[Complex<f64>],
    sample_rate: f64,
    channel_freq: f64,
    channel_bw: f64,
    nfft: usize,
) -> Result<ChannelPower> {
    let spec = compute_psd(iq, sample_rate, nfft, None)?;
    let half = channel_bw / 2.0;
    let mut sum = 0.0;
    let mut count = 0usize;
    for (i, f) in spec.freqs_hz.iter().enumerate() {
        if (*f >= channel_freq - half) && (*f <= channel_freq + half) {
            sum += 10.0f64.powf(spec.power_dbfs[i] / 10.0);
            count += 1;
        }
    }
    if count == 0 {
        bail!("channel outside spectrum");
    }
    let channel_power_db = 10.0 * (sum / count as f64 + 1e-30).log10();
    Ok(ChannelPower {
        channel_power_db,
        noise_power_db: spec.noise_floor_db,
        snr_db: channel_power_db - spec.noise_floor_db,
    })
}

/// Occupied bandwidth containing `fraction` of total power.
pub fn estimate_occupied_bandwidth(spectrum: &SpectrumResult, fraction: f64) -> f64 {
    let power: Vec<f64> = spectrum
        .power_dbfs
        .iter()
        .map(|p| 10.0f64.powf(p / 10.0))
        .collect();
    let total: f64 = power.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut cumulative = 0.0;
    let low_target = (1.0 - fraction) / 2.0;
    let high_target = 1.0 - low_target;
    let mut low_idx = 0usize;
    let mut high_idx = power.len() - 1;
    for (i, p) in power.iter().enumerate() {
        cumulative += p / total;
        if cumulative >= low_target {
            low_idx = i;
            break;
        }
    }
    cumulative = 0.0;
    for (i, p) in power.iter().enumerate() {
        cumulative += p / total;
        if cumulative >= high_target {
            high_idx = i;
            break;
        }
    }
    (spectrum.freqs_hz[high_idx] - spectrum.freqs_hz[low_idx]).abs()
}
