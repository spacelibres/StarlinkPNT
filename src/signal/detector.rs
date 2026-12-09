//! Starlink signal detector (spectral scan, tracking, classification).
//!

use anyhow::Result;
use num_complex::Complex;

use crate::signal::spectrum::{compute_psd, compute_waterfall, find_peaks, SpectrumResult};

#[derive(Debug, Clone)]
pub struct DetectedSignal {
    pub center_freq_hz: f64,
    pub bandwidth_hz: f64,
    pub power_db: f64,
    pub snr_db: f64,
    pub doppler_rate_hz_s: f64,
    pub is_starlink_candidate: bool,
    pub confidence: f64,
    pub notes: String,
}

#[derive(Debug, Clone, Default)]
pub struct DetectionResult {
    pub signals: Vec<DetectedSignal>,
    pub noise_floor_db: f64,
    pub scan_bandwidth_hz: f64,
    pub n_candidates: usize,
}

#[derive(Debug, Clone)]
pub struct Track {
    pub freq_trace: Vec<f64>,
    pub time_trace: Vec<f64>,
    pub power_trace: Vec<f64>,
    pub drift_hz_s: f64,
}

fn median_lower_quarter(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = (sorted.len() / 4).max(1);
    sorted[..n].iter().sum::<f64>() / n as f64
}

/// Detect all signals in an IQ recording (single spectrum).
pub fn detect_signals(
    iq: &[Complex<f64>],
    sample_rate: f64,
    center_freq: Option<f64>,
    min_snr_db: f64,
    nfft: usize,
) -> Result<DetectionResult> {
    let spec = compute_psd(iq, sample_rate, nfft, center_freq)?;
    let peaks = find_peaks(&spec, min_snr_db, 50e3, 50);

    let signals = peaks
        .into_iter()
        .map(|p| DetectedSignal {
            center_freq_hz: p.freq_hz,
            bandwidth_hz: p.bandwidth_hz,
            power_db: p.power_db,
            snr_db: p.snr_db,
            doppler_rate_hz_s: 0.0,
            is_starlink_candidate: false,
            confidence: 0.0,
            notes: String::new(),
        })
        .collect();

    Ok(DetectionResult {
        signals,
        noise_floor_db: spec.noise_floor_db,
        scan_bandwidth_hz: sample_rate,
        n_candidates: 0,
    })
}

fn drift_rate(track: &Track) -> f64 {
    let n = track.time_trace.len();
    if n < 2 {
        return 0.0;
    }
    let mean_t = track.time_trace.iter().sum::<f64>() / n as f64;
    let mean_f = track.freq_trace.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let dt = track.time_trace[i] - mean_t;
        num += dt * (track.freq_trace[i] - mean_f);
        den += dt * dt;
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// Track spectral peaks over time (nearest-neighbour).
pub fn track_signals_over_time(
    iq: &[Complex<f64>],
    sample_rate: f64,
    center_freq: Option<f64>,
    nfft: usize,
    min_snr_db: f64,
) -> Result<Vec<Track>> {
    let wf = compute_waterfall(iq, sample_rate, nfft, 0.5, center_freq, 500)?;
    let max_jump = 50e3;

    let mut all_peaks: Vec<Vec<(f64, f64)>> = Vec::with_capacity(wf.n_time);
    for t in 0..wf.n_time {
        let mut col = Vec::with_capacity(wf.n_freq);
        for f in 0..wf.n_freq {
            col.push(wf.power(f, t));
        }
        let nf = median_lower_quarter(&col);
        let spec = SpectrumResult {
            freqs_hz: wf.freqs_hz.clone(),
            power_dbfs: col,
            rbw_hz: wf.rbw_hz,
            noise_floor_db: nf,
            center_freq_hz: center_freq,
        };
        let peaks = find_peaks(&spec, min_snr_db, 50e3, 50);
        all_peaks.push(peaks.into_iter().map(|p| (p.freq_hz, p.power_db)).collect());
    }

    let mut tracks: Vec<Track> = Vec::new();
    let mut active: Vec<(Track, bool)> = Vec::new();

    for (t, peaks) in all_peaks.iter().enumerate() {
        let time = wf.times_s[t];
        let mut used = vec![false; peaks.len()];

        for (trk, alive) in active.iter_mut() {
            if !*alive {
                continue;
            }
            let last = *trk.freq_trace.last().unwrap();
            let mut best: Option<(usize, f64, f64, f64)> = None;
            for (pi, &(f, p)) in peaks.iter().enumerate() {
                if used[pi] {
                    continue;
                }
                let d = (f - last).abs();
                if d < max_jump && best.map_or(true, |(_, _, _, bd)| d < bd) {
                    best = Some((pi, f, p, d));
                }
            }
            match best {
                Some((pi, f, p, _)) => {
                    trk.freq_trace.push(f);
                    trk.time_trace.push(time);
                    trk.power_trace.push(p);
                    used[pi] = true;
                }
                None => *alive = false,
            }
        }

        let (done, rest): (Vec<_>, Vec<_>) = active.drain(..).partition(|(_, alive)| !*alive);
        for (mut trk, _) in done {
            if trk.freq_trace.len() >= 3 {
                trk.drift_hz_s = drift_rate(&trk);
                tracks.push(trk);
            }
        }
        active = rest;

        for (pi, &(f, p)) in peaks.iter().enumerate() {
            if !used[pi] {
                active.push((
                    Track {
                        freq_trace: vec![f],
                        time_trace: vec![time],
                        power_trace: vec![p],
                        drift_hz_s: 0.0,
                    },
                    true,
                ));
            }
        }
    }

    for (mut trk, _) in active {
        if trk.freq_trace.len() >= 3 {
            trk.drift_hz_s = drift_rate(&trk);
            tracks.push(trk);
        }
    }

    Ok(tracks)
}

/// Classify tracked signals as Starlink candidates.
pub fn classify_starlink(
    tracks: &[Track],
    max_drift_rate: f64,
    min_drift_rate: f64,
    min_duration_s: f64,
    _min_snr_db: f64,
) -> DetectionResult {
    let mut signals = Vec::new();

    for track in tracks {
        let mean_freq = track.freq_trace.iter().sum::<f64>() / track.freq_trace.len() as f64;
        let mean_power = track.power_trace.iter().sum::<f64>() / track.power_trace.len() as f64;
        let duration = if track.time_trace.len() >= 2 {
            track.time_trace[track.time_trace.len() - 1] - track.time_trace[0]
        } else {
            0.0
        };
        let drift = track.drift_hz_s.abs();
        let bw = track
            .freq_trace
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max)
            - track
                .freq_trace
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min);

        let mut score: f64 = 0.0;
        let mut notes = Vec::new();
        if (min_drift_rate..=max_drift_rate).contains(&drift) {
            score += 0.4;
            notes.push(format!("drift={drift:.0} Hz/s"));
        } else if drift > 0.0 {
            score += 0.1;
            notes.push(format!("drift={drift:.0} Hz/s (unusual)"));
        }
        if duration >= min_duration_s {
            score += 0.2;
            notes.push(format!("dur={duration:.2}s"));
        }
        if mean_power > -50.0 {
            score += 0.2;
        }
        if track.freq_trace.len() >= 5 {
            score += 0.2;
        }

        signals.push(DetectedSignal {
            center_freq_hz: mean_freq,
            bandwidth_hz: bw,
            power_db: mean_power,
            snr_db: mean_power + 100.0,
            doppler_rate_hz_s: track.drift_hz_s,
            is_starlink_candidate: score >= 0.5,
            confidence: score.min(1.0),
            notes: notes.join("; "),
        });
    }

    let n_candidates = signals.iter().filter(|s| s.is_starlink_candidate).count();
    DetectionResult {
        signals,
        noise_floor_db: 0.0,
        scan_bandwidth_hz: 0.0,
        n_candidates,
    }
}

/// One-call scan: spectrum -> tracking -> classification.
pub fn scan_for_starlink(
    iq: &[Complex<f64>],
    sample_rate: f64,
    center_freq: Option<f64>,
    nfft: usize,
    min_snr_db: f64,
) -> Result<DetectionResult> {
    let tracks = track_signals_over_time(iq, sample_rate, center_freq, nfft, min_snr_db)?;
    Ok(classify_starlink(&tracks, 150e3, 1e3, 0.5, min_snr_db))
}
