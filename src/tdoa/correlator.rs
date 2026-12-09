//! Cross-correlation engine for TDOA measurement between stations.
//!
//! On top of the plain full-search correlator this module provides an
//! orbit-assisted search: a coarse TDOA prediction (from TLE/SGP4 geometry)
//! defines a search window, which removes the periodic OFDM (cyclic-prefix)
//! ambiguity peaks. This is how real two-station TDOA systems resolve the
//! symbol-level ambiguity; the measurement then refines inside the window.

use num_complex::Complex;
use rand::Rng;
use rand_distr::StandardNormal;
use rustfft::FftPlanner;
use std::cell::RefCell;

use crate::core::C;

thread_local! {
    // FFT planning is expensive; the planner caches plans per size.
    static FFT_PLANNER: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

fn with_planner<T>(f: impl FnOnce(&mut FftPlanner<f64>) -> T) -> T {
    FFT_PLANNER.with(|p| f(&mut p.borrow_mut()))
}

/// Result of a TDOA cross-correlation.
pub struct TdoaResult {
    pub tdoa_s: f64,
    pub peak_snr: f64,
    pub lags_s: Vec<f64>,
    pub correlation: Vec<f64>,
}

/// Shared FFT cross-correlation over a pre-computed lag-index interval `[lo, hi)`.
fn cross_correlate_between(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    lo: usize,
    hi: usize,
) -> TdoaResult {
    let n = iq_a.len().min(iq_b.len());
    let nfft = (2 * n - 1).next_power_of_two();

    let (fwd, inv) = with_planner(|p| (p.plan_fft_forward(nfft), p.plan_fft_inverse(nfft)));

    let mut a = vec![Complex::new(0.0, 0.0); nfft];
    let mut b = vec![Complex::new(0.0, 0.0); nfft];
    a[..n].copy_from_slice(&iq_a[..n]);
    b[..n].copy_from_slice(&iq_b[..n]);

    fwd.process(&mut a);
    fwd.process(&mut b);

    let mut c = vec![Complex::new(0.0, 0.0); nfft];
    for i in 0..nfft {
        c[i] = a[i] * b[i].conj();
    }
    inv.process(&mut c);

    let scale = 1.0 / nfft as f64;
    let mag: Vec<f64> = c.iter().map(|z| z.norm() * scale).collect();

    // fftshift: move zero lag to the center
    let half = nfft / 2;
    let mut xcorr = vec![0.0; nfft];
    for i in 0..nfft {
        xcorr[i] = mag[(i + half) % nfft];
    }

    let mut lags = vec![0.0; nfft];
    for i in 0..nfft {
        lags[i] = (i as f64 - half as f64) / sample_rate;
    }

    let lo = lo.min(nfft - 1);
    let hi = hi.clamp(lo + 1, nfft);

    let mut best = lo;
    for i in lo..hi {
        if xcorr[i] > xcorr[best] {
            best = i;
        }
    }

    // Refine to a fractional lag with a parabola through the integer peak.
    // The cyclic prefix gives the OFDM autocorrelation random sidelobes within
    // a sample of the peak, so this carries a bias of up to about half a
    // sample; `estimate_tdoa_uncertainty*` floors the measurement sigma to
    // account for it.
    let mut tdoa_coarse = lags[best];
    if best > 0 && best + 1 < nfft {
        let y0 = xcorr[best - 1];
        let y1 = xcorr[best];
        let y2 = xcorr[best + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-30 {
            let delta = 0.5 * (y0 - y2) / denom;
            tdoa_coarse += delta / sample_rate;
        }
    }

    let mut slice: Vec<f64> = xcorr[lo..hi].to_vec();
    slice.sort_by(|a, b| a.total_cmp(b));
    let noise_floor = slice[slice.len() / 2];
    let peak_val = xcorr[best];
    let peak_snr = if noise_floor > 0.0 {
        10.0 * (peak_val / noise_floor).log10()
    } else {
        0.0
    };

    TdoaResult {
        tdoa_s: tdoa_coarse,
        peak_snr,
        lags_s: lags[lo..hi].to_vec(),
        correlation: xcorr[lo..hi].to_vec(),
    }
}

/// Compute TDOA between two IQ recordings via FFT cross-correlation.
///
/// Sign convention: positive lag for an earlier arrival at station B
/// (matching `ifft(A * conj(B))`).
pub fn cross_correlate_tdoa(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    max_lag_samples: Option<usize>,
) -> TdoaResult {
    let n = iq_a.len().min(iq_b.len());
    let nfft = (2 * n - 1).next_power_of_two();
    let half = nfft / 2;
    let (lo, hi) = match max_lag_samples {
        Some(m) => {
            let m = m.min(half);
            (half - m, (half + m + 1).min(nfft))
        }
        None => (0, nfft),
    };
    cross_correlate_between(iq_a, iq_b, sample_rate, lo, hi)
}

/// Compute TDOA restricted to `center_s +/- half_width_s`.
///
/// Use this with an orbit-predicted TDOA to suppress the OFDM symbol-period
/// ambiguity: choose `half_width_s` smaller than half a symbol period.
pub fn cross_correlate_tdoa_in_window(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    center_s: f64,
    half_width_s: f64,
) -> TdoaResult {
    let n = iq_a.len().min(iq_b.len());
    let nfft = (2 * n - 1).next_power_of_two();
    let half = nfft / 2;

    let center_samples = center_s * sample_rate;
    let hw_samples = (half_width_s.abs() * sample_rate).ceil().max(1.0);
    let lo_f = center_samples - hw_samples + half as f64;
    let hi_f = center_samples + hw_samples + half as f64;

    let lo = (lo_f.floor().max(0.0) as usize).min(nfft - 1);
    let hi = (hi_f.ceil().max(lo as f64 + 1.0) as usize).min(nfft);

    cross_correlate_between(iq_a, iq_b, sample_rate, lo, hi)
}

/// Empirical uncertainty of a TDOA estimate, from sub-window scatter.
pub struct TdoaUncertainty {
    /// Standard error of the full-capture TDOA estimate [s].
    pub sigma_s: f64,
    /// Number of usable sub-windows.
    pub n_windows: usize,
    /// Per-window TDOA estimates [s] (diagnostics).
    pub window_tdoas_s: Vec<f64>,
}

fn uncertainty_from_estimates(estimates: Vec<f64>, sample_rate: f64) -> TdoaUncertainty {
    // The sub-window scatter only sees random error. The parabolic peak
    // interpolation adds a deterministic bias of up to about half a sample
    // that is identical in every window, so floor sigma at a quarter sample.
    let floor = 0.25 / sample_rate;
    let kk = estimates.len();
    if kk < 2 {
        return TdoaUncertainty {
            sigma_s: floor,
            n_windows: kk,
            window_tdoas_s: estimates,
        };
    }
    let mean = estimates.iter().sum::<f64>() / kk as f64;
    let var = estimates
        .iter()
        .map(|x| (x - mean) * (x - mean))
        .sum::<f64>()
        / (kk as f64 - 1.0);
    let sigma = (var / kk as f64).sqrt().max(floor);
    TdoaUncertainty {
        sigma_s: sigma,
        n_windows: kk,
        window_tdoas_s: estimates,
    }
}

/// Estimate the TDOA 1-sigma by splitting the capture into equal sub-windows.
///
/// The scatter of the per-window estimates divided by `sqrt(K)` is the standard
/// error of the full-capture estimate. This is data-driven: it naturally scales
/// with SNR, bandwidth, integration time and per-window decorrelation, and was
/// validated against Monte-Carlo truth to be unbiased (ratio ~1.0).
///
/// The result is floored at a quarter of one sample period: noiseless data
/// would otherwise produce an unrealistically tiny uncertainty, and the
/// peak-interpolation bias is invisible to the scatter.
pub fn estimate_tdoa_uncertainty(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    max_lag_samples: Option<usize>,
    n_windows: usize,
) -> TdoaUncertainty {
    let n = iq_a.len().min(iq_b.len());
    let k = n_windows.max(2);
    let window = n / k;

    if window < 256 {
        return uncertainty_from_estimates(Vec::new(), sample_rate);
    }

    let window_lag = max_lag_samples.map(|m| m.min(window));
    let mut estimates = Vec::with_capacity(k);
    for i in 0..k {
        let start = i * window;
        let end = start + window;
        let res = cross_correlate_tdoa(
            &iq_a[start..end],
            &iq_b[start..end],
            sample_rate,
            window_lag,
        );
        estimates.push(res.tdoa_s);
    }

    uncertainty_from_estimates(estimates, sample_rate)
}

/// Windowed variant of [`estimate_tdoa_uncertainty`].
pub fn estimate_tdoa_uncertainty_in_window(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    center_s: f64,
    half_width_s: f64,
    n_windows: usize,
) -> TdoaUncertainty {
    let n = iq_a.len().min(iq_b.len());
    let k = n_windows.max(2);
    let window = n / k;

    if window < 256 {
        return uncertainty_from_estimates(Vec::new(), sample_rate);
    }

    let mut estimates = Vec::with_capacity(k);
    for i in 0..k {
        let start = i * window;
        let end = start + window;
        let res = cross_correlate_tdoa_in_window(
            &iq_a[start..end],
            &iq_b[start..end],
            sample_rate,
            center_s,
            half_width_s,
        );
        estimates.push(res.tdoa_s);
    }

    uncertainty_from_estimates(estimates, sample_rate)
}

/// Estimate the Doppler difference between two recordings of the same signal.
///
/// After aligning by the a-priori TDOA, `a[n] * conj(b[n - lag])` is a single
/// tone whose frequency is `f_a - f_b`. A single FFT recovers it, avoiding a
/// costly 2-D delay/Doppler search.
pub fn estimate_doppler_difference(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    approx_tdoa_s: f64,
    max_offset_hz: f64,
) -> f64 {
    let n = iq_a.len().min(iq_b.len());
    if n < 256 || max_offset_hz <= 0.0 {
        return 0.0;
    }

    let lag = (approx_tdoa_s * sample_rate).round() as isize;
    let (mut start_a, mut start_b) = (0isize, -lag);
    if start_b < 0 {
        start_a = -start_b;
        start_b = 0;
    }
    let count = (n as isize - start_a.max(start_b)).max(0) as usize;
    if count < 256 {
        return 0.0;
    }

    let mut y: Vec<Complex<f64>> = (0..count)
        .map(|i| {
            let ia = (start_a + i as isize) as usize;
            let ib = (start_b + i as isize) as usize;
            iq_a[ia] * iq_b[ib].conj()
        })
        .collect();

    let nfft = count.next_power_of_two();
    y.resize(nfft, Complex::new(0.0, 0.0));
    with_planner(|p| p.plan_fft_forward(nfft)).process(&mut y);

    let max_bin = ((max_offset_hz * nfft as f64 / sample_rate).ceil() as usize).min(nfft / 2);
    let mut best_k = 0i64;
    let mut best = 0.0;
    for k in 0..=max_bin {
        let mag = y[k].norm();
        if mag > best {
            best = mag;
            best_k = k as i64;
        }
        if k > 0 {
            let kn = nfft - k;
            let magn = y[kn].norm();
            if magn > best {
                best = magn;
                best_k = -(k as i64);
            }
        }
    }

    best_k as f64 * sample_rate / nfft as f64
}

/// Multiply a signal by `exp(+j 2*pi*f*hz*n/fs)`.
pub fn apply_frequency_shift(
    signal: &[Complex<f64>],
    sample_rate: f64,
    freq_hz: f64,
) -> Vec<Complex<f64>> {
    signal
        .iter()
        .enumerate()
        .map(|(n, z)| {
            let phase = 2.0 * std::f64::consts::PI * freq_hz * n as f64 / sample_rate;
            z * Complex::from_polar(1.0, phase)
        })
        .collect()
}

/// Doppler-compensated copy of station B and the applied frequency shift [Hz].
pub struct DopplerCompensation {
    /// Frequency applied to B (`f_a - f_b`), so the residual offset is ~0.
    pub delta_hz: f64,
    pub iq_b: Vec<Complex<f64>>,
}

/// Remove the Doppler difference between two stations before correlation.
pub fn compensate_doppler_difference(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    approx_tdoa_s: f64,
    max_offset_hz: f64,
) -> DopplerCompensation {
    let delta_hz =
        estimate_doppler_difference(iq_a, iq_b, sample_rate, approx_tdoa_s, max_offset_hz);
    let iq_b = if delta_hz.abs() > 1e-9 {
        apply_frequency_shift(iq_b, sample_rate, delta_hz)
    } else {
        iq_b.to_vec()
    };
    DopplerCompensation { delta_hz, iq_b }
}

/// Sliding-window TDOA measurement over time.
pub fn cross_correlate_multi_satellite(
    iq_a: &[Complex<f64>],
    iq_b: &[Complex<f64>],
    sample_rate: f64,
    window_samples: usize,
    step_samples: usize,
    max_lag_samples: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = iq_a.len().min(iq_b.len());
    if n < window_samples || step_samples == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let n_windows = (n - window_samples) / step_samples + 1;
    let mut times = Vec::with_capacity(n_windows);
    let mut tdoas = Vec::with_capacity(n_windows);
    let mut snrs = Vec::with_capacity(n_windows);

    for i in 0..n_windows {
        let start = i * step_samples;
        let end = start + window_samples;
        times.push((start + window_samples / 2) as f64 / sample_rate);
        let res = cross_correlate_tdoa(
            &iq_a[start..end],
            &iq_b[start..end],
            sample_rate,
            Some(max_lag_samples),
        );
        tdoas.push(res.tdoa_s);
        snrs.push(res.peak_snr);
    }

    (times, tdoas, snrs)
}

/// Convert TDOA [s] to range difference [m].
pub fn tdoa_to_range_difference(tdoa_s: f64) -> f64 {
    tdoa_s * C
}

/// Simulate a TDOA measurement for testing.
pub fn simulate_tdoa(
    station_a_ecef: &nalgebra::Vector3<f64>,
    station_b_ecef: &nalgebra::Vector3<f64>,
    satellite_ecef: &nalgebra::Vector3<f64>,
    clock_noise_s: f64,
    measurement_noise_s: f64,
) -> f64 {
    let range_a = (satellite_ecef - station_a_ecef).norm();
    let range_b = (satellite_ecef - station_b_ecef).norm();
    let true_tdoa = (range_a - range_b) / C;

    let sigma = (clock_noise_s * clock_noise_s + measurement_noise_s * measurement_noise_s).sqrt();
    let mut rng = rand::thread_rng();
    let noise: f64 = rng.sample::<f64, _>(StandardNormal) * sigma;
    true_tdoa + noise
}
