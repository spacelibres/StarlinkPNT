//! `wasm-bindgen` exports for the browser.
//!
//! All heavy computation stays in Rust; JavaScript only passes typed arrays
//! and renders results.

use std::f64::consts::PI;

use chrono::{DateTime, Utc};
use nalgebra::Vector3;
use num_complex::Complex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rustfft::FftPlanner;
use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::core::coordinates::{ecef_to_geodetic, geodetic_to_ecef};
use crate::core::{C, EARTH_RADIUS_M, KU_BAND_CENTER_HZ, STARLINK_ALTITUDE_M};
use crate::monte_carlo::sweep_snr;
use crate::orbit::doppler::predict_doppler;
use crate::orbit::passes::{find_visible_satellites_from_entries, predict_passes_from_entries};
use crate::orbit::tle::parse_tle_text;
use crate::pipeline::{run_e2e_pipeline, PipelineOptions};
use crate::tdoa::correlator::cross_correlate_tdoa;
use crate::tdoa::solver::solve_position_tdoa;

use crate::carrier_phase::simulate_ambiguity_resolution;
use crate::gnss::ionosphere::{interpolate_tec, parse_ionex_text, slant_iono_delay_m};
use crate::gnss::tomography::simulate_tomography;
use crate::gnss::troposphere::compute_slant_delay;
use crate::kalman_full::simulate_full_ekf as simulate_full_ekf_impl;
use crate::orbit::propagator::{create_satellite, propagate};
use crate::signal::detector::scan_for_starlink;
use crate::signal::doppler_extract::extract_doppler_fft;
use crate::signal::iq_loader::{load_bytes, IqFormat};
use crate::signal::ofdm_analysis::{
    autocorrelation_cp_detect, estimate_subcarrier_spacing_fft, find_symbol_duration,
};
use crate::signal::quality::quality_report;
use crate::signal::spectrum::{compute_psd, compute_waterfall, find_peaks};

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Convert ECEF [m] to [lat_deg, lon_deg, alt_m].
#[wasm_bindgen]
pub fn ecef_to_latlon(x: f64, y: f64, z: f64) -> Vec<f64> {
    let (lat, lon, alt) = ecef_to_geodetic(x, y, z);
    vec![lat, lon, alt]
}

/// Small embedded TLE sample (10 satellites) for offline demos.
#[wasm_bindgen]
pub fn bundled_tle() -> String {
    include_str!("../data/tle/demo.tle").to_string()
}

fn to_js<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    serde_wasm_bindgen::to_value(value).map_err(|e| JsValue::from_str(&e.to_string()))
}

fn dt_from_unix(secs: f64) -> DateTime<Utc> {
    let whole = secs.floor();
    let s = whole as i64;
    let nanos = (((secs - whole) * 1e9) as u32).min(999_999_999);
    DateTime::<Utc>::from_timestamp(s, nanos)
        .unwrap_or_else(|| DateTime::<Utc>::from_timestamp(0, 0).unwrap())
}

fn interleaved_to_complex(v: &[f64]) -> Vec<Complex<f64>> {
    v.chunks_exact(2)
        .map(|c| Complex::new(c[0], c[1]))
        .collect()
}

// ---------------------------------------------------------------------------
// TDOA solver
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct TdoaJsResult {
    position_ecef: [f64; 3],
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    clock_bias_ns: f64,
    rms_m: f64,
    gdop: f64,
    pdop: f64,
    converged: bool,
    n_satellites: usize,
}

/// Solve a position from flat satellite ECEF positions and TDOA [ns].
#[wasm_bindgen]
pub fn solve_tdoa(
    sat_positions: &[f64],
    reference_position: &[f64],
    tdoa_ns: &[f64],
) -> Result<JsValue, JsValue> {
    if sat_positions.len() % 3 != 0 || reference_position.len() != 3 {
        return Err(JsValue::from_str("invalid array lengths"));
    }
    let n = sat_positions.len() / 3;
    let sats: Vec<Vector3<f64>> = (0..n)
        .map(|i| {
            Vector3::new(
                sat_positions[3 * i],
                sat_positions[3 * i + 1],
                sat_positions[3 * i + 2],
            )
        })
        .collect();
    let reference = Vector3::new(
        reference_position[0],
        reference_position[1],
        reference_position[2],
    );
    let tdoa_s: Vec<f64> = tdoa_ns.iter().map(|x| x * 1e-9).collect();

    let sol = solve_position_tdoa(&sats, &reference, &tdoa_s, Some(&reference), None)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let (lat, lon, alt) = ecef_to_geodetic(
        sol.position_ecef.x,
        sol.position_ecef.y,
        sol.position_ecef.z,
    );

    to_js(&TdoaJsResult {
        position_ecef: [
            sol.position_ecef.x,
            sol.position_ecef.y,
            sol.position_ecef.z,
        ],
        lat_deg: lat,
        lon_deg: lon,
        alt_m: alt,
        clock_bias_ns: sol.clock_bias_s * 1e9,
        rms_m: sol.rms_m,
        gdop: sol.gdop,
        pdop: sol.pdop,
        converged: sol.converged,
        n_satellites: sol.n_satellites,
    })
}

/// Generate a demo TDOA case (satellite geometry + noisy TDOA measurements).
#[wasm_bindgen]
pub fn demo_tdoa_case(n_sats: usize, noise_ns: f64, seed: u32) -> Result<JsValue, JsValue> {
    #[derive(Serialize)]
    struct Demo {
        sat_positions: Vec<f64>,
        reference: [f64; 3],
        tdoa_ns: Vec<f64>,
        true_position: [f64; 3],
    }

    let rover = geodetic_to_ecef(59.92, 10.79, 50.0);
    let reference = geodetic_to_ecef(59.66, 10.77, 40.0);
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;
    let mut rng = StdRng::seed_from_u64(seed as u64);

    let mut sat_positions = Vec::with_capacity(n_sats * 3);
    let mut tdoa_ns = Vec::with_capacity(n_sats);

    for _ in 0..n_sats {
        let theta: f64 = rng.gen_range(0.0..2.0 * PI);
        let phi: f64 = rng.gen_range(-0.3..0.3) + 59.92f64.to_radians();
        let sat = Vector3::new(
            r_orbit * phi.cos() * theta.cos(),
            r_orbit * phi.cos() * theta.sin(),
            r_orbit * phi.sin(),
        );
        sat_positions.extend_from_slice(&[sat.x, sat.y, sat.z]);

        let true_tdoa = ((sat - rover).norm() - (sat - reference).norm()) / C;
        let z: f64 = rng.sample::<f64, _>(StandardNormal);
        tdoa_ns.push((true_tdoa + z * noise_ns * 1e-9) * 1e9);
    }

    to_js(&Demo {
        sat_positions,
        reference: [reference.x, reference.y, reference.z],
        tdoa_ns,
        true_position: [rover.x, rover.y, rover.z],
    })
}

// ---------------------------------------------------------------------------
// FFT cross-correlation
// ---------------------------------------------------------------------------

/// Cross-correlate two interleaved complex IQ arrays to estimate TDOA.
#[wasm_bindgen]
pub fn cross_correlate(
    iq_a: &[f64],
    iq_b: &[f64],
    sample_rate: f64,
    max_lag_samples: usize,
) -> Result<JsValue, JsValue> {
    #[derive(Serialize)]
    struct Out {
        tdoa_s: f64,
        tdoa_ns: f64,
        peak_snr_db: f64,
        lags_s: Vec<f64>,
        correlation: Vec<f64>,
    }

    let a = interleaved_to_complex(iq_a);
    let b = interleaved_to_complex(iq_b);
    if a.is_empty() || b.is_empty() {
        return Err(JsValue::from_str("empty IQ input"));
    }

    let max_lag = if max_lag_samples == 0 {
        None
    } else {
        Some(max_lag_samples)
    };
    let res = cross_correlate_tdoa(&a, &b, sample_rate, max_lag);

    to_js(&Out {
        tdoa_s: res.tdoa_s,
        tdoa_ns: res.tdoa_s * 1e9,
        peak_snr_db: res.peak_snr,
        lags_s: res.lags_s,
        correlation: res.correlation,
    })
}

// ---------------------------------------------------------------------------
// Orbit: Doppler / visibility / passes (pure TLE text)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct DopplerJs {
    times_s: Vec<f64>,
    doppler_hz: Vec<f64>,
    range_m: Vec<f64>,
    range_rate_ms: Vec<f64>,
}

#[wasm_bindgen]
pub fn doppler_from_tle(
    tle_line1: &str,
    tle_line2: &str,
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    start_unix: f64,
    duration_s: f64,
    step_s: f64,
    freq_hz: f64,
) -> Result<JsValue, JsValue> {
    let pred = predict_doppler(
        tle_line1,
        tle_line2,
        lat_deg,
        lon_deg,
        alt_m,
        Some(dt_from_unix(start_unix)),
        duration_s,
        step_s,
        freq_hz,
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let t0 = pred.times.first().copied().unwrap_or(start_unix);
    to_js(&DopplerJs {
        times_s: pred.times.iter().map(|t| t - t0).collect(),
        doppler_hz: pred.doppler_hz,
        range_m: pred.range_m,
        range_rate_ms: pred.range_rate_ms,
    })
}

#[derive(Serialize)]
struct VisibleJs {
    norad_id: i32,
    name: String,
    elevation_deg: f64,
    azimuth_deg: f64,
    range_km: f64,
    doppler_hz: f64,
}

#[wasm_bindgen]
pub fn visible_from_tle(
    tle_text: &str,
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    at_unix: f64,
    min_elevation_deg: f64,
) -> Result<JsValue, JsValue> {
    let entries = parse_tle_text(tle_text);
    let sats = find_visible_satellites_from_entries(
        &entries,
        lat_deg,
        lon_deg,
        alt_m,
        dt_from_unix(at_unix),
        min_elevation_deg,
    );

    let out: Vec<VisibleJs> = sats
        .into_iter()
        .map(|s| VisibleJs {
            norad_id: s.norad_id,
            name: s.name.trim().to_string(),
            elevation_deg: s.elevation_deg,
            azimuth_deg: s.azimuth_deg,
            range_km: s.range_m / 1000.0,
            doppler_hz: -s.range_rate_ms * KU_BAND_CENTER_HZ / C,
        })
        .collect();
    to_js(&out)
}

#[derive(Serialize)]
struct PassJs {
    norad_id: i32,
    name: String,
    rise_unix: f64,
    peak_unix: f64,
    set_unix: f64,
    peak_elevation_deg: f64,
    peak_azimuth_deg: f64,
    duration_s: f64,
}

#[wasm_bindgen]
pub fn passes_from_tle(
    tle_text: &str,
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    start_unix: f64,
    hours: f64,
    min_elevation_deg: f64,
    step_s: f64,
) -> Result<JsValue, JsValue> {
    let entries = parse_tle_text(tle_text);
    let passes = predict_passes_from_entries(
        &entries,
        lat_deg,
        lon_deg,
        alt_m,
        dt_from_unix(start_unix),
        hours,
        min_elevation_deg,
        step_s,
    );

    let out: Vec<PassJs> = passes
        .into_iter()
        .map(|p| PassJs {
            norad_id: p.norad_id,
            name: p.name.trim().to_string(),
            rise_unix: p.rise_time.timestamp_millis() as f64 / 1000.0,
            peak_unix: p.peak_time.timestamp_millis() as f64 / 1000.0,
            set_unix: p.set_time.timestamp_millis() as f64 / 1000.0,
            peak_elevation_deg: p.peak_elevation_deg,
            peak_azimuth_deg: p.peak_azimuth_deg,
            duration_s: p.duration_s,
        })
        .collect();
    to_js(&out)
}

// ---------------------------------------------------------------------------
// End-to-end pipeline & Monte Carlo
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct E2eJs {
    position_ecef: [f64; 3],
    true_position_ecef: [f64; 3],
    error_3d_m: f64,
    error_enu_m: [f64; 3],
    n_satellites: usize,
    tdoa_rms_ns: f64,
    solver_rms_m: f64,
    gdop: f64,
    converged: bool,
}

#[wasm_bindgen]
pub fn simulate_e2e(n_satellites: usize, snr_db: f64, seed: u32) -> Result<JsValue, JsValue> {
    let opts = PipelineOptions {
        n_satellites,
        snr_db,
        seed: seed as u64,
        ..Default::default()
    };
    let r = run_e2e_pipeline(&opts).map_err(|e| JsValue::from_str(&e.to_string()))?;

    to_js(&E2eJs {
        position_ecef: [r.position_ecef.x, r.position_ecef.y, r.position_ecef.z],
        true_position_ecef: [
            r.true_position_ecef.x,
            r.true_position_ecef.y,
            r.true_position_ecef.z,
        ],
        error_3d_m: r.error_3d_m,
        error_enu_m: [r.error_enu_m.x, r.error_enu_m.y, r.error_enu_m.z],
        n_satellites: r.n_satellites,
        tdoa_rms_ns: r.tdoa_rms_ns,
        solver_rms_m: r.solver_rms_m,
        gdop: r.gdop,
        converged: r.converged,
    })
}

#[derive(Serialize)]
struct MonteCarloJs {
    parameter_name: String,
    parameter_values: Vec<f64>,
    error_3d_mean: Vec<f64>,
    error_3d_p95: Vec<f64>,
    error_h_mean: Vec<f64>,
    error_v_mean: Vec<f64>,
    convergence_rate: Vec<f64>,
}

#[wasm_bindgen]
pub fn monte_carlo_snr(
    n_sats: usize,
    n_steps: usize,
    n_trials: usize,
    seed: u32,
) -> Result<JsValue, JsValue> {
    let r = sweep_snr(n_sats, (-5.0, 30.0), n_steps, n_trials, seed as u64);
    to_js(&MonteCarloJs {
        parameter_name: r.parameter_name,
        parameter_values: r.parameter_values,
        error_3d_mean: r.error_3d_mean,
        error_3d_p95: r.error_3d_p95,
        error_h_mean: r.error_h_mean,
        error_v_mean: r.error_v_mean,
        convergence_rate: r.convergence_rate,
    })
}

// ---------------------------------------------------------------------------
// Spectrum (Welch PSD) — heavy lifting in Rust
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct PsdJs {
    freqs_hz: Vec<f64>,
    power_db: Vec<f64>,
    rbw_hz: f64,
}

/// Compute a Welch PSD from interleaved complex IQ.
#[wasm_bindgen]
pub fn iq_psd(iq: &[f64], sample_rate: f64, nfft: usize) -> Result<JsValue, JsValue> {
    let samples = interleaved_to_complex(iq);
    let nfft = nfft.max(16).next_power_of_two();
    if samples.len() < nfft {
        return Err(JsValue::from_str(
            "not enough samples for the requested nfft",
        ));
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nfft);

    let window: Vec<f64> = (0..nfft)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (nfft - 1) as f64).cos())
        .collect();
    let win_power: f64 = window.iter().map(|w| w * w).sum();

    let step = nfft / 2;
    let mut acc = vec![0.0f64; nfft];
    let mut count = 0usize;
    let mut start = 0usize;

    while start + nfft <= samples.len() {
        let mut buf: Vec<Complex<f64>> =
            (0..nfft).map(|k| samples[start + k] * window[k]).collect();
        fft.process(&mut buf);
        for k in 0..nfft {
            acc[k] += buf[k].norm_sqr();
        }
        count += 1;
        start += step;
    }

    if count == 0 {
        return Err(JsValue::from_str("no complete FFT segments"));
    }

    let scale = 1.0 / (sample_rate * win_power * count as f64);
    let half = nfft / 2;
    let mut freqs_hz = Vec::with_capacity(nfft);
    let mut power_db = Vec::with_capacity(nfft);
    for i in 0..nfft {
        let k = (i + half) % nfft;
        freqs_hz.push((i as f64 - half as f64) * sample_rate / nfft as f64);
        power_db.push(10.0 * (acc[k] * scale + 1e-30).log10());
    }

    to_js(&PsdJs {
        freqs_hz,
        power_db,
        rbw_hz: sample_rate / nfft as f64,
    })
}

// ===========================================================================
// A. Signal analysis (IQ loader / spectrum / detector / quality / OFDM)
// ===========================================================================

#[derive(Serialize)]
struct DecodedIq {
    samples: Vec<f64>,
    n_samples: usize,
    format_name: String,
}

#[wasm_bindgen]
pub fn decode_iq(bytes: &[u8], format: &str, max_samples: usize) -> Result<JsValue, JsValue> {
    let fmt = IqFormat::from_name(format).ok_or_else(|| JsValue::from_str("unknown IQ format"))?;
    let mut samples = load_bytes(bytes, fmt).map_err(|e| JsValue::from_str(&e.to_string()))?;
    if max_samples > 0 && samples.len() > max_samples {
        samples.truncate(max_samples);
    }
    let mut interleaved = Vec::with_capacity(samples.len() * 2);
    for z in &samples {
        interleaved.push(z.re);
        interleaved.push(z.im);
    }
    to_js(&DecodedIq {
        samples: interleaved,
        n_samples: samples.len(),
        format_name: fmt.name().to_string(),
    })
}

#[derive(Serialize)]
struct WaterfallJs {
    freqs_hz: Vec<f64>,
    times_s: Vec<f64>,
    power_dbfs: Vec<f64>,
    n_freq: usize,
    n_time: usize,
    rbw_hz: f64,
}

#[wasm_bindgen]
pub fn iq_waterfall(
    iq: &[f64],
    sample_rate: f64,
    nfft: usize,
    max_time_bins: usize,
) -> Result<JsValue, JsValue> {
    let s = interleaved_to_complex(iq);
    let wf = compute_waterfall(&s, sample_rate, nfft, 0.5, None, max_time_bins)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    to_js(&WaterfallJs {
        freqs_hz: wf.freqs_hz,
        times_s: wf.times_s,
        power_dbfs: wf.power_dbfs,
        n_freq: wf.n_freq,
        n_time: wf.n_time,
        rbw_hz: wf.rbw_hz,
    })
}

#[derive(Serialize)]
struct PeakJs {
    freq_hz: f64,
    power_db: f64,
    snr_db: f64,
    bandwidth_hz: f64,
}

#[wasm_bindgen]
pub fn iq_peaks(
    iq: &[f64],
    sample_rate: f64,
    nfft: usize,
    min_snr_db: f64,
) -> Result<JsValue, JsValue> {
    let s = interleaved_to_complex(iq);
    let spec =
        compute_psd(&s, sample_rate, nfft, None).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let peaks = find_peaks(&spec, min_snr_db, 10e3, 50);
    let out: Vec<PeakJs> = peaks
        .into_iter()
        .map(|p| PeakJs {
            freq_hz: p.freq_hz,
            power_db: p.power_db,
            snr_db: p.snr_db,
            bandwidth_hz: p.bandwidth_hz,
        })
        .collect();
    to_js(&out)
}

#[derive(Serialize)]
struct IqStatsJs {
    n_samples: usize,
    mean_power_dbfs: f64,
    peak_power_dbfs: f64,
    crest_factor_db: f64,
    dc_offset_i: f64,
    dc_offset_q: f64,
    iq_imbalance: f64,
    iq_phase_error_deg: f64,
    clipping_ratio: f64,
}

#[derive(Serialize)]
struct SpectralQualityJs {
    noise_floor_db: f64,
    peak_snr_db: f64,
    spurious_free_dynamic_range_db: f64,
    occupied_bandwidth_hz: f64,
    channel_power_db: f64,
    spectral_flatness: f64,
}

#[derive(Serialize)]
struct EvmJs {
    evm_rms_percent: f64,
    evm_peak_percent: f64,
    evm_db: f64,
    n_symbols: usize,
}

#[derive(Serialize)]
struct QualityJs {
    iq: IqStatsJs,
    spectral: SpectralQualityJs,
    evm: Option<EvmJs>,
}

#[wasm_bindgen]
pub fn iq_quality(iq: &[f64], sample_rate: f64, nfft: usize) -> Result<JsValue, JsValue> {
    let s = interleaved_to_complex(iq);
    let rep = quality_report(&s, sample_rate, true, nfft)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    to_js(&QualityJs {
        iq: IqStatsJs {
            n_samples: rep.iq_stats.n_samples,
            mean_power_dbfs: rep.iq_stats.mean_power_dbfs,
            peak_power_dbfs: rep.iq_stats.peak_power_dbfs,
            crest_factor_db: rep.iq_stats.crest_factor_db,
            dc_offset_i: rep.iq_stats.dc_offset_i,
            dc_offset_q: rep.iq_stats.dc_offset_q,
            iq_imbalance: rep.iq_stats.iq_imbalance,
            iq_phase_error_deg: rep.iq_stats.iq_phase_error_deg,
            clipping_ratio: rep.iq_stats.clipping_ratio,
        },
        spectral: SpectralQualityJs {
            noise_floor_db: rep.spectral.noise_floor_db,
            peak_snr_db: rep.spectral.peak_snr_db,
            spurious_free_dynamic_range_db: rep.spectral.spurious_free_dynamic_range_db,
            occupied_bandwidth_hz: rep.spectral.occupied_bandwidth_hz,
            channel_power_db: rep.spectral.channel_power_db,
            spectral_flatness: rep.spectral.spectral_flatness,
        },
        evm: rep.evm.map(|e| EvmJs {
            evm_rms_percent: e.evm_rms_percent,
            evm_peak_percent: e.evm_peak_percent,
            evm_db: e.evm_db,
            n_symbols: e.n_symbols,
        }),
    })
}

#[derive(Serialize)]
struct DetSigJs {
    center_freq_hz: f64,
    bandwidth_hz: f64,
    power_db: f64,
    doppler_rate_hz_s: f64,
    is_starlink_candidate: bool,
    confidence: f64,
    notes: String,
}

#[derive(Serialize)]
struct DetectionJs {
    signals: Vec<DetSigJs>,
    n_candidates: usize,
}

#[wasm_bindgen]
pub fn iq_detect(
    iq: &[f64],
    sample_rate: f64,
    nfft: usize,
    min_snr_db: f64,
) -> Result<JsValue, JsValue> {
    let s = interleaved_to_complex(iq);
    let r = scan_for_starlink(&s, sample_rate, None, nfft, min_snr_db)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let signals: Vec<DetSigJs> = r
        .signals
        .into_iter()
        .map(|d| DetSigJs {
            center_freq_hz: d.center_freq_hz,
            bandwidth_hz: d.bandwidth_hz,
            power_db: d.power_db,
            doppler_rate_hz_s: d.doppler_rate_hz_s,
            is_starlink_candidate: d.is_starlink_candidate,
            confidence: d.confidence,
            notes: d.notes,
        })
        .collect();
    to_js(&DetectionJs {
        signals,
        n_candidates: r.n_candidates,
    })
}

#[derive(Serialize)]
struct OfdmJs {
    delays_s: Vec<f64>,
    correlation: Vec<f64>,
    t_symbol_s: Option<f64>,
    t_useful_s: Option<f64>,
    t_cp_s: Option<f64>,
    subcarrier_spacing_hz: Option<f64>,
    psd_spacing_hz: Option<f64>,
    peaks_s: Vec<f64>,
}

#[wasm_bindgen]
pub fn iq_ofdm(iq: &[f64], sample_rate: f64) -> Result<JsValue, JsValue> {
    let s = interleaved_to_complex(iq);
    let cp = autocorrelation_cp_detect(&s, sample_rate, None)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let params = find_symbol_duration(&cp.delays_s, &cp.correlation, 0.05);
    let nfft = s.len().min(1 << 15).next_power_of_two().max(256);
    let (_f, _p, spacing) = estimate_subcarrier_spacing_fft(&s, sample_rate, nfft)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let step = (cp.delays_s.len() / 2000).max(1);
    let delays_s: Vec<f64> = cp.delays_s.iter().step_by(step).cloned().collect();
    let correlation: Vec<f64> = cp.correlation.iter().step_by(step).cloned().collect();

    to_js(&OfdmJs {
        delays_s,
        correlation,
        t_symbol_s: params.t_symbol_s,
        t_useful_s: params.t_useful_s,
        t_cp_s: params.t_cp_s,
        subcarrier_spacing_hz: params.subcarrier_spacing_hz,
        psd_spacing_hz: spacing,
        peaks_s: params.peaks_s,
    })
}

#[derive(Serialize)]
struct DopplerExtractJs {
    times_s: Vec<f64>,
    freq_offsets_hz: Vec<f64>,
}

#[wasm_bindgen]
pub fn iq_doppler_extract(
    iq: &[f64],
    sample_rate: f64,
    window_samples: usize,
) -> Result<JsValue, JsValue> {
    let s = interleaved_to_complex(iq);
    let r = extract_doppler_fft(&s, sample_rate, window_samples, 0.5)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    to_js(&DopplerExtractJs {
        times_s: r.times_s,
        freq_offsets_hz: r.freq_offsets_hz,
    })
}

// ===========================================================================
// B. Full-state EKF & carrier phase
// ===========================================================================

#[derive(Serialize)]
struct FullEkfJs {
    position_errors: Vec<f64>,
    zwd_errors: Vec<f64>,
    vtec_errors: Vec<f64>,
    clock_errors: Vec<f64>,
    final_position_error_m: f64,
    final_zwd_error_m: f64,
    n_states: usize,
}

#[wasm_bindgen]
pub fn simulate_full_ekf(n_sats: usize, n_epochs: usize, seed: u32) -> Result<JsValue, JsValue> {
    let r = simulate_full_ekf_impl(n_sats, n_epochs, 1.0, 3.0, 0.5, seed as u64)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    to_js(&FullEkfJs {
        position_errors: r.position_errors,
        zwd_errors: r.zwd_errors,
        vtec_errors: r.vtec_errors,
        clock_errors: r.clock_errors,
        final_position_error_m: r.final_position_error_m,
        final_zwd_error_m: r.final_zwd_error_m,
        n_states: r.n_states,
    })
}

#[derive(Serialize)]
struct AmbiguityJs {
    n_sats: usize,
    n_epochs: usize,
    n_dd: usize,
    single_success: bool,
    single_correct: bool,
    single_ratio: f64,
    single_n_fixed: usize,
    multi_success: bool,
    multi_correct: bool,
    multi_ratio: f64,
    multi_float_residual_rms: f64,
    wavelength_mm: f64,
}

#[wasm_bindgen]
pub fn simulate_ambiguity(n_sats: usize, n_epochs: usize, seed: u32) -> Result<JsValue, JsValue> {
    let r = simulate_ambiguity_resolution(n_sats, n_epochs, 0.01, seed as u64)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    to_js(&AmbiguityJs {
        n_sats: r.n_sats,
        n_epochs: r.n_epochs,
        n_dd: r.n_dd,
        single_success: r.single_success,
        single_correct: r.single_correct,
        single_ratio: r.single_ratio,
        single_n_fixed: r.single_n_fixed,
        multi_success: r.multi_success,
        multi_correct: r.multi_correct,
        multi_ratio: r.multi_ratio,
        multi_float_residual_rms: r.multi_float_residual_rms,
        wavelength_mm: r.wavelength_mm,
    })
}

// ===========================================================================
// C. GNSS: troposphere / ionosphere / tomography
// ===========================================================================

#[wasm_bindgen]
pub fn troposphere_delay(
    ztd_m: f64,
    elevation_deg: f64,
    lat_deg: f64,
    doy: u32,
    zhd_fraction: f64,
) -> f64 {
    compute_slant_delay(ztd_m, elevation_deg, lat_deg, doy, zhd_fraction)
}

#[wasm_bindgen]
pub fn iono_delay(tec_tecu: f64, elevation_deg: f64, freq_hz: f64) -> f64 {
    slant_iono_delay_m(tec_tecu, elevation_deg, freq_hz)
}

#[derive(Serialize)]
struct IonexSummaryJs {
    n_maps: usize,
    interval_s: f64,
    exponent: i32,
    epochs_unix: Vec<f64>,
    n_lat: usize,
    n_lon: usize,
}

#[wasm_bindgen]
pub fn ionex_summary(text: &str) -> Result<JsValue, JsValue> {
    let p = parse_ionex_text(text);
    let first = p.maps.first();
    to_js(&IonexSummaryJs {
        n_maps: p.maps.len(),
        interval_s: p.interval_s,
        exponent: p.exponent,
        epochs_unix: p.maps.iter().map(|m| m.epoch_unix).collect(),
        n_lat: first.map(|m| m.n_lat).unwrap_or(0),
        n_lon: first.map(|m| m.n_lon).unwrap_or(0),
    })
}

#[wasm_bindgen]
pub fn ionex_tec_at(text: &str, lat_deg: f64, lon_deg: f64, t_unix: f64) -> f64 {
    let p = parse_ionex_text(text);
    interpolate_tec(&p, lat_deg, lon_deg, t_unix)
}

#[derive(Serialize)]
struct TomographyJs {
    rms_error_ppm: f64,
    correlation: f64,
    n_stations: usize,
    n_observations: usize,
    n_lat: usize,
    n_lon: usize,
    n_layers: usize,
    true_field: Vec<f64>,
    solved_field: Vec<f64>,
}

#[wasm_bindgen]
pub fn tomography_simulate(
    n_stations: usize,
    n_satellites: usize,
    n_horizontal: usize,
    noise_m: f64,
    extent_deg: f64,
    damping: f64,
    seed: u32,
) -> Result<JsValue, JsValue> {
    let r = simulate_tomography(
        59.92,
        10.79,
        n_stations,
        n_satellites,
        n_horizontal,
        noise_m,
        extent_deg,
        damping,
        seed as u64,
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))?;

    to_js(&TomographyJs {
        rms_error_ppm: r.rms_error_ppm,
        correlation: r.correlation,
        n_stations: r.n_stations,
        n_observations: r.n_observations,
        n_lat: r.grid.n_lat(),
        n_lon: r.grid.n_lon(),
        n_layers: r.grid.n_layers(),
        true_field: r.true_field,
        solved_field: r.solved_field,
    })
}

// ===========================================================================
// D. 3D constellation frames
// ===========================================================================

#[derive(Serialize)]
struct ConstellationJs {
    names: Vec<String>,
    frames: Vec<Vec<f64>>,
    times_unix: Vec<f64>,
    n_sats: usize,
}

#[wasm_bindgen]
pub fn constellation_frames(
    tle_text: &str,
    start_unix: f64,
    step_s: f64,
    n_frames: usize,
) -> Result<JsValue, JsValue> {
    let entries = parse_tle_text(tle_text);
    let mut names = Vec::new();
    let mut sats = Vec::new();
    for (name, l1, l2) in &entries {
        if let Ok(sat) = create_satellite(l1, l2) {
            names.push(name.trim().to_string());
            sats.push(sat);
        }
    }
    if sats.is_empty() {
        return Err(JsValue::from_str("no valid TLE entries"));
    }

    let mut frames = Vec::with_capacity(n_frames);
    let mut times_unix = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let t_unix = start_unix + f as f64 * step_s;
        let dt = dt_from_unix(t_unix);
        let mut frame = Vec::with_capacity(sats.len() * 3);
        for sat in &sats {
            match propagate(sat, dt) {
                Ok((p, _)) => {
                    frame.push(p.x / 1000.0);
                    frame.push(p.y / 1000.0);
                    frame.push(p.z / 1000.0);
                }
                Err(_) => frame.extend_from_slice(&[0.0, 0.0, 0.0]),
            }
        }
        frames.push(frame);
        times_unix.push(t_unix);
    }

    to_js(&ConstellationJs {
        names,
        frames,
        times_unix,
        n_sats: sats.len(),
    })
}

// ===========================================================================
// Product-facing high-level API
// ===========================================================================

#[derive(Serialize)]
struct LocalizeJs {
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    true_lat_deg: f64,
    true_lon_deg: f64,
    true_alt_m: f64,
    error_3d_m: f64,
    error_h_m: f64,
    error_v_m: f64,
    // Headline horizontal 95% radius, plus the underlying 1-sigma values.
    accuracy_m: f64,
    accuracy_h_m: f64,
    accuracy_v_m: f64,
    accuracy_95_m: f64,
    variance_factor: f64,
    quality: String,
    suggestions: Vec<String>,
    n_sats_used: usize,
    n_sats_total: usize,
    gdop: f64,
    tdoa_rms_ns: f64,
    converged: bool,
}

/// One-call localization demo: coordinates + scenario -> position + accuracy.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn localize_demo(
    rover_lat: f64,
    rover_lon: f64,
    rover_alt: f64,
    ref_lat: f64,
    ref_lon: f64,
    ref_alt: f64,
    n_sats: usize,
    snr_db: f64,
    seed: u32,
) -> Result<JsValue, JsValue> {
    let opts = PipelineOptions {
        rover_lat,
        rover_lon,
        rover_alt,
        ref_lat,
        ref_lon,
        ref_alt,
        n_satellites: n_sats,
        snr_db,
        seed: seed as u64,
        ..Default::default()
    };
    let r = run_e2e_pipeline(&opts).map_err(|e| JsValue::from_str(&e.to_string()))?;

    let (lat, lon, alt) = ecef_to_geodetic(r.position_ecef.x, r.position_ecef.y, r.position_ecef.z);
    let (tlat, tlon, talt) = ecef_to_geodetic(
        r.true_position_ecef.x,
        r.true_position_ecef.y,
        r.true_position_ecef.z,
    );

    to_js(&LocalizeJs {
        lat_deg: lat,
        lon_deg: lon,
        alt_m: alt,
        true_lat_deg: tlat,
        true_lon_deg: tlon,
        true_alt_m: talt,
        error_3d_m: r.error_3d_m,
        error_h_m: r.error_h_m,
        error_v_m: r.error_v_m,
        accuracy_m: r.accuracy_m,
        accuracy_h_m: r.accuracy_h_m,
        accuracy_v_m: r.accuracy_v_m,
        accuracy_95_m: r.accuracy_95_m,
        variance_factor: r.variance_factor,
        quality: r.quality,
        suggestions: r.suggestions,
        n_sats_used: r.n_satellites_used,
        n_sats_total: r.n_satellites,
        gdop: r.gdop,
        tdoa_rms_ns: r.tdoa_rms_ns,
        converged: r.converged,
    })
}
