//! Realistic Starlink OFDM IQ signal simulator.

use nalgebra::Vector3;
use num_complex::Complex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rustfft::FftPlanner;

use crate::core::{C, EARTH_RADIUS_M, KU_BAND_CENTER_HZ, STARLINK_ALTITUDE_M};

/// OFDM signal configuration.
#[derive(Debug, Clone)]
pub struct OfdmConfig {
    pub n_fft: usize,
    pub n_used: usize,
    pub cp_length: usize,
    pub n_symbols: usize,
    pub sample_rate: f64,
    pub snr_db: f64,
    pub center_freq_hz: f64,
}

impl Default for OfdmConfig {
    fn default() -> Self {
        Self {
            n_fft: 512,
            n_used: 400,
            cp_length: 64,
            n_symbols: 14,
            sample_rate: 56e6,
            snr_db: 10.0,
            center_freq_hz: KU_BAND_CENTER_HZ,
        }
    }
}

impl OfdmConfig {
    pub fn symbol_samples(&self) -> usize {
        self.n_fft + self.cp_length
    }

    pub fn subcarrier_spacing_hz(&self) -> f64 {
        self.sample_rate / self.n_fft as f64
    }

    pub fn symbol_duration_s(&self) -> f64 {
        self.symbol_samples() as f64 / self.sample_rate
    }

    pub fn useful_duration_s(&self) -> f64 {
        self.n_fft as f64 / self.sample_rate
    }
}

/// Generate one OFDM symbol (CP + IFFT of random QPSK subcarriers).
pub fn generate_ofdm_symbol(config: &OfdmConfig, rng: &mut StdRng) -> Vec<Complex<f64>> {
    let mut freq = vec![Complex::new(0.0, 0.0); config.n_fft];
    let guard_start = (config.n_fft - config.n_used) / 2;
    let s = 1.0 / 2.0f64.sqrt();

    for k in 0..config.n_used {
        let i = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
        let q = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
        freq[guard_start + k] = Complex::new(i * s, q * s);
    }

    let mut planner = FftPlanner::<f64>::new();
    let ifft = planner.plan_fft_inverse(config.n_fft);
    ifft.process(&mut freq);

    // Normalize the inverse FFT: unnormalized_ifft / sqrt(N).
    let scale = (config.n_fft as f64).sqrt();
    let time: Vec<Complex<f64>> = freq.iter().map(|z| z / scale).collect();

    let mut symbol = Vec::with_capacity(config.symbol_samples());
    if config.cp_length > 0 {
        symbol.extend_from_slice(&time[config.n_fft - config.cp_length..]);
    }
    symbol.extend_from_slice(&time);
    symbol
}

/// Generate a frame of OFDM symbols.
pub fn generate_ofdm_frame(
    config: &OfdmConfig,
    n_symbols: Option<usize>,
    rng: &mut StdRng,
) -> Vec<Complex<f64>> {
    let count = n_symbols.unwrap_or(config.n_symbols);
    let mut out = Vec::with_capacity(count * config.symbol_samples());
    for _ in 0..count {
        out.extend(generate_ofdm_symbol(config, rng));
    }
    out
}

/// Apply a constant Doppler frequency shift to an IQ signal.
pub fn apply_doppler(
    signal: &[Complex<f64>],
    sample_rate: f64,
    doppler_hz: f64,
) -> Vec<Complex<f64>> {
    signal
        .iter()
        .enumerate()
        .map(|(n, z)| {
            let phase = 2.0 * std::f64::consts::PI * doppler_hz * n as f64 / sample_rate;
            z * Complex::from_polar(1.0, phase)
        })
        .collect()
}

/// Apply fractional sample delay via frequency-domain phase shift.
pub fn apply_delay(signal: &[Complex<f64>], sample_rate: f64, delay_s: f64) -> Vec<Complex<f64>> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }

    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);

    let mut buf = signal.to_vec();
    fwd.process(&mut buf);

    for (k, value) in buf.iter_mut().enumerate() {
        let freq = if k <= n / 2 {
            k as f64
        } else {
            k as f64 - n as f64
        } * sample_rate
            / n as f64;
        let phase = -2.0 * std::f64::consts::PI * freq * delay_s;
        *value *= Complex::from_polar(1.0, phase);
    }

    inv.process(&mut buf);
    let scale = 1.0 / n as f64;
    buf.iter().map(|z| z * scale).collect()
}

/// Add complex AWGN to signal at specified SNR.
pub fn add_awgn(signal: &[Complex<f64>], snr_db: f64, rng: &mut StdRng) -> Vec<Complex<f64>> {
    let sig_power = signal.iter().map(|z| z.norm_sqr()).sum::<f64>() / signal.len().max(1) as f64;
    let noise_power = sig_power / 10.0f64.powf(snr_db / 10.0);
    let sigma = (noise_power / 2.0).sqrt();

    signal
        .iter()
        .map(|z| {
            let nr: f64 = rng.sample(StandardNormal);
            let ni: f64 = rng.sample(StandardNormal);
            z + Complex::new(nr, ni) * sigma
        })
        .collect()
}

/// Simulate IQ recordings at two stations observing the same satellite.
///
/// Returns (iq_a, iq_b, true_tdoa_s) where `true_tdoa_s` uses the same
/// (rover - reference) sign convention as the correlator and solver.
pub fn simulate_two_station_iq(
    config: &OfdmConfig,
    duration_s: f64,
    range_a_m: f64,
    range_b_m: f64,
    doppler_a_hz: f64,
    doppler_b_hz: f64,
    snr_a_db: f64,
    snr_b_db: f64,
    seed: u64,
) -> (Vec<Complex<f64>>, Vec<Complex<f64>>, f64) {
    let mut rng = StdRng::seed_from_u64(seed);

    let delay_a_s = range_a_m / C;
    let delay_b_s = range_b_m / C;
    // Correlator returns (range_a - range_b) / C; keep the same convention.
    let true_tdoa_s = (range_a_m - range_b_m) / C;

    // Only the differential delay matters. Dropping the common integer part
    // keeps the transmit signal short, and slicing after the larger delay
    // keeps the circular wrap of `apply_delay` out of both recordings.
    let delay_a = delay_a_s * config.sample_rate;
    let delay_b = delay_b_s * config.sample_rate;
    let base = delay_a.min(delay_b).floor();
    let lead = (delay_a.max(delay_b) - base).ceil() as usize + 1;

    let n_samples = (duration_s * config.sample_rate) as usize;
    let n_symbols = (n_samples + lead).div_ceil(config.symbol_samples()) + 1;

    let mut tx_signal = generate_ofdm_frame(config, Some(n_symbols), &mut rng);
    tx_signal.truncate(n_samples + lead + 1);

    let mut iq_a = apply_delay(
        &tx_signal,
        config.sample_rate,
        (delay_a - base) / config.sample_rate,
    );
    iq_a = iq_a[lead..lead + n_samples].to_vec();
    let mut iq_b = apply_delay(
        &tx_signal,
        config.sample_rate,
        (delay_b - base) / config.sample_rate,
    );
    iq_b = iq_b[lead..lead + n_samples].to_vec();

    iq_a = apply_doppler(&iq_a, config.sample_rate, doppler_a_hz);
    iq_a = add_awgn(&iq_a, snr_a_db, &mut rng);

    iq_b = apply_doppler(&iq_b, config.sample_rate, doppler_b_hz);
    iq_b = add_awgn(&iq_b, snr_b_db, &mut rng);

    (iq_a, iq_b, true_tdoa_s)
}

/// One simulated satellite in a multi-satellite TDOA scenario.
pub struct SatelliteScenario {
    pub satellite_idx: usize,
    pub satellite_ecef: Vector3<f64>,
    pub iq_a: Vec<Complex<f64>>,
    pub iq_b: Vec<Complex<f64>>,
    pub true_tdoa_s: f64,
    pub range_a_m: f64,
    pub range_b_m: f64,
    pub doppler_a_hz: f64,
    pub doppler_b_hz: f64,
}

/// Simulate a full multi-satellite TDOA scenario.
pub fn simulate_multi_satellite_scenario(
    n_satellites: usize,
    station_a_ecef: Option<Vector3<f64>>,
    station_b_ecef: Option<Vector3<f64>>,
    config: Option<OfdmConfig>,
    duration_per_sat_s: f64,
    snr_db: f64,
    seed: u64,
) -> Vec<SatelliteScenario> {
    let config = config.unwrap_or(OfdmConfig {
        snr_db,
        ..Default::default()
    });
    let station_a = station_a_ecef.unwrap_or_else(|| Vector3::new(3172870.0, 604208.0, 5481574.0));
    let station_b =
        station_b_ecef.unwrap_or_else(|| station_a + Vector3::new(15000.0, 15000.0, 0.0));

    let mut rng = StdRng::seed_from_u64(seed);
    let r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;
    let base_phi = station_a
        .z
        .atan2((station_a.x * station_a.x + station_a.y * station_a.y).sqrt());

    let mut results = Vec::with_capacity(n_satellites);
    for i in 0..n_satellites {
        let theta: f64 = rng.gen_range(0.0..2.0 * std::f64::consts::PI);
        let phi: f64 = rng.gen_range(-0.4..0.4) + base_phi;
        let sat_ecef = Vector3::new(
            r_orbit * phi.cos() * theta.cos(),
            r_orbit * phi.cos() * theta.sin(),
            r_orbit * phi.sin(),
        );

        let range_a = (sat_ecef - station_a).norm();
        let range_b = (sat_ecef - station_b).norm();

        let doppler_a: f64 = rng.gen_range(-200e3..200e3);
        let doppler_b: f64 = doppler_a + rng.gen_range(-5e3..5e3);

        let (iq_a, iq_b, true_tdoa) = simulate_two_station_iq(
            &config,
            duration_per_sat_s,
            range_a,
            range_b,
            doppler_a,
            doppler_b,
            snr_db,
            snr_db,
            seed + i as u64,
        );

        results.push(SatelliteScenario {
            satellite_idx: i,
            satellite_ecef: sat_ecef,
            iq_a,
            iq_b,
            true_tdoa_s: true_tdoa,
            range_a_m: range_a,
            range_b_m: range_b,
            doppler_a_hz: doppler_a,
            doppler_b_hz: doppler_b,
        });
    }

    results
}
