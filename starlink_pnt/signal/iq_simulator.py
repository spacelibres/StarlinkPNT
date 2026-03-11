"""Realistic Starlink OFDM IQ signal simulator.

Generates synthetic IQ recordings that mimic real Starlink Ku-band signals:
- OFDM waveform with configurable FFT size, CP length, subcarrier spacing
- Doppler shift (time-varying, from orbital model)
- Propagation delay (range-dependent)
- Additive white Gaussian noise (configurable SNR)
- Two-station simulation for TDOA testing

Starlink OFDM parameters (estimated from public analysis):
- Subcarrier spacing: ~240 kHz (Ku-band)
- FFT size: 512 or 1024
- CP: ~1/8 of symbol (cyclic prefix)
- Bandwidth: ~240 MHz per channel (we capture subset via LNB+SDR)
"""

import numpy as np
from dataclasses import dataclass
from ..core import C, KU_BAND_CENTER_HZ


@dataclass
class OfdmConfig:
    """OFDM signal configuration."""
    n_fft: int = 512               # FFT size (subcarriers)
    n_used: int = 400              # Used subcarriers (rest guard)
    cp_length: int = 64            # Cyclic prefix samples
    n_symbols: int = 14            # Symbols per slot
    sample_rate: float = 56e6      # After LNB downconversion [S/s]
    snr_db: float = 10.0           # Signal-to-noise ratio [dB]
    center_freq_hz: float = KU_BAND_CENTER_HZ

    @property
    def symbol_samples(self) -> int:
        return self.n_fft + self.cp_length

    @property
    def subcarrier_spacing_hz(self) -> float:
        return self.sample_rate / self.n_fft

    @property
    def symbol_duration_s(self) -> float:
        return self.symbol_samples / self.sample_rate

    @property
    def useful_duration_s(self) -> float:
        return self.n_fft / self.sample_rate


def generate_ofdm_symbol(config: OfdmConfig, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate one OFDM symbol (CP + IFFT of random QPSK subcarriers).

    Returns:
        Complex64 array of length (n_fft + cp_length).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Random QPSK data on used subcarriers
    freq_domain = np.zeros(config.n_fft, dtype=np.complex128)
    guard_start = (config.n_fft - config.n_used) // 2
    guard_end = guard_start + config.n_used

    # QPSK: (±1 ± 1j) / √2
    qpsk = (rng.choice([-1, 1], config.n_used) + 1j * rng.choice([-1, 1], config.n_used)) / np.sqrt(2)
    freq_domain[guard_start:guard_end] = qpsk

    # IFFT → time domain
    time_domain = np.fft.ifft(freq_domain) * np.sqrt(config.n_fft)

    # Add cyclic prefix
    cp = time_domain[-config.cp_length:]
    symbol = np.concatenate([cp, time_domain])

    return symbol.astype(np.complex64)


def generate_ofdm_frame(
    config: OfdmConfig,
    n_symbols: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a frame of OFDM symbols.

    Returns:
        Complex64 array of concatenated symbols.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_symbols is None:
        n_symbols = config.n_symbols

    symbols = [generate_ofdm_symbol(config, rng) for _ in range(n_symbols)]
    return np.concatenate(symbols)


def apply_doppler(
    signal: np.ndarray,
    sample_rate: float,
    doppler_hz: float | np.ndarray,
) -> np.ndarray:
    """Apply Doppler frequency shift to IQ signal.

    Args:
        signal: Complex IQ samples.
        sample_rate: Sample rate [Hz].
        doppler_hz: Constant or time-varying Doppler shift [Hz].

    Returns:
        Doppler-shifted signal.
    """
    n = len(signal)
    t = np.arange(n) / sample_rate

    if isinstance(doppler_hz, np.ndarray):
        # Interpolate to match signal length
        doppler_interp = np.interp(
            np.linspace(0, 1, n),
            np.linspace(0, 1, len(doppler_hz)),
            doppler_hz,
        )
        # Cumulative phase from time-varying frequency
        phase = 2 * np.pi * np.cumsum(doppler_interp) / sample_rate
    else:
        phase = 2 * np.pi * doppler_hz * t

    return (signal * np.exp(1j * phase)).astype(np.complex64)


def apply_delay(
    signal: np.ndarray,
    sample_rate: float,
    delay_s: float,
) -> np.ndarray:
    """Apply fractional sample delay via frequency-domain phase shift.

    Args:
        signal: Complex IQ samples.
        sample_rate: Sample rate [Hz].
        delay_s: Propagation delay [s] (can be fractional samples).

    Returns:
        Delayed signal.
    """
    n = len(signal)
    freqs = np.fft.fftfreq(n, 1.0 / sample_rate)
    S = np.fft.fft(signal)
    S *= np.exp(-2j * np.pi * freqs * delay_s)
    return np.fft.ifft(S).astype(np.complex64)


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Add complex AWGN to signal at specified SNR.

    Args:
        signal: Complex IQ signal.
        snr_db: Target SNR [dB].
        rng: Random generator.

    Returns:
        Noisy signal.
    """
    if rng is None:
        rng = np.random.default_rng()

    sig_power = np.mean(np.abs(signal)**2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (rng.standard_normal(len(signal)) + 1j * rng.standard_normal(len(signal)))
    return (signal + noise).astype(np.complex64)


def simulate_two_station_iq(
    config: OfdmConfig,
    duration_s: float = 0.01,
    range_a_m: float = 550e3,
    range_b_m: float = 555e3,
    doppler_a_hz: float = 50e3,
    doppler_b_hz: float = 45e3,
    snr_a_db: float = 10.0,
    snr_b_db: float = 10.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simulate IQ recordings at two stations observing same satellite.

    The SAME transmitted signal is received at both stations with
    different delays and Doppler shifts.

    Args:
        config: OFDM configuration.
        duration_s: Recording duration [s].
        range_a_m: Range satellite → station A [m].
        range_b_m: Range satellite → station B [m].
        doppler_a_hz: Doppler at station A [Hz].
        doppler_b_hz: Doppler at station B [Hz].
        snr_a_db: SNR at station A [dB].
        snr_b_db: SNR at station B [dB].
        seed: RNG seed for reproducibility.

    Returns:
        iq_a: IQ samples at station A.
        iq_b: IQ samples at station B.
        true_tdoa_s: True TDOA (B-A) [s].
    """
    rng = np.random.default_rng(seed)

    # Generate enough OFDM frames to cover duration
    n_samples = int(duration_s * config.sample_rate)
    n_symbols = int(np.ceil(n_samples / config.symbol_samples)) + 1

    # Transmitted signal (same for both stations)
    tx_signal = generate_ofdm_frame(config, n_symbols=n_symbols, rng=rng)
    tx_signal = tx_signal[:n_samples + 10000]  # Extra for delay shift

    # Propagation delays
    delay_a_s = range_a_m / C
    delay_b_s = range_b_m / C
    true_tdoa_s = delay_b_s - delay_a_s

    # Station A: delay + Doppler + noise
    iq_a = apply_delay(tx_signal, config.sample_rate, delay_a_s)
    iq_a = apply_doppler(iq_a, config.sample_rate, doppler_a_hz)
    iq_a = add_awgn(iq_a, snr_a_db, rng)[:n_samples]

    # Station B: delay + Doppler + noise (independent noise)
    iq_b = apply_delay(tx_signal, config.sample_rate, delay_b_s)
    iq_b = apply_doppler(iq_b, config.sample_rate, doppler_b_hz)
    iq_b = add_awgn(iq_b, snr_b_db, rng)[:n_samples]

    return iq_a, iq_b, true_tdoa_s


def simulate_multi_satellite_scenario(
    n_satellites: int = 8,
    station_a_ecef: np.ndarray | None = None,
    station_b_ecef: np.ndarray | None = None,
    config: OfdmConfig | None = None,
    duration_per_sat_s: float = 0.001,
    snr_db: float = 10.0,
    seed: int = 42,
) -> list[dict]:
    """Simulate full multi-satellite TDOA scenario.

    Returns list of dicts: {iq_a, iq_b, true_tdoa_s, sat_ecef, doppler_a, doppler_b}
    """
    from ..core import EARTH_RADIUS_M, STARLINK_ALTITUDE_M

    if config is None:
        config = OfdmConfig(snr_db=snr_db)
    if station_a_ecef is None:
        # Oslo-ish
        station_a_ecef = np.array([3172870.0, 604208.0, 5481574.0])
    if station_b_ecef is None:
        # ~30 km away
        station_b_ecef = station_a_ecef + np.array([15000, 15000, 0])

    rng = np.random.default_rng(seed)
    r_orbit = EARTH_RADIUS_M + STARLINK_ALTITUDE_M
    results = []

    for i in range(n_satellites):
        # Random satellite on orbital shell
        theta = rng.uniform(0, 2 * np.pi)
        phi = rng.uniform(-0.4, 0.4) + np.arctan2(station_a_ecef[2],
                          np.sqrt(station_a_ecef[0]**2 + station_a_ecef[1]**2))
        sat_ecef = np.array([
            r_orbit * np.cos(phi) * np.cos(theta),
            r_orbit * np.cos(phi) * np.sin(theta),
            r_orbit * np.sin(phi),
        ])

        range_a = float(np.linalg.norm(sat_ecef - station_a_ecef))
        range_b = float(np.linalg.norm(sat_ecef - station_b_ecef))

        # Approximate Doppler from orbital velocity projection
        doppler_a = rng.uniform(-200e3, 200e3)
        doppler_b = doppler_a + rng.uniform(-5e3, 5e3)  # Similar but slightly different

        iq_a, iq_b, true_tdoa = simulate_two_station_iq(
            config,
            duration_s=duration_per_sat_s,
            range_a_m=range_a,
            range_b_m=range_b,
            doppler_a_hz=doppler_a,
            doppler_b_hz=doppler_b,
            snr_a_db=snr_db,
            snr_b_db=snr_db,
            seed=seed + i,
        )

        results.append({
            "satellite_idx": i,
            "satellite_ecef": sat_ecef,
            "iq_a": iq_a,
            "iq_b": iq_b,
            "true_tdoa_s": true_tdoa,
            "range_a_m": range_a,
            "range_b_m": range_b,
            "doppler_a_hz": doppler_a,
            "doppler_b_hz": doppler_b,
        })

    return results
