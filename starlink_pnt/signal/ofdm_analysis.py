"""Blind OFDM analysis: extract signal parameters without knowing the standard.

Key technique: autocorrelation reveals T_u + T_CP (symbol timing) because
Cyclic Prefix is a copy of the end of each symbol → periodic correlation peak.
"""

import numpy as np
from scipy import signal as sp_signal


def autocorrelation_cp_detect(
    iq: np.ndarray,
    sample_rate: float,
    max_delay_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect OFDM Cyclic Prefix using autocorrelation.

    The CP is a copy of the end of the useful symbol, so autocorrelation
    at lag = T_u (useful symbol duration) produces a peak.

    Returns (delays_s, correlation_magnitude).
    """
    n = len(iq)
    if max_delay_samples is None:
        # Search up to 200 μs (covers typical OFDM symbol durations)
        max_delay_samples = int(200e-6 * sample_rate)
    max_delay_samples = min(max_delay_samples, n // 2)

    # Sliding correlation: R(d) = Σ iq[n] * conj(iq[n+d])
    # Average over a large segment for noise reduction
    segment_len = min(n - max_delay_samples, int(10e-3 * sample_rate))  # Up to 10 ms

    delays = np.arange(1, max_delay_samples)
    correlation = np.zeros(len(delays))

    iq_segment = iq[:segment_len]
    power = np.sum(np.abs(iq_segment) ** 2)

    for i, d in enumerate(delays):
        shifted = iq[d : d + segment_len]
        correlation[i] = np.abs(np.sum(iq_segment * np.conj(shifted))) / power

    delays_s = delays / sample_rate
    return delays_s, correlation


def find_symbol_duration(
    delays_s: np.ndarray,
    correlation: np.ndarray,
    min_prominence: float = 0.05,
) -> dict:
    """Find OFDM symbol parameters from autocorrelation peaks.

    Returns dict with:
        - t_symbol_s: Total symbol duration (T_u + T_CP)
        - t_useful_s: Useful symbol duration (T_u) — location of first major peak
        - t_cp_s: Cyclic prefix duration (T_CP = T_symbol - T_u)
        - subcarrier_spacing_hz: Δf = 1/T_u
        - peaks: All detected peak positions
    """
    # Find peaks in correlation
    peak_indices, properties = sp_signal.find_peaks(
        correlation,
        prominence=min_prominence,
        distance=int(len(delays_s) * 0.01),  # Min distance between peaks
    )

    if len(peak_indices) == 0:
        return {
            "t_symbol_s": None,
            "t_useful_s": None,
            "t_cp_s": None,
            "subcarrier_spacing_hz": None,
            "peaks": [],
        }

    # First significant peak → T_u (useful symbol duration)
    # The CP correlation peak is at delay = T_u
    t_u = delays_s[peak_indices[0]]

    # Look for periodic structure: peaks at T_u, 2*T_u, 3*T_u...
    # This confirms OFDM structure
    if len(peak_indices) >= 2:
        peak_times = delays_s[peak_indices]
        # Estimate symbol period from peak spacing
        diffs = np.diff(peak_times)
        t_symbol = float(np.median(diffs)) if len(diffs) > 0 else t_u
    else:
        t_symbol = t_u

    t_cp = t_symbol - t_u if t_symbol > t_u else 0.0
    subcarrier_spacing = 1.0 / t_u if t_u > 0 else None

    return {
        "t_symbol_s": t_symbol,
        "t_useful_s": t_u,
        "t_cp_s": t_cp,
        "subcarrier_spacing_hz": subcarrier_spacing,
        "peaks": delays_s[peak_indices].tolist(),
    }


def estimate_subcarrier_spacing_fft(
    iq: np.ndarray,
    sample_rate: float,
    nfft: int = 2**18,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Estimate OFDM subcarrier spacing from power spectrum periodicity.

    OFDM has equally-spaced subcarriers → PSD shows periodicity at Δf.

    Returns (freqs_hz, psd_db, estimated_spacing_hz).
    """
    # High-resolution PSD
    f, psd = sp_signal.welch(iq, fs=sample_rate, nperseg=nfft, return_onesided=False)
    f = np.fft.fftshift(f)
    psd = np.fft.fftshift(psd)
    psd_db = 10 * np.log10(psd + 1e-30)

    # Autocorrelation of PSD → periodicity at Δf
    psd_linear = psd / np.max(psd)
    psd_ac = np.correlate(psd_linear, psd_linear, mode="full")
    psd_ac = psd_ac[len(psd_ac) // 2 :]
    psd_ac = psd_ac / psd_ac[0]

    # Find first peak (skip DC)
    min_idx = max(1, int(1e3 / (f[1] - f[0])))  # Skip below 1 kHz
    if min_idx < len(psd_ac) - 1:
        peaks, _ = sp_signal.find_peaks(psd_ac[min_idx:], prominence=0.01)
        if len(peaks) > 0:
            spacing_bins = peaks[0] + min_idx
            spacing_hz = spacing_bins * (f[1] - f[0])
            return f, psd_db, spacing_hz

    return f, psd_db, None


def detect_frame_boundaries(
    iq: np.ndarray,
    sample_rate: float,
    symbol_duration_s: float,
    threshold_db: float = 3.0,
) -> np.ndarray:
    """Detect OFDM frame boundaries by power envelope analysis.

    Frames typically have preamble sequences or gaps that create
    power transitions.

    Returns array of boundary times [s].
    """
    # Compute power envelope
    symbol_samples = int(symbol_duration_s * sample_rate)
    n_symbols = len(iq) // symbol_samples

    power_per_symbol = np.zeros(n_symbols)
    for i in range(n_symbols):
        segment = iq[i * symbol_samples : (i + 1) * symbol_samples]
        power_per_symbol[i] = np.mean(np.abs(segment) ** 2)

    power_db = 10 * np.log10(power_per_symbol + 1e-30)
    mean_power_db = np.median(power_db)

    # Detect significant power transitions
    diff_power = np.abs(np.diff(power_db))
    boundary_indices = np.where(diff_power > threshold_db)[0]

    boundary_times = boundary_indices * symbol_duration_s
    return boundary_times
