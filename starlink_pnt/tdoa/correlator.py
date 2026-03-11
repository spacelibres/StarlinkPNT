"""Cross-correlation engine for TDOA measurement between stations.

Core technique: cross-correlate IQ signals from two stations observing
the same satellite → peak location = time difference of arrival.
"""

import numpy as np


def cross_correlate_tdoa(
    iq_a: np.ndarray,
    iq_b: np.ndarray,
    sample_rate: float,
    max_lag_samples: int | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute TDOA between two IQ recordings via cross-correlation.

    Args:
        iq_a: IQ samples from station A.
        iq_b: IQ samples from station B.
        sample_rate: Sample rate [Hz] (must be same for both).
        max_lag_samples: Maximum lag to search. None = full range.

    Returns:
        tdoa_s: Time difference of arrival [s] (positive = signal arrives at B later).
        peak_snr: SNR of correlation peak [dB].
        lags_s: Lag axis [s].
        correlation: Normalized correlation magnitude.
    """
    n = min(len(iq_a), len(iq_b))
    iq_a = iq_a[:n]
    iq_b = iq_b[:n]

    # FFT-based cross-correlation (much faster than direct)
    nfft = _next_power_of_2(2 * n - 1)
    A = np.fft.fft(iq_a, nfft)
    B = np.fft.fft(iq_b, nfft)
    xcorr = np.fft.ifft(A * np.conj(B))
    xcorr = np.abs(xcorr)

    # Arrange lags: negative, zero, positive
    xcorr = np.fft.fftshift(xcorr)
    lags = np.arange(-nfft // 2, nfft // 2) / sample_rate

    # Limit search range
    if max_lag_samples is not None:
        center = nfft // 2
        lo = max(0, center - max_lag_samples)
        hi = min(nfft, center + max_lag_samples)
        xcorr_search = xcorr[lo:hi]
        lags_search = lags[lo:hi]
    else:
        xcorr_search = xcorr
        lags_search = lags

    # Find peak with parabolic interpolation
    peak_idx = np.argmax(xcorr_search)
    tdoa_coarse = lags_search[peak_idx]

    # Parabolic interpolation for sub-sample accuracy
    if 1 <= peak_idx < len(xcorr_search) - 1:
        y0 = xcorr_search[peak_idx - 1]
        y1 = xcorr_search[peak_idx]
        y2 = xcorr_search[peak_idx + 1]
        delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        tdoa_s = tdoa_coarse + delta / sample_rate
    else:
        tdoa_s = tdoa_coarse

    # Peak SNR
    noise_floor = np.median(xcorr_search)
    peak_val = xcorr_search[peak_idx]
    peak_snr = 10 * np.log10(peak_val / noise_floor) if noise_floor > 0 else 0.0

    return tdoa_s, peak_snr, lags_search, xcorr_search


def cross_correlate_multi_satellite(
    iq_a: np.ndarray,
    iq_b: np.ndarray,
    sample_rate: float,
    window_samples: int = 65536,
    step_samples: int = 32768,
    max_lag_samples: int = 10000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding-window TDOA measurement over time.

    Returns:
        times_s: Center time of each window [s].
        tdoas_s: TDOA per window [s].
        snrs_db: Peak SNR per window [dB].
    """
    n = min(len(iq_a), len(iq_b))
    n_windows = (n - window_samples) // step_samples + 1

    times_s = np.zeros(n_windows)
    tdoas_s = np.zeros(n_windows)
    snrs_db = np.zeros(n_windows)

    for i in range(n_windows):
        start = i * step_samples
        end = start + window_samples
        times_s[i] = (start + window_samples / 2) / sample_rate

        seg_a = iq_a[start:end]
        seg_b = iq_b[start:end]

        tdoa, snr, _, _ = cross_correlate_tdoa(seg_a, seg_b, sample_rate, max_lag_samples)
        tdoas_s[i] = tdoa
        snrs_db[i] = snr

    return times_s, tdoas_s, snrs_db


def tdoa_to_range_difference(tdoa_s: float) -> float:
    """Convert TDOA [s] to range difference [m]."""
    from ..core import C
    return tdoa_s * C


def simulate_tdoa(
    station_a_ecef: np.ndarray,
    station_b_ecef: np.ndarray,
    satellite_ecef: np.ndarray,
    clock_noise_s: float = 5e-9,  # 5 ns clock noise
    measurement_noise_s: float = 1e-9,  # 1 ns measurement noise
) -> float:
    """Simulate a TDOA measurement for testing.

    Returns TDOA [s] with realistic noise.
    """
    from ..core import C

    range_a = np.linalg.norm(satellite_ecef - station_a_ecef)
    range_b = np.linalg.norm(satellite_ecef - station_b_ecef)

    true_tdoa = (range_a - range_b) / C

    noise = np.random.randn() * np.sqrt(clock_noise_s**2 + measurement_noise_s**2)
    return true_tdoa + noise


def _next_power_of_2(n: int) -> int:
    """Next power of 2 >= n."""
    return 1 << (n - 1).bit_length()
