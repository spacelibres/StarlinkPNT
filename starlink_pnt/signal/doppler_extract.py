"""Doppler extraction from IQ recordings.

Measures frequency shift over time by tracking spectral peak or
using short-time cross-correlation with carrier.
"""

import numpy as np
from scipy import signal as sp_signal


def extract_doppler_fft(
    iq: np.ndarray,
    sample_rate: float,
    window_samples: int = 65536,
    overlap_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Doppler shift over time using sliding FFT peak tracking.

    Args:
        iq: Complex IQ samples.
        sample_rate: Sample rate [Hz].
        window_samples: FFT window size.
        overlap_fraction: Overlap between consecutive windows.

    Returns:
        times: Time of each measurement [s] from start of recording.
        freq_offsets: Measured frequency offset [Hz] at each time.
    """
    step = int(window_samples * (1 - overlap_fraction))
    n_windows = (len(iq) - window_samples) // step + 1

    times = np.zeros(n_windows)
    freq_offsets = np.zeros(n_windows)

    window = np.hanning(window_samples)
    freqs = np.fft.fftshift(np.fft.fftfreq(window_samples, 1.0 / sample_rate))

    for i in range(n_windows):
        start = i * step
        segment = iq[start : start + window_samples]
        times[i] = (start + window_samples / 2) / sample_rate

        # Windowed FFT
        spectrum = np.fft.fftshift(np.fft.fft(segment * window))
        power = np.abs(spectrum) ** 2

        # Parabolic interpolation around peak for sub-bin accuracy
        peak_idx = np.argmax(power)
        if 1 <= peak_idx < len(power) - 1:
            alpha = np.log(power[peak_idx - 1] + 1e-30)
            beta = np.log(power[peak_idx] + 1e-30)
            gamma = np.log(power[peak_idx + 1] + 1e-30)
            delta = 0.5 * (alpha - gamma) / (alpha - 2 * beta + gamma)
            freq_offsets[i] = freqs[peak_idx] + delta * (freqs[1] - freqs[0])
        else:
            freq_offsets[i] = freqs[peak_idx]

    return times, freq_offsets


def extract_doppler_pll(
    iq: np.ndarray,
    sample_rate: float,
    loop_bandwidth_hz: float = 100.0,
    initial_freq_hz: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Doppler using software Phase-Locked Loop (PLL).

    More accurate than FFT for continuous tracking, especially at low SNR.
    """
    n = len(iq)
    freq_estimate = np.zeros(n)
    phase = 0.0
    freq = initial_freq_hz

    # PLL loop constants (2nd order)
    omega_n = 2 * np.pi * loop_bandwidth_hz
    zeta = 0.707  # damping factor
    k1 = 2 * zeta * omega_n / sample_rate
    k2 = (omega_n / sample_rate) ** 2

    dt = 1.0 / sample_rate

    for i in range(n):
        # NCO (Numerically Controlled Oscillator)
        nco = np.exp(-1j * phase)
        mixed = iq[i] * nco

        # Phase detector (atan discriminator)
        phase_error = np.angle(mixed)

        # Loop filter (PI controller)
        freq += k2 * phase_error
        phase += 2 * np.pi * freq * dt + k1 * phase_error

        freq_estimate[i] = freq

    times = np.arange(n) / sample_rate
    return times, freq_estimate


def compute_spectrogram(
    iq: np.ndarray,
    sample_rate: float,
    nfft: int = 4096,
    overlap: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spectrogram of IQ data.

    Returns (frequencies_hz, times_s, power_db).
    """
    if overlap is None:
        overlap = nfft // 2

    f, t, Sxx = sp_signal.spectrogram(
        iq,
        fs=sample_rate,
        nperseg=nfft,
        noverlap=overlap,
        return_onesided=False,
        mode="psd",
    )

    # Shift to center DC
    f = np.fft.fftshift(f)
    Sxx = np.fft.fftshift(Sxx, axes=0)

    power_db = 10 * np.log10(np.abs(Sxx) + 1e-30)
    return f, t, power_db
