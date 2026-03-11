"""Spectrum analysis engine for IQ data.

Provides real-time-capable spectral analysis tools:
  - Power spectral density (PSD) with Welch's method
  - Waterfall (spectrogram) with configurable resolution
  - Channel power measurement
  - Occupied bandwidth estimation
  - Peak detection with noise floor estimation
"""

import numpy as np
from dataclasses import dataclass
from scipy import signal as sp_signal


@dataclass
class SpectrumResult:
    """Result from spectrum analysis."""

    freqs_hz: np.ndarray
    power_dbfs: np.ndarray  # dBFS (relative to full scale)
    rbw_hz: float  # Resolution bandwidth
    noise_floor_db: float
    center_freq_hz: float | None = None

    @property
    def freq_range_hz(self) -> tuple[float, float]:
        return float(self.freqs_hz[0]), float(self.freqs_hz[-1])

    @property
    def peak_freq_hz(self) -> float:
        return float(self.freqs_hz[np.argmax(self.power_dbfs)])

    @property
    def peak_power_db(self) -> float:
        return float(np.max(self.power_dbfs))

    @property
    def snr_db(self) -> float:
        return self.peak_power_db - self.noise_floor_db


@dataclass
class WaterfallResult:
    """Result from waterfall / spectrogram computation."""

    freqs_hz: np.ndarray          # shape (n_freq,)
    times_s: np.ndarray           # shape (n_time,)
    power_dbfs: np.ndarray        # shape (n_freq, n_time)
    rbw_hz: float
    center_freq_hz: float | None = None

    @property
    def duration_s(self) -> float:
        return float(self.times_s[-1] - self.times_s[0])

    @property
    def n_time_bins(self) -> int:
        return len(self.times_s)

    @property
    def n_freq_bins(self) -> int:
        return len(self.freqs_hz)


@dataclass
class PeakInfo:
    """Detected spectral peak."""

    freq_hz: float
    power_db: float
    snr_db: float
    bandwidth_hz: float  # 3 dB bandwidth


# ── Core analysis functions ────────────────────────────────────────────

def compute_psd(
    iq: np.ndarray,
    sample_rate: float,
    nfft: int = 4096,
    window: str = "hann",
    averaging: int = 1,
    center_freq: float | None = None,
) -> SpectrumResult:
    """Compute power spectral density using Welch's method.

    Args:
        iq: Complex IQ samples.
        sample_rate: Sample rate [Hz].
        nfft: FFT size (determines resolution bandwidth).
        window: Window function name.
        averaging: Number of FFT averages (more = smoother).
        center_freq: Optional center frequency for absolute frequency axis.

    Returns:
        SpectrumResult with frequency axis and power in dBFS.
    """
    # Use Welch with specified number of segments
    nperseg = nfft
    noverlap = nfft // 2

    f, psd = sp_signal.welch(
        iq,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        window=window,
        return_onesided=False,
        scaling="density",
    )

    # Shift DC to center
    f = np.fft.fftshift(f)
    psd = np.fft.fftshift(psd)

    # Convert to dBFS
    power_dbfs = 10 * np.log10(psd + 1e-30)

    # Estimate noise floor (median of lower quartile)
    sorted_power = np.sort(power_dbfs)
    noise_floor = float(np.median(sorted_power[: len(sorted_power) // 4]))

    rbw = sample_rate / nfft

    # Shift to center_freq if provided
    if center_freq is not None:
        f = f + center_freq

    return SpectrumResult(
        freqs_hz=f,
        power_dbfs=power_dbfs,
        rbw_hz=rbw,
        noise_floor_db=noise_floor,
        center_freq_hz=center_freq,
    )


def compute_waterfall(
    iq: np.ndarray,
    sample_rate: float,
    nfft: int = 2048,
    overlap_frac: float = 0.5,
    window: str = "hann",
    center_freq: float | None = None,
    max_time_bins: int = 2000,
) -> WaterfallResult:
    """Compute waterfall (spectrogram) from IQ data.

    Args:
        iq: Complex IQ samples.
        sample_rate: Sample rate [Hz].
        nfft: FFT size per time slice.
        overlap_frac: Overlap between windows (0.0-0.99).
        window: Window function.
        center_freq: Optional center frequency offset.
        max_time_bins: Limit time bins (downsample if needed).

    Returns:
        WaterfallResult with 2D power array.
    """
    noverlap = int(nfft * overlap_frac)
    step = nfft - noverlap
    n_bins = (len(iq) - nfft) // step + 1

    # Downsample time axis if too many bins
    if n_bins > max_time_bins and max_time_bins > 0:
        # Increase step to reduce bins
        step = (len(iq) - nfft) // max_time_bins + 1
        noverlap = nfft - step
        n_bins = (len(iq) - nfft) // step + 1

    f, t, Sxx = sp_signal.spectrogram(
        iq,
        fs=sample_rate,
        nperseg=nfft,
        noverlap=max(0, noverlap),
        window=window,
        return_onesided=False,
        mode="psd",
    )

    # Shift DC to center
    f = np.fft.fftshift(f)
    Sxx = np.fft.fftshift(Sxx, axes=0)

    power_dbfs = 10 * np.log10(Sxx + 1e-30)

    if center_freq is not None:
        f = f + center_freq

    rbw = sample_rate / nfft

    return WaterfallResult(
        freqs_hz=f,
        times_s=t,
        power_dbfs=power_dbfs,
        rbw_hz=rbw,
        center_freq_hz=center_freq,
    )


# ── Peak detection ─────────────────────────────────────────────────────

def find_peaks(
    spectrum: SpectrumResult,
    min_snr_db: float = 6.0,
    min_distance_hz: float = 10e3,
    max_peaks: int = 50,
) -> list[PeakInfo]:
    """Find spectral peaks above noise floor.

    Args:
        spectrum: PSD result from compute_psd.
        min_snr_db: Minimum SNR above noise floor [dB].
        min_distance_hz: Minimum frequency separation between peaks [Hz].
        max_peaks: Maximum number of peaks to return.

    Returns:
        List of PeakInfo sorted by power (descending).
    """
    freq_step = float(spectrum.freqs_hz[1] - spectrum.freqs_hz[0])
    min_distance_bins = max(1, int(min_distance_hz / freq_step))

    # Find peaks
    threshold = spectrum.noise_floor_db + min_snr_db
    peak_indices, properties = sp_signal.find_peaks(
        spectrum.power_dbfs,
        height=threshold,
        distance=min_distance_bins,
        prominence=min_snr_db * 0.5,
    )

    if len(peak_indices) == 0:
        return []

    # Sort by power (descending)
    powers = spectrum.power_dbfs[peak_indices]
    sort_order = np.argsort(-powers)
    peak_indices = peak_indices[sort_order[:max_peaks]]

    peaks = []
    for idx in peak_indices:
        freq = float(spectrum.freqs_hz[idx])
        power = float(spectrum.power_dbfs[idx])
        snr = power - spectrum.noise_floor_db

        # Estimate 3 dB bandwidth
        half_power = power - 3.0
        left = idx
        while left > 0 and spectrum.power_dbfs[left] > half_power:
            left -= 1
        right = idx
        while right < len(spectrum.power_dbfs) - 1 and spectrum.power_dbfs[right] > half_power:
            right += 1
        bw = float(spectrum.freqs_hz[right] - spectrum.freqs_hz[left])

        peaks.append(PeakInfo(
            freq_hz=freq,
            power_db=power,
            snr_db=snr,
            bandwidth_hz=max(bw, freq_step),
        ))

    return peaks


# ── Channel measurements ───────────────────────────────────────────────

def measure_channel_power(
    iq: np.ndarray,
    sample_rate: float,
    channel_freq: float,
    channel_bw: float,
    nfft: int = 4096,
) -> dict:
    """Measure power within a frequency channel.

    Args:
        iq: IQ samples.
        sample_rate: Sample rate [Hz].
        channel_freq: Channel center frequency [Hz] (relative to DC).
        channel_bw: Channel bandwidth [Hz].
        nfft: FFT size.

    Returns:
        Dict with channel_power_db, noise_power_db, snr_db.
    """
    spec = compute_psd(iq, sample_rate, nfft=nfft)

    # Find bins within channel
    half_bw = channel_bw / 2
    mask = (spec.freqs_hz >= channel_freq - half_bw) & (
        spec.freqs_hz <= channel_freq + half_bw
    )

    if not np.any(mask):
        return {"channel_power_db": -np.inf, "noise_power_db": spec.noise_floor_db, "snr_db": -np.inf}

    channel_power_linear = np.mean(10 ** (spec.power_dbfs[mask] / 10))
    channel_power_db = float(10 * np.log10(channel_power_linear + 1e-30))

    return {
        "channel_power_db": channel_power_db,
        "noise_power_db": spec.noise_floor_db,
        "snr_db": channel_power_db - spec.noise_floor_db,
    }


def estimate_occupied_bandwidth(
    spectrum: SpectrumResult,
    fraction: float = 0.99,
) -> float:
    """Estimate occupied bandwidth (frequency span containing N% of power).

    Args:
        spectrum: PSD result.
        fraction: Power fraction (0.99 = 99% OBW).

    Returns:
        Occupied bandwidth [Hz].
    """
    power_linear = 10 ** (spectrum.power_dbfs / 10)
    total = np.sum(power_linear)
    cumulative = np.cumsum(power_linear) / total

    low_idx = np.searchsorted(cumulative, (1 - fraction) / 2)
    high_idx = np.searchsorted(cumulative, 1 - (1 - fraction) / 2)

    return float(spectrum.freqs_hz[min(high_idx, len(spectrum.freqs_hz) - 1)] -
                 spectrum.freqs_hz[max(low_idx, 0)])
