"""Signal quality metrics — EVM, I/Q statistics, OFDM diagnostics.

Quantifies the quality of captured IQ data and computes
RF-standard metrics useful for evaluating Starlink signal reception.
"""

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class IQStats:
    """Time-domain I/Q statistics."""

    n_samples: int
    mean_power_dbfs: float
    peak_power_dbfs: float
    crest_factor_db: float       # Peak / RMS power ratio
    dc_offset_i: float
    dc_offset_q: float
    iq_imbalance: float          # std(I) / std(Q), ideal = 1.0
    iq_phase_error_deg: float    # cross-correlation phase offset
    clipping_ratio: float        # fraction of samples near ±1


@dataclass
class SpectralQuality:
    """Frequency-domain quality metrics."""

    noise_floor_db: float
    peak_snr_db: float
    spurious_free_dynamic_range_db: float  # SFDR: peak - highest spur
    occupied_bandwidth_hz: float
    channel_power_db: float
    spectral_flatness: float     # std/mean of in-band PSD (lower = flatter)


@dataclass
class EVMResult:
    """Error Vector Magnitude for OFDM-like wideband signals."""

    evm_rms_percent: float
    evm_peak_percent: float
    evm_db: float
    n_symbols: int


@dataclass
class QualityReport:
    """Complete signal quality report."""

    iq_stats: IQStats
    spectral: SpectralQuality
    evm: EVMResult | None = None
    timestamp: str = ""


def compute_iq_stats(iq: np.ndarray) -> IQStats:
    """Compute time-domain I/Q statistics."""
    n = len(iq)
    power = np.abs(iq) ** 2
    mean_power = np.mean(power)
    peak_power = np.max(power)

    mean_power_dbfs = 10 * np.log10(mean_power + 1e-30)
    peak_power_dbfs = 10 * np.log10(peak_power + 1e-30)
    crest_factor_db = peak_power_dbfs - mean_power_dbfs

    dc_i = float(np.mean(iq.real))
    dc_q = float(np.mean(iq.imag))

    std_i = float(np.std(iq.real))
    std_q = float(np.std(iq.imag))
    iq_imbalance = std_i / std_q if std_q > 0 else float("inf")

    # Phase error from cross-correlation at lag 0
    corr = np.mean(iq.real * iq.imag)
    phase_err_rad = np.arctan2(2 * corr, std_i**2 - std_q**2) / 2
    iq_phase_error_deg = float(np.degrees(phase_err_rad))

    # Clipping: fraction of samples with |iq| > 0.95 of max
    threshold = 0.95 * np.sqrt(peak_power)
    clipping = float(np.mean(np.abs(iq) > threshold))

    return IQStats(
        n_samples=n,
        mean_power_dbfs=round(mean_power_dbfs, 2),
        peak_power_dbfs=round(peak_power_dbfs, 2),
        crest_factor_db=round(crest_factor_db, 2),
        dc_offset_i=round(dc_i, 6),
        dc_offset_q=round(dc_q, 6),
        iq_imbalance=round(iq_imbalance, 4),
        iq_phase_error_deg=round(iq_phase_error_deg, 3),
        clipping_ratio=round(clipping, 6),
    )


def compute_spectral_quality(
    iq: np.ndarray,
    sample_rate: float,
    nfft: int = 4096,
) -> SpectralQuality:
    """Compute frequency-domain quality metrics."""
    from starlink_pnt.signal.spectrum import (
        compute_psd, find_peaks, estimate_occupied_bandwidth,
    )

    spec = compute_psd(iq, sample_rate, nfft=nfft)
    peaks = find_peaks(spec, min_snr_db=3.0)

    # SFDR: difference between strongest and second-strongest peak
    if len(peaks) >= 2:
        sorted_peaks = sorted(peaks, key=lambda p: p.power_db, reverse=True)
        sfdr = sorted_peaks[0].power_db - sorted_peaks[1].power_db
    elif len(peaks) == 1:
        sfdr = peaks[0].snr_db
    else:
        sfdr = 0.0

    obw = estimate_occupied_bandwidth(spec, fraction=0.99)

    # Channel power: total power in occupied bandwidth
    channel_power = 10 * np.log10(np.mean(np.abs(iq) ** 2) + 1e-30)

    # Spectral flatness: std / mean of PSD in occupied band
    # Find PSD bins within OBW
    f_center = spec.peak_freq_hz
    bw_half = obw / 2
    mask = (spec.freqs_hz >= f_center - bw_half) & (spec.freqs_hz <= f_center + bw_half)
    in_band_psd = spec.power_dbfs[mask]
    if len(in_band_psd) > 1:
        flatness = float(np.std(in_band_psd) / (np.abs(np.mean(in_band_psd)) + 1e-10))
    else:
        flatness = 0.0

    return SpectralQuality(
        noise_floor_db=round(spec.noise_floor_db, 2),
        peak_snr_db=round(spec.snr_db, 2),
        spurious_free_dynamic_range_db=round(sfdr, 2),
        occupied_bandwidth_hz=round(obw, 1),
        channel_power_db=round(channel_power, 2),
        spectral_flatness=round(flatness, 4),
    )


def compute_evm(
    iq: np.ndarray,
    sample_rate: float,
    symbol_rate: float | None = None,
    nfft_ofdm: int = 256,
) -> EVMResult:
    """Estimate Error Vector Magnitude for OFDM-like signal.

    Uses a simplified approach: segment IQ into OFDM-symbol-length blocks,
    FFT each block, and compute EVM against nearest QPSK constellation points.

    Args:
        iq: Complex IQ samples.
        sample_rate: Sample rate in Hz.
        symbol_rate: OFDM symbol rate. If None, estimated from sample_rate/nfft_ofdm.
        nfft_ofdm: FFT size per OFDM symbol.

    Returns:
        EVMResult with RMS/peak EVM.
    """
    if symbol_rate is None:
        symbol_rate = sample_rate / nfft_ofdm

    samples_per_symbol = int(sample_rate / symbol_rate)
    n_symbols = len(iq) // samples_per_symbol

    if n_symbols < 1:
        return EVMResult(evm_rms_percent=0, evm_peak_percent=0, evm_db=-100, n_symbols=0)

    # Reshape into symbol blocks
    iq_trim = iq[:n_symbols * samples_per_symbol]
    blocks = iq_trim.reshape(n_symbols, samples_per_symbol)

    # FFT each block → frequency domain subcarriers
    subcarriers = np.fft.fft(blocks, n=nfft_ofdm, axis=1)

    # Normalize subcarriers
    rms = np.sqrt(np.mean(np.abs(subcarriers) ** 2))
    if rms > 0:
        subcarriers /= rms

    # Nearest QPSK constellation point: ±1 ±1j (normalized)
    ref_pts = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2)

    flat = subcarriers.ravel()
    # For each subcarrier, find nearest reference point
    distances = np.abs(flat[:, None] - ref_pts[None, :])
    nearest_idx = np.argmin(distances, axis=1)
    nearest = ref_pts[nearest_idx]

    error = flat - nearest
    evm_per_sample = np.abs(error) / (np.abs(nearest) + 1e-30)

    evm_rms = float(np.sqrt(np.mean(evm_per_sample**2))) * 100
    evm_peak = float(np.max(evm_per_sample)) * 100
    evm_db = 20 * np.log10(evm_rms / 100 + 1e-30)

    return EVMResult(
        evm_rms_percent=round(evm_rms, 2),
        evm_peak_percent=round(evm_peak, 2),
        evm_db=round(evm_db, 2),
        n_symbols=n_symbols,
    )


def quality_report(
    iq: np.ndarray,
    sample_rate: float,
    compute_evm_flag: bool = True,
    nfft: int = 4096,
) -> QualityReport:
    """Generate a complete signal quality report.

    Args:
        iq: Complex IQ samples.
        sample_rate: Sample rate in Hz.
        compute_evm_flag: Whether to compute EVM (slower).
        nfft: FFT size for spectral analysis.

    Returns:
        QualityReport with all metrics.
    """
    from datetime import datetime, timezone

    iq_stats = compute_iq_stats(iq)
    spectral = compute_spectral_quality(iq, sample_rate, nfft=nfft)

    evm = None
    if compute_evm_flag and len(iq) >= 256:
        evm = compute_evm(iq, sample_rate)

    return QualityReport(
        iq_stats=iq_stats,
        spectral=spectral,
        evm=evm,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
