"""Starlink signal detector.

Automatic identification of Starlink downlink channels in wideband IQ recordings.

Starlink Ku-band downlink characteristics:
  - Frequency range: 10.7–12.75 GHz (post-LNB: 950–2150 MHz IF)
  - Channel bandwidth: ~240 MHz (we only see a subset through SDR BW)
  - Modulation: proprietary OFDM
  - Subcarrier spacing: estimated ~240 kHz
  - Time-varying Doppler (up to ±200 kHz at Ku-band)
  - Signals appear/disappear as satellites pass overhead
  - Multiple simultaneous satellites → multiple overlapping channels

Detection approach:
  1. Spectral scan → find peaks above noise floor
  2. Filter by expected Starlink characteristics (BW, Doppler rate)
  3. Track peaks over time (waterfall) → identify moving signals
  4. OFDM verification via cyclic prefix autocorrelation
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from .spectrum import compute_psd, compute_waterfall, find_peaks, PeakInfo

logger = logging.getLogger(__name__)


@dataclass
class DetectedSignal:
    """A detected signal in the spectrum."""

    center_freq_hz: float
    bandwidth_hz: float
    power_db: float
    snr_db: float
    doppler_rate_hz_s: float  # Frequency drift rate [Hz/s]
    is_starlink_candidate: bool
    confidence: float  # 0.0-1.0
    notes: str = ""


@dataclass
class DetectionResult:
    """Result of signal detection scan."""

    signals: list[DetectedSignal] = field(default_factory=list)
    noise_floor_db: float = -100.0
    scan_bandwidth_hz: float = 0.0
    n_candidates: int = 0

    @property
    def starlink_candidates(self) -> list[DetectedSignal]:
        return [s for s in self.signals if s.is_starlink_candidate]


# ── Detection engine ───────────────────────────────────────────────────

def detect_signals(
    iq: np.ndarray,
    sample_rate: float,
    center_freq: float | None = None,
    min_snr_db: float = 6.0,
    nfft: int = 8192,
) -> DetectionResult:
    """Detect all signals in IQ recording.

    Args:
        iq: Complex IQ samples.
        sample_rate: Sample rate [Hz].
        center_freq: Center frequency [Hz] (for absolute frequency display).
        min_snr_db: Minimum SNR to consider a signal.
        nfft: FFT size for spectral analysis.

    Returns:
        DetectionResult with list of detected signals.
    """
    spec = compute_psd(iq, sample_rate, nfft=nfft, center_freq=center_freq)
    peaks = find_peaks(spec, min_snr_db=min_snr_db, min_distance_hz=50e3)

    signals = []
    for peak in peaks:
        sig = DetectedSignal(
            center_freq_hz=peak.freq_hz,
            bandwidth_hz=peak.bandwidth_hz,
            power_db=peak.power_db,
            snr_db=peak.snr_db,
            doppler_rate_hz_s=0.0,
            is_starlink_candidate=False,
            confidence=0.0,
        )
        signals.append(sig)

    return DetectionResult(
        signals=signals,
        noise_floor_db=spec.noise_floor_db,
        scan_bandwidth_hz=sample_rate,
    )


def track_signals_over_time(
    iq: np.ndarray,
    sample_rate: float,
    center_freq: float | None = None,
    nfft: int = 4096,
    time_resolution_s: float = 0.1,
    min_snr_db: float = 6.0,
) -> list[dict]:
    """Track spectral peaks over time to identify moving signals.

    Starlink signals have characteristic Doppler signatures:
    - Appear at one frequency, drift across band, disappear
    - Drift rate: up to ~100 kHz/s at Ku-band (post-LNB similar)
    - Pass duration: typically 1-10 minutes

    Returns list of tracks: {freq_trace, time_trace, power_trace, drift_hz_s}.
    """
    wf = compute_waterfall(iq, sample_rate, nfft=nfft, center_freq=center_freq)

    # For each time slice, find peaks
    all_peaks: list[list[tuple[float, float]]] = []  # (freq, power) per time slice
    for t_idx in range(wf.n_time_bins):
        col = wf.power_dbfs[:, t_idx]
        noise = float(np.median(np.sort(col)[: len(col) // 4]))
        threshold = noise + min_snr_db

        peak_indices, _ = __import__("scipy").signal.find_peaks(
            col, height=threshold, distance=max(1, int(50e3 / wf.rbw_hz))
        )

        peaks_this = [(float(wf.freqs_hz[pi]), float(col[pi])) for pi in peak_indices]
        all_peaks.append(peaks_this)

    # Simple nearest-neighbor tracking
    tracks: list[dict] = []
    active_tracks: list[dict] = []
    max_freq_jump = 50e3  # Max frequency jump between time steps [Hz]

    for t_idx, peaks_t in enumerate(all_peaks):
        time_s = float(wf.times_s[t_idx])
        used = set()

        # Try to extend existing tracks
        for track in active_tracks:
            last_freq = track["freq_trace"][-1]
            best_dist = max_freq_jump
            best_peak = None
            best_pi = -1

            for pi, (f, p) in enumerate(peaks_t):
                if pi in used:
                    continue
                dist = abs(f - last_freq)
                if dist < best_dist:
                    best_dist = dist
                    best_peak = (f, p)
                    best_pi = pi

            if best_peak is not None:
                track["freq_trace"].append(best_peak[0])
                track["time_trace"].append(time_s)
                track["power_trace"].append(best_peak[1])
                used.add(best_pi)
            else:
                # Track lost — finalize
                track["active"] = False

        # Remove dead tracks
        for track in active_tracks:
            if not track.get("active", True):
                if len(track["freq_trace"]) >= 3:  # Min 3 points
                    tracks.append(track)
        active_tracks = [t for t in active_tracks if t.get("active", True)]

        # Start new tracks from unmatched peaks
        for pi, (f, p) in enumerate(peaks_t):
            if pi not in used:
                active_tracks.append({
                    "freq_trace": [f],
                    "time_trace": [time_s],
                    "power_trace": [p],
                    "active": True,
                })

    # Finalize remaining active tracks
    for track in active_tracks:
        if len(track["freq_trace"]) >= 3:
            tracks.append(track)

    # Compute drift rates
    for track in tracks:
        ft = np.array(track["freq_trace"])
        tt = np.array(track["time_trace"])
        if len(tt) >= 2 and (tt[-1] - tt[0]) > 0:
            # Linear fit for drift rate
            coeffs = np.polyfit(tt, ft, 1)
            track["drift_hz_s"] = float(coeffs[0])
        else:
            track["drift_hz_s"] = 0.0

        # Convert lists to arrays for convenience
        track["freq_trace"] = ft.tolist()
        track["time_trace"] = tt.tolist()
        track["power_trace"] = np.array(track["power_trace"]).tolist()
        del track["active"]

    return tracks


def classify_starlink(
    tracks: list[dict],
    max_drift_rate: float = 150e3,
    min_drift_rate: float = 1e3,
    min_duration_s: float = 0.5,
    min_snr_db: float = 6.0,
) -> DetectionResult:
    """Classify tracked signals as Starlink candidates.

    Starlink signal characteristics:
    - Non-zero drift rate (Doppler from LEO orbit)
    - Drift rate: ~1-150 kHz/s (depends on pass geometry, IF frequency)
    - Duration: at least seconds for meaningful detection
    - Relatively strong (Ku-band downlink with 3700+ sats)

    Args:
        tracks: Output from track_signals_over_time.
        max_drift_rate: Maximum expected Doppler drift [Hz/s].
        min_drift_rate: Minimum drift (to exclude stationary signals).
        min_duration_s: Minimum track duration [s].
        min_snr_db: Minimum average SNR.
    """
    signals = []

    for track in tracks:
        ft = track["freq_trace"]
        tt = track["time_trace"]
        pt = track["power_trace"]
        drift = abs(track.get("drift_hz_s", 0))
        duration = tt[-1] - tt[0] if len(tt) >= 2 else 0

        mean_freq = float(np.mean(ft))
        mean_power = float(np.mean(pt))
        bw = float(max(ft) - min(ft)) if len(ft) >= 2 else 0

        # Scoring
        score = 0.0
        notes_parts = []

        # Drift rate check
        if min_drift_rate <= drift <= max_drift_rate:
            score += 0.4
            notes_parts.append(f"drift={drift:.0f} Hz/s")
        elif drift > 0:
            score += 0.1
            notes_parts.append(f"drift={drift:.0f} Hz/s (unusual)")

        # Duration check
        if duration >= min_duration_s:
            score += 0.2
            notes_parts.append(f"dur={duration:.2f}s")

        # SNR check
        if mean_power > -50:  # Not too weak
            score += 0.2

        # Track continuity (few gaps)
        if len(ft) >= 5:
            score += 0.2

        is_candidate = score >= 0.5

        signals.append(DetectedSignal(
            center_freq_hz=mean_freq,
            bandwidth_hz=bw,
            power_db=mean_power,
            snr_db=mean_power - (-100),  # approximate
            doppler_rate_hz_s=track.get("drift_hz_s", 0),
            is_starlink_candidate=is_candidate,
            confidence=min(score, 1.0),
            notes="; ".join(notes_parts),
        ))

    n_candidates = sum(1 for s in signals if s.is_starlink_candidate)
    return DetectionResult(
        signals=signals,
        n_candidates=n_candidates,
    )


def scan_for_starlink(
    iq: np.ndarray,
    sample_rate: float,
    center_freq: float | None = None,
    nfft: int = 4096,
    min_snr_db: float = 6.0,
) -> DetectionResult:
    """One-call function: scan IQ for Starlink signals.

    Combines: spectral analysis → tracking → classification.
    """
    logger.info(
        f"Scanning {len(iq)/sample_rate:.2f}s of IQ data "
        f"(fs={sample_rate/1e6:.1f} MS/s)"
    )

    # Track signals over time
    tracks = track_signals_over_time(
        iq, sample_rate,
        center_freq=center_freq,
        nfft=nfft,
        min_snr_db=min_snr_db,
    )

    logger.info(f"Found {len(tracks)} signal tracks")

    # Classify
    result = classify_starlink(tracks, min_snr_db=min_snr_db)
    logger.info(
        f"Starlink candidates: {result.n_candidates}/{len(result.signals)}"
    )

    return result
