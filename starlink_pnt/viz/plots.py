"""Skyplot visualization — polar plot of satellite positions.

Shows real-time positions of Starlink satellites in azimuth/elevation
coordinates as seen from a station location.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_skyplot(
    azimuths_deg: np.ndarray,
    elevations_deg: np.ndarray,
    labels: list[str] | None = None,
    snrs: np.ndarray | None = None,
    title: str = "Starlink Skyplot",
    fig: Figure | None = None,
) -> Figure:
    """Create a polar skyplot of satellite positions.

    Args:
        azimuths_deg: Azimuth [deg] (0=N, 90=E).
        elevations_deg: Elevation [deg] (0=horizon, 90=zenith).
        labels: Optional labels per satellite.
        snrs: Optional SNR values for color coding.
        title: Plot title.
        fig: Existing figure to plot on. None creates new.

    Returns:
        Matplotlib Figure.
    """
    if fig is None:
        fig = plt.figure(figsize=(8, 8))

    ax = fig.add_subplot(111, projection="polar")

    # Convert: azimuth→theta (0=N, clockwise), elevation→radius (90 at center, 0 at edge)
    theta = np.radians(azimuths_deg)
    r = 90 - elevations_deg

    if snrs is not None:
        scatter = ax.scatter(theta, r, c=snrs, cmap="YlOrRd", s=40, zorder=5)
        fig.colorbar(scatter, ax=ax, label="SNR [dB]", pad=0.1)
    else:
        ax.scatter(theta, r, c="dodgerblue", s=40, zorder=5)

    if labels is not None:
        for i, lbl in enumerate(labels):
            ax.annotate(lbl, (theta[i], r[i]), fontsize=6, ha="center", va="bottom")

    # Configure polar axes
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # Clockwise
    ax.set_rlim(0, 90)
    ax.set_rticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_yticklabels(["90°", "75°", "60°", "45°", "30°", "15°", "0°"])
    ax.set_title(title, pad=20)

    return fig


def plot_doppler_curves(
    times_s: np.ndarray,
    doppler_hz: dict[str, np.ndarray],
    title: str = "Doppler Shift",
    fig: Figure | None = None,
) -> Figure:
    """Plot Doppler shift curves for multiple satellites.

    Args:
        times_s: Time array [s] from start.
        doppler_hz: Dict mapping satellite label → Doppler array [Hz].
        title: Plot title.
        fig: Existing figure.

    Returns:
        Matplotlib Figure.
    """
    if fig is None:
        fig = plt.figure(figsize=(12, 6))

    ax = fig.add_subplot(111)

    for label, doppler in doppler_hz.items():
        ax.plot(times_s / 60, doppler / 1e3, label=label, linewidth=0.8)

    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Doppler shift [kHz]")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=3)
    ax.grid(True, alpha=0.3)

    return fig


def plot_spectrogram(
    spectrogram_db: np.ndarray,
    times_s: np.ndarray,
    freqs_hz: np.ndarray,
    title: str = "Spectrogram",
    fig: Figure | None = None,
) -> Figure:
    """Plot spectrogram of IQ signal.

    Args:
        spectrogram_db: Power spectrogram [dB], shape (n_freq, n_time).
        times_s: Time axis [s].
        freqs_hz: Frequency axis [Hz].
        title: Plot title.
        fig: Existing figure.

    Returns:
        Matplotlib Figure.
    """
    if fig is None:
        fig = plt.figure(figsize=(12, 6))

    ax = fig.add_subplot(111)
    extent = [times_s[0], times_s[-1], freqs_hz[0] / 1e6, freqs_hz[-1] / 1e6]
    im = ax.imshow(spectrogram_db, aspect="auto", origin="lower", extent=extent, cmap="viridis")
    fig.colorbar(im, ax=ax, label="Power [dB]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [MHz]")
    ax.set_title(title)

    return fig


def plot_tdoa_residuals(
    residuals_m: np.ndarray,
    satellite_labels: list[str] | None = None,
    title: str = "TDOA Residuals",
    fig: Figure | None = None,
) -> Figure:
    """Plot TDOA residuals bar chart.

    Args:
        residuals_m: Residuals [m] per satellite.
        satellite_labels: Labels for each satellite.
        title: Plot title.
        fig: Existing figure.

    Returns:
        Matplotlib Figure.
    """
    if fig is None:
        fig = plt.figure(figsize=(10, 5))

    ax = fig.add_subplot(111)
    x = np.arange(len(residuals_m))
    colors = ["green" if abs(r) < 10 else "orange" if abs(r) < 50 else "red" for r in residuals_m]
    ax.bar(x, residuals_m, color=colors, alpha=0.8)

    if satellite_labels:
        ax.set_xticks(x)
        ax.set_xticklabels(satellite_labels, rotation=45, fontsize=7)

    ax.set_ylabel("Residual [m]")
    ax.set_title(title)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    rms = np.sqrt(np.mean(residuals_m**2))
    ax.annotate(f"RMS: {rms:.2f} m", xy=(0.98, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    return fig


def plot_position_history(
    east_m: np.ndarray,
    north_m: np.ndarray,
    up_m: np.ndarray | None = None,
    title: str = "Position Solution",
    fig: Figure | None = None,
) -> Figure:
    """Plot position solution scatter (ENU relative to reference).

    Args:
        east_m: East offset [m].
        north_m: North offset [m].
        up_m: Optional vertical offset [m].
        title: Plot title.
        fig: Existing figure.

    Returns:
        Matplotlib Figure.
    """
    if fig is None:
        fig = plt.figure(figsize=(10, 10) if up_m is None else (14, 6))

    if up_m is not None:
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
    else:
        ax1 = fig.add_subplot(111)
        ax2 = None

    # Horizontal scatter
    ax1.scatter(east_m, north_m, s=5, alpha=0.5, c="dodgerblue")
    ax1.scatter(0, 0, s=100, marker="+", c="red", linewidths=2, label="Reference")
    ax1.set_xlabel("East [m]")
    ax1.set_ylabel("North [m]")
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f"{title} (Horizontal)")
    ax1.legend()

    h_rms = np.sqrt(np.mean(east_m**2 + north_m**2))
    ax1.annotate(f"HRMS: {h_rms:.3f} m", xy=(0.02, 0.98), xycoords="axes fraction",
                 ha="left", va="top", fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    # Vertical time series
    if ax2 is not None and up_m is not None:
        ax2.plot(up_m, linewidth=0.5, c="forestgreen")
        ax2.axhline(0, color="red", linewidth=0.5)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Up [m]")
        ax2.set_title(f"{title} (Vertical)")
        ax2.grid(True, alpha=0.3)

        v_rms = np.sqrt(np.mean(up_m**2))
        ax2.annotate(f"VRMS: {v_rms:.3f} m", xy=(0.02, 0.98), xycoords="axes fraction",
                     ha="left", va="top", fontsize=10,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    fig.tight_layout()
    return fig
