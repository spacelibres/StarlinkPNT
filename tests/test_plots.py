"""Tests for viz/plots.py — matplotlib static plots."""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
from matplotlib.figure import Figure
from starlink_pnt.viz.plots import (
    plot_skyplot,
    plot_doppler_curves,
    plot_spectrogram,
    plot_tdoa_residuals,
    plot_position_history,
)


class TestPlotSkyplot:
    def test_returns_figure(self):
        az = np.array([0, 90, 180, 270])
        el = np.array([30, 45, 60, 20])
        fig = plot_skyplot(az, el)
        assert isinstance(fig, Figure)

    def test_with_labels(self):
        az = np.array([10, 200])
        el = np.array([50, 30])
        fig = plot_skyplot(az, el, labels=["SAT-1", "SAT-2"])
        assert isinstance(fig, Figure)

    def test_with_snr(self):
        az = np.array([10, 200, 350])
        el = np.array([50, 30, 70])
        snrs = np.array([10, 20, 30])
        fig = plot_skyplot(az, el, snrs=snrs)
        assert isinstance(fig, Figure)


class TestPlotDopplerCurves:
    def test_returns_figure(self):
        t = np.linspace(0, 600, 100)
        doppler = {"SAT-1": np.sin(t / 100) * 100e3}
        fig = plot_doppler_curves(t, doppler)
        assert isinstance(fig, Figure)

    def test_multiple_curves(self):
        t = np.linspace(0, 600, 50)
        doppler = {
            "A": np.sin(t / 100) * 50e3,
            "B": np.cos(t / 100) * 80e3,
        }
        fig = plot_doppler_curves(t, doppler)
        assert isinstance(fig, Figure)


class TestPlotSpectrogram:
    def test_returns_figure(self):
        n_freq, n_time = 64, 20
        spec = np.random.randn(n_freq, n_time)
        t = np.linspace(0, 1, n_time)
        f = np.linspace(-500e3, 500e3, n_freq)
        fig = plot_spectrogram(spec, t, f)
        assert isinstance(fig, Figure)


class TestPlotTdoaResiduals:
    def test_returns_figure(self):
        residuals = np.array([1.2, -3.5, 0.8, 15.0, -50.0])
        fig = plot_tdoa_residuals(residuals)
        assert isinstance(fig, Figure)

    def test_with_labels(self):
        residuals = np.array([1.0, -2.0, 3.0])
        fig = plot_tdoa_residuals(residuals, satellite_labels=["S1", "S2", "S3"])
        assert isinstance(fig, Figure)


class TestPlotPositionHistory:
    def test_horizontal_only(self):
        e = np.random.randn(50) * 2
        n = np.random.randn(50) * 2
        fig = plot_position_history(e, n)
        assert isinstance(fig, Figure)

    def test_with_vertical(self):
        e = np.random.randn(50) * 2
        n = np.random.randn(50) * 2
        u = np.random.randn(50) * 4
        fig = plot_position_history(e, n, up_m=u)
        assert isinstance(fig, Figure)
