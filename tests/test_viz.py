"""Tests for visualization modules (dashboard + animation)."""

import plotly.graph_objects as go


class TestDashboard:
    def test_import(self):
        from starlink_pnt.viz.dashboard import create_app
        assert callable(create_app)

    def test_create_app(self):
        from starlink_pnt.viz.dashboard import create_app
        app = create_app()
        assert app is not None
        assert hasattr(app, "server")

    def test_figure_builders(self):
        from starlink_pnt.viz.dashboard import (
            _run_ekf_sim,
            _fig_ekf_convergence,
        )
        data = _run_ekf_sim()
        fig = _fig_ekf_convergence(data)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

    def test_kpi_card(self):
        from starlink_pnt.viz.dashboard import _kpi_card
        card = _kpi_card("Test", "42", subtitle="sub", icon="📡")
        assert card is not None

    def test_e2e_figure(self):
        from starlink_pnt.viz.dashboard import _run_e2e_pipeline, _fig_e2e_pipeline
        data = _run_e2e_pipeline()
        fig = _fig_e2e_pipeline(data)
        assert isinstance(fig, go.Figure)


class TestAnimation:
    def test_import(self):
        from starlink_pnt.viz.animation import create_constellation_animation
        assert callable(create_constellation_animation)

    def test_creates_figure(self):
        from starlink_pnt.viz.animation import create_constellation_animation
        fig = create_constellation_animation(n_frames=3)
        assert isinstance(fig, go.Figure)

    def test_has_frames(self):
        from starlink_pnt.viz.animation import create_constellation_animation
        fig = create_constellation_animation(n_frames=5)
        assert len(fig.frames) == 5

    def test_has_traces(self):
        from starlink_pnt.viz.animation import create_constellation_animation
        fig = create_constellation_animation(n_frames=3)
        assert len(fig.data) > 0

    def test_custom_params(self):
        from starlink_pnt.viz.animation import create_constellation_animation
        fig = create_constellation_animation(
            n_planes=3, sats_per_plane=4, n_frames=2,
        )
        assert isinstance(fig, go.Figure)
        assert len(fig.frames) == 2

    def test_geometry_helpers(self):
        from starlink_pnt.viz.animation import _latlon_to_xyz, R_EARTH
        import numpy as np
        x, y, z = _latlon_to_xyz(0.0, 0.0, R_EARTH)
        assert abs(np.sqrt(x**2 + y**2 + z**2) - R_EARTH) < 1e-6

    def test_earth_sphere(self):
        from starlink_pnt.viz.animation import _earth_sphere
        trace = _earth_sphere()
        assert trace is not None
