"""Tests for atmospheric tomography module."""

import numpy as np
import pytest

from starlink_pnt.gnss.tomography import (
    SlantObservation,
    create_grid,
    trace_ray,
    build_observation_matrix,
    solve_tomography,
    refractivity_to_delay,
    simulate_tomography,
)


# ── VoxelGrid ──────────────────────────────────────────────────────────

class TestVoxelGrid:
    @pytest.fixture
    def grid(self):
        return create_grid(60.0, 10.0, extent_deg=1.0, n_horizontal=3)

    def test_dimensions(self, grid):
        assert grid.n_lat == 3
        assert grid.n_lon == 3
        assert grid.n_layers == 6
        assert grid.n_voxels == 3 * 3 * 6

    def test_voxel_index_range(self, grid):
        indices = set()
        for k in range(grid.n_layers):
            for i in range(grid.n_lat):
                for j in range(grid.n_lon):
                    idx = grid.voxel_index(i, j, k)
                    assert 0 <= idx < grid.n_voxels
                    indices.add(idx)
        assert len(indices) == grid.n_voxels  # all unique

    def test_voxel_center_within_edges(self, grid):
        lat, lon, h = grid.voxel_center(0, 0, 0)
        assert grid.lat_edges[0] < lat < grid.lat_edges[1]
        assert grid.lon_edges[0] < lon < grid.lon_edges[1]
        assert grid.height_edges_km[0] < h < grid.height_edges_km[1]

    def test_layer_thicknesses_positive(self, grid):
        t = grid.layer_thicknesses_m
        assert len(t) == grid.n_layers
        assert np.all(t > 0)

    def test_layer_thicknesses_in_meters(self, grid):
        t = grid.layer_thicknesses_m
        # First layer = 0→1 km = 1000 m
        assert t[0] == pytest.approx(1000.0)


# ── create_grid ────────────────────────────────────────────────────────

class TestCreateGrid:
    def test_default_layers(self):
        grid = create_grid(60.0, 10.0)
        assert grid.height_edges_km[0] == 0.0
        assert grid.height_edges_km[-1] == 16.0

    def test_custom_layers(self):
        grid = create_grid(60.0, 10.0, layer_tops_km=[5.0, 10.0])
        assert grid.n_layers == 2
        assert grid.height_edges_km[-1] == 10.0

    def test_grid_centered(self):
        grid = create_grid(60.0, 10.0, extent_deg=1.0, n_horizontal=2)
        mid_lat = (grid.lat_edges[0] + grid.lat_edges[-1]) / 2
        mid_lon = (grid.lon_edges[0] + grid.lon_edges[-1]) / 2
        assert mid_lat == pytest.approx(60.0)
        assert mid_lon == pytest.approx(10.0)


# ── trace_ray ──────────────────────────────────────────────────────────

class TestTraceRay:
    @pytest.fixture
    def grid(self):
        return create_grid(60.0, 10.0, extent_deg=1.0, n_horizontal=3)

    def test_zenith_ray_single_column(self, grid):
        """Zenith ray should pass through voxels in one column only."""
        obs = SlantObservation(60.0, 10.0, 0.0, 0.0, 89.0, 0.5)
        ray = trace_ray(grid, obs)
        assert len(ray) > 0
        # All voxels should share the same lat/lon column
        lat_lon_pairs = set()
        for idx in ray:
            k = idx // (grid.n_lat * grid.n_lon)
            rem = idx % (grid.n_lat * grid.n_lon)
            i = rem // grid.n_lon
            j = rem % grid.n_lon
            lat_lon_pairs.add((i, j))
        assert len(lat_lon_pairs) == 1

    def test_low_elevation_longer_path(self, grid):
        """Low elevation should have longer total path than high elevation."""
        obs_high = SlantObservation(60.0, 10.0, 0.0, 0.0, 80.0, 0.5)
        obs_low = SlantObservation(60.0, 10.0, 0.0, 0.0, 30.0, 0.5)
        path_high = sum(trace_ray(grid, obs_high).values())
        path_low = sum(trace_ray(grid, obs_low).values())
        assert path_low > path_high

    def test_very_low_elevation_returns_empty(self, grid):
        """Nearly horizontal ray should be skipped."""
        obs = SlantObservation(60.0, 10.0, 0.0, 0.0, 0.1, 0.5)
        ray = trace_ray(grid, obs)
        assert len(ray) == 0

    def test_path_lengths_positive(self, grid):
        obs = SlantObservation(60.0, 10.0, 0.0, 45.0, 45.0, 0.5)
        ray = trace_ray(grid, obs)
        for path_m in ray.values():
            assert path_m > 0

    def test_all_voxel_indices_valid(self, grid):
        obs = SlantObservation(60.0, 10.0, 0.0, 120.0, 35.0, 0.5)
        ray = trace_ray(grid, obs)
        for idx in ray:
            assert 0 <= idx < grid.n_voxels


# ── build_observation_matrix ───────────────────────────────────────────

class TestObservationMatrix:
    def test_shape(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.5, n_horizontal=2)
        obs = [SlantObservation(60.0, 10.0, 0.0, az, 45.0, 0.5)
               for az in [0, 90, 180, 270]]
        A, y, w = build_observation_matrix(grid, obs)
        assert A.shape == (4, grid.n_voxels)
        assert len(y) == 4
        assert len(w) == 4

    def test_weights_inverse_sigma_squared(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.5, n_horizontal=2)
        obs = [SlantObservation(60.0, 10.0, 0.0, 0.0, 45.0, 0.5, sigma_m=0.02)]
        _, _, w = build_observation_matrix(grid, obs)
        assert w[0] == pytest.approx(1.0 / 0.02**2)

    def test_observation_vector_matches(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.5, n_horizontal=2)
        delays = [0.3, 0.5, 0.7]
        obs = [SlantObservation(60.0, 10.0, 0.0, az, 45.0, d)
               for az, d in zip([0, 120, 240], delays)]
        _, y, _ = build_observation_matrix(grid, obs)
        np.testing.assert_array_equal(y, delays)


# ── solve_tomography ──────────────────────────────────────────────────

class TestSolveTomography:
    def test_non_negative_solution(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.3, n_horizontal=2)
        rng = np.random.default_rng(99)
        obs = [SlantObservation(60.0, 10.0, 0.0, rng.uniform(0, 360),
                                rng.uniform(20, 80), rng.uniform(0.1, 1.0))
               for _ in range(50)]
        x = solve_tomography(grid, obs, damping=1.0)
        assert np.all(x >= 0)
        assert len(x) == grid.n_voxels

    def test_zero_delay_gives_near_zero_field(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.3, n_horizontal=2)
        obs = [SlantObservation(60.0, 10.0, 0.0, az, 45.0, 0.0)
               for az in np.linspace(0, 350, 30)]
        x = solve_tomography(grid, obs, damping=1.0)
        assert np.max(x) < 1.0  # practically zero


# ── refractivity_to_delay ──────────────────────────────────────────────

class TestRefractivityToDelay:
    def test_uniform_field(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.5, n_horizontal=2)
        # Uniform 50 ppm everywhere
        x = np.full(grid.n_voxels, 50.0)
        zwd = refractivity_to_delay(x, grid)
        assert zwd.shape == (grid.n_lat, grid.n_lon)
        # Total height = 16 km = 16000 m, ZWD = 50e-6 × 16000 = 0.8 m
        expected = 50.0 * 1e-6 * 16000.0
        np.testing.assert_allclose(zwd, expected, rtol=1e-10)

    def test_zero_field_zero_delay(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.5, n_horizontal=2)
        x = np.zeros(grid.n_voxels)
        zwd = refractivity_to_delay(x, grid)
        np.testing.assert_array_equal(zwd, 0.0)

    def test_output_shape(self):
        grid = create_grid(60.0, 10.0, extent_deg=0.5, n_horizontal=3)
        x = np.ones(grid.n_voxels) * 30.0
        zwd = refractivity_to_delay(x, grid)
        assert zwd.shape == (3, 3)


# ── simulate_tomography (integration) ─────────────────────────────────

class TestSimulateTomography:
    def test_returns_expected_keys(self):
        r = simulate_tomography(n_satellites=10)
        for key in ["grid", "true_field", "solved_field", "observations",
                     "rms_error_ppm", "correlation", "n_stations", "n_observations"]:
            assert key in r

    def test_positive_correlation(self):
        r = simulate_tomography()
        assert r["correlation"] > 0.5

    def test_rms_below_true_std(self):
        """Reconstruction error should be less than the total variability."""
        r = simulate_tomography()
        true_std = np.std(r["true_field"])
        assert r["rms_error_ppm"] < true_std

    def test_n_observations_consistent(self):
        r = simulate_tomography(n_stations=4, n_satellites=15)
        assert r["n_observations"] == len(r["observations"])
        assert r["n_observations"] == 4 * 15

    def test_more_satellites_better(self):
        r_few = simulate_tomography(n_satellites=10, seed=7)
        r_many = simulate_tomography(n_satellites=80, seed=7)
        assert r_many["correlation"] >= r_few["correlation"]

    def test_fields_correct_length(self):
        r = simulate_tomography()
        n = r["grid"].n_voxels
        assert len(r["true_field"]) == n
        assert len(r["solved_field"]) == n
