"""Atmospheric tomography: 3D tropospheric refractivity from multi-station ZTD.

Uses Starlink's unique geometry (many fast-moving LEO satellites at low elevation)
combined with ground GNSS ZTD to reconstruct 3D wet refractivity field.

The key insight: one GNSS station provides a single zenith constraint, but
each Starlink pass at different elevation angles provides slant observations
through different atmospheric layers — enabling vertical profiling.

Voxel model:
  - 3D grid of wet refractivity N_w [ppm] above the network
  - Horizontal: ~50 km resolution (matching GNSS station spacing)
  - Vertical: layers at 0-1-2-4-8-16 km (exponential spacing)
  - Observation: slant delay = ∫ N_w · ds along ray path

Inversion: Algebraic Reconstruction Technique (ART) / SIRT
  y = A·x + noise
  y: slant wet delays [m]  (n_obs)
  A: ray-path matrix [m]   (n_obs × n_voxels)
  x: wet refractivity [ppm] (n_voxels)
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import lsqr

logger = logging.getLogger(__name__)


# Default vertical layer boundaries [km]
DEFAULT_LAYER_TOPS_KM = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0]


@dataclass
class VoxelGrid:
    """3D atmospheric voxel grid."""

    lat_edges: np.ndarray    # (n_lat+1,) latitude bin edges [deg]
    lon_edges: np.ndarray    # (n_lon+1,) longitude bin edges [deg]
    height_edges_km: np.ndarray  # (n_layer+1,) height bin edges [km]

    @property
    def n_lat(self) -> int:
        return len(self.lat_edges) - 1

    @property
    def n_lon(self) -> int:
        return len(self.lon_edges) - 1

    @property
    def n_layers(self) -> int:
        return len(self.height_edges_km) - 1

    @property
    def n_voxels(self) -> int:
        return self.n_lat * self.n_lon * self.n_layers

    @property
    def layer_thicknesses_m(self) -> np.ndarray:
        return np.diff(self.height_edges_km) * 1000.0

    def voxel_index(self, i_lat: int, i_lon: int, i_layer: int) -> int:
        """Flat index for a voxel."""
        return i_layer * self.n_lat * self.n_lon + i_lat * self.n_lon + i_lon

    def voxel_center(self, i_lat: int, i_lon: int, i_layer: int) -> tuple:
        """Returns (lat_deg, lon_deg, height_km) of voxel center."""
        lat = (self.lat_edges[i_lat] + self.lat_edges[i_lat + 1]) / 2
        lon = (self.lon_edges[i_lon] + self.lon_edges[i_lon + 1]) / 2
        h = (self.height_edges_km[i_layer] + self.height_edges_km[i_layer + 1]) / 2
        return lat, lon, h


def create_grid(center_lat: float, center_lon: float,
                extent_deg: float = 2.0, n_horizontal: int = 4,
                layer_tops_km: list[float] | None = None) -> VoxelGrid:
    """Create a voxel grid centered on the network.

    Args:
        center_lat: Network center latitude [deg].
        center_lon: Network center longitude [deg].
        extent_deg: Half-width of horizontal grid [deg].
        n_horizontal: Grid cells per horizontal dimension.
        layer_tops_km: Layer top boundaries [km].

    Returns:
        VoxelGrid object.
    """
    if layer_tops_km is None:
        layer_tops_km = DEFAULT_LAYER_TOPS_KM

    lat_edges = np.linspace(center_lat - extent_deg, center_lat + extent_deg,
                            n_horizontal + 1)
    lon_edges = np.linspace(center_lon - extent_deg, center_lon + extent_deg,
                            n_horizontal + 1)
    height_edges = np.array([0.0] + list(layer_tops_km))

    return VoxelGrid(lat_edges=lat_edges, lon_edges=lon_edges,
                     height_edges_km=height_edges)


@dataclass
class SlantObservation:
    """A single slant delay observation through the atmosphere."""
    station_lat: float       # Station geodetic latitude [deg]
    station_lon: float       # Station geodetic longitude [deg]
    station_alt_km: float    # Station altitude [km]
    azimuth_deg: float       # Satellite azimuth [deg]
    elevation_deg: float     # Satellite elevation [deg]
    slant_wet_delay_m: float # Observed slant wet delay [m]
    sigma_m: float = 0.01   # Observation uncertainty [m]


def trace_ray(grid: VoxelGrid, obs: SlantObservation,
              max_height_km: float = 16.0, step_km: float = 0.1) -> dict[int, float]:
    """Trace a ray through the voxel grid and compute path lengths per voxel.

    Simple ray-marching through the atmosphere along the line of sight.

    Args:
        grid: Voxel grid.
        obs: Slant observation (station + satellite direction).
        max_height_km: Maximum tracing height [km].
        step_km: Ray step size [km].

    Returns:
        Dict mapping voxel_index → path_length_m through that voxel.
    """
    # Ray direction in local ENU → convert to lat/lon/height steps
    az_rad = np.radians(obs.azimuth_deg)
    el_rad = np.radians(obs.elevation_deg)

    # ENU components of unit ray direction
    de = np.sin(az_rad) * np.cos(el_rad)
    dn = np.cos(az_rad) * np.cos(el_rad)
    du = np.sin(el_rad)

    # Convert horizontal ENU rate to lat/lon rate
    # 1° lat ≈ 111.32 km, 1° lon ≈ 111.32 × cos(lat) km
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * np.cos(np.radians(obs.station_lat))

    dlat_per_km = dn / km_per_deg_lat
    dlon_per_km = de / km_per_deg_lon if km_per_deg_lon > 1.0 else 0.0
    dh_per_km = du  # height change per km along ray

    if dh_per_km < 0.01:
        return {}  # Nearly horizontal — skip

    # March along ray
    path_lengths = {}
    n_steps = int((max_height_km - obs.station_alt_km) / (step_km * dh_per_km)) + 1
    n_steps = min(n_steps, 100_000)

    lat = obs.station_lat
    lon = obs.station_lon
    h = obs.station_alt_km

    for _ in range(n_steps):
        lat += dlat_per_km * step_km
        lon += dlon_per_km * step_km
        h += dh_per_km * step_km

        if h > max_height_km or h < 0:
            break

        # Find voxel indices
        i_lat = np.searchsorted(grid.lat_edges, lat) - 1
        i_lon = np.searchsorted(grid.lon_edges, lon) - 1
        i_layer = np.searchsorted(grid.height_edges_km, h) - 1

        if (0 <= i_lat < grid.n_lat and 0 <= i_lon < grid.n_lon
                and 0 <= i_layer < grid.n_layers):
            idx = grid.voxel_index(i_lat, i_lon, i_layer)
            path_m = step_km * 1000.0  # Convert km step → m path
            path_lengths[idx] = path_lengths.get(idx, 0.0) + path_m

    return path_lengths


def build_observation_matrix(grid: VoxelGrid,
                             observations: list[SlantObservation]) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Build the sparse observation matrix A and observation vector y.

    y = A·x   where x is wet refractivity [ppm] per voxel.
    But observation is in meters, so: y[m] = sum(N_w[ppm] × 1e-6 × path[m])
    → We scale A to include the 1e-6 factor.

    Args:
        grid: Voxel grid.
        observations: List of slant observations.

    Returns:
        A: (n_obs, n_voxels) sparse matrix [m × ppm⁻¹].
        y: (n_obs,) observation vector [m].
        w: (n_obs,) weights [1/σ²].
    """
    n_obs = len(observations)
    A = lil_matrix((n_obs, grid.n_voxels))
    y = np.zeros(n_obs)
    w = np.zeros(n_obs)

    for i, obs in enumerate(observations):
        ray = trace_ray(grid, obs)
        for voxel_idx, path_m in ray.items():
            A[i, voxel_idx] = path_m * 1e-6  # Scale: delay = N_w[ppm] × 1e-6 × L[m]
        y[i] = obs.slant_wet_delay_m
        w[i] = 1.0 / obs.sigma_m**2

    return A.tocsr(), y, w


def solve_tomography(grid: VoxelGrid, observations: list[SlantObservation],
                     damping: float = 1.0) -> np.ndarray:
    """Solve for wet refractivity field using LSQR.

    Args:
        grid: Voxel grid.
        observations: Slant wet delay observations.
        damping: Tikhonov regularization parameter.

    Returns:
        x: (n_voxels,) wet refractivity [ppm].
    """
    A, y, w = build_observation_matrix(grid, observations)

    # Apply weights: √w · A · x = √w · y
    sqrt_w = np.sqrt(w)
    A_weighted = A.multiply(sqrt_w[:, np.newaxis])
    y_weighted = y * sqrt_w

    result = lsqr(A_weighted, y_weighted, damp=damping)
    x = result[0]

    # Enforce non-negative refractivity
    x = np.maximum(x, 0.0)

    logger.info(f"Tomography solved: {len(observations)} obs, {grid.n_voxels} voxels, "
                f"residual norm = {result[3]:.4f}")

    return x


def refractivity_to_delay(refractivity_ppm: np.ndarray, grid: VoxelGrid) -> np.ndarray:
    """Convert refractivity field to zenith wet delay per column.

    Returns:
        ztd_wet: (n_lat, n_lon) zenith wet delay [m].
    """
    x_3d = refractivity_ppm.reshape(grid.n_layers, grid.n_lat, grid.n_lon)
    thicknesses = grid.layer_thicknesses_m  # [m]

    # ZWD = sum over layers: N_w × 1e-6 × thickness
    zwd = np.zeros((grid.n_lat, grid.n_lon))
    for k in range(grid.n_layers):
        zwd += x_3d[k] * 1e-6 * thicknesses[k]

    return zwd


def simulate_tomography(
    center_lat: float = 59.92,
    center_lon: float = 10.79,
    n_stations: int = 6,
    n_satellites: int = 60,
    n_horizontal: int = 2,
    noise_m: float = 0.005,
    seed: int = 42,
    extent_deg: float = 0.3,
    damping: float = 0.1,
) -> dict:
    """Simulate atmospheric tomography.

    Creates a synthetic wet refractivity field, generates slant observations
    from multiple stations to multiple satellites, and solves for the field.

    Returns:
        Dict with grid, true_field, solved_field, observations, rms_error.
    """
    rng = np.random.default_rng(seed)

    grid = create_grid(center_lat, center_lon,
                       extent_deg=extent_deg, n_horizontal=n_horizontal)

    # Create synthetic refractivity: exponential vertical profile + horizontal variation
    true_field = np.zeros(grid.n_voxels)
    for k in range(grid.n_layers):
        h_center = (grid.height_edges_km[k] + grid.height_edges_km[k + 1]) / 2
        # Exponential profile: N_w ≈ 80 × exp(-h/2.2) [ppm]
        base = 80.0 * np.exp(-h_center / 2.2)
        for i in range(grid.n_lat):
            for j in range(grid.n_lon):
                # Add horizontal variation (±20%)
                horizontal_var = 1.0 + 0.2 * rng.standard_normal()
                idx = grid.voxel_index(i, j, k)
                true_field[idx] = max(base * horizontal_var, 0.0)

    # Generate station positions (distributed around center + center station)
    stations = []
    for i in range(n_stations - 1):
        angle = 2 * np.pi * i / (n_stations - 1)
        r = extent_deg * 0.4  # Within grid bounds
        s_lat = center_lat + r * np.cos(angle)
        s_lon = center_lon + r * np.sin(angle)
        stations.append((s_lat, s_lon, 0.1))  # 100m altitude
    stations.append((center_lat, center_lon, 0.1))  # Center station

    # Generate satellite directions (random az/el)
    observations = []
    for s_lat, s_lon, s_alt in stations:
        for _ in range(n_satellites):
            az = rng.uniform(0, 360)
            el = rng.uniform(15, 85)

            # Compute true slant delay through field
            obs_temp = SlantObservation(
                station_lat=s_lat, station_lon=s_lon, station_alt_km=s_alt,
                azimuth_deg=az, elevation_deg=el,
                slant_wet_delay_m=0.0,
            )
            ray = trace_ray(grid, obs_temp)
            true_delay = sum(true_field[idx] * 1e-6 * path_m
                             for idx, path_m in ray.items())
            true_delay += rng.normal(0, noise_m)

            obs = SlantObservation(
                station_lat=s_lat, station_lon=s_lon, station_alt_km=s_alt,
                azimuth_deg=az, elevation_deg=el,
                slant_wet_delay_m=true_delay,
                sigma_m=noise_m,
            )
            observations.append(obs)

    # Solve
    solved_field = solve_tomography(grid, observations, damping=damping)

    # Error metrics
    rms_error = np.sqrt(np.mean((solved_field - true_field)**2))
    correlation = np.corrcoef(solved_field, true_field)[0, 1] if np.std(true_field) > 0 else 0.0

    return {
        "grid": grid,
        "true_field": true_field,
        "solved_field": solved_field,
        "observations": observations,
        "rms_error_ppm": rms_error,
        "correlation": correlation,
        "n_stations": n_stations,
        "n_observations": len(observations),
    }
