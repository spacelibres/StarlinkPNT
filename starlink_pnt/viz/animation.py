"""3D Starlink constellation animation with Plotly.

Interactive globe with:
  - Animated satellite tracks (LEO orbits at 550 km)
  - Ground station markers
  - Signal geometry lines (receiver ↔ satellites)
  - Coverage footprint circles
  - Play/pause animation controls

Launch: ``python -m starlink_pnt.viz.animation``
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import plotly.graph_objects as go

# ── constants ──────────────────────────────────────────────────────────
R_EARTH = 6371.0  # km
R_ORBIT = R_EARTH + 550.0  # Starlink shell
DEG = np.pi / 180

# ── colour palette ─────────────────────────────────────────────────────
BG = "#0b0e17"
ACCENT = "#38bdf8"
ACCENT2 = "#818cf8"
ACCENT3 = "#34d399"
ACCENT4 = "#fb923c"
ACCENT5 = "#f472b6"
WARN = "#fbbf24"
TEXT = "#e2e8f0"
GRID_COL = "rgba(148,163,184,0.12)"
TEXT_DIM = "#94a3b8"
WATER = "#091a2a"
LAND = "#1c3d2a"
LAND_COAST = "#2dd4a0"
FONT = "Inter, -apple-system, system-ui, sans-serif"


# ── geometry helpers ───────────────────────────────────────────────────

def _latlon_to_xyz(lat_deg: float, lon_deg: float, r: float = R_EARTH) -> tuple:
    """Geodetic → Cartesian on sphere."""
    lat, lon = lat_deg * DEG, lon_deg * DEG
    x = r * np.cos(lat) * np.cos(lon)
    y = r * np.cos(lat) * np.sin(lon)
    z = r * np.sin(lat)
    return x, y, z


def _generate_orbit(inclination_deg: float, raan_deg: float,
                    n_points: int = 360, r: float = R_ORBIT) -> np.ndarray:
    """Generate one circular orbit (n_points × 3)."""
    inc = inclination_deg * DEG
    raan = raan_deg * DEG
    nu = np.linspace(0, 2 * np.pi, n_points)

    # Perifocal → ECI rotation
    x_pf = r * np.cos(nu)
    y_pf = r * np.sin(nu)

    # Simplified: assume argument of perigee = 0
    x = (np.cos(raan) * x_pf - np.sin(raan) * np.cos(inc) * y_pf)
    y = (np.sin(raan) * x_pf + np.cos(raan) * np.cos(inc) * y_pf)
    z = np.sin(inc) * y_pf

    return np.column_stack([x, y, z])


def _satellite_position(orbit: np.ndarray, true_anomaly_idx: int) -> np.ndarray:
    """Get satellite position at given orbit index."""
    return orbit[true_anomaly_idx % len(orbit)]


def _coverage_circle(sat_xyz: np.ndarray, n_pts: int = 60) -> np.ndarray:
    """Compute coverage footprint circle on Earth surface."""
    # Half-angle from satellite to Earth limb at min elevation 10°
    min_el_rad = 10 * DEG
    r_sat = np.linalg.norm(sat_xyz)
    # Earth central angle for min elevation
    rho = np.arcsin(R_EARTH / r_sat)
    arg = np.sin(min_el_rad + rho) / np.sin(rho + np.pi / 2 - min_el_rad)
    arg = np.clip(arg, -1.0, 1.0)
    eta = np.arccos(arg)
    half_angle = np.pi / 2 - min_el_rad - eta if np.isfinite(eta) else 0.1

    # Sub-satellite point
    r_norm = sat_xyz / r_sat
    lat_ss = np.arcsin(r_norm[2])
    lon_ss = np.arctan2(r_norm[1], r_norm[0])

    # Circle around sub-satellite point
    bearings = np.linspace(0, 2 * np.pi, n_pts)
    circle = np.zeros((n_pts, 3))

    for i, b in enumerate(bearings):
        lat_c = np.arcsin(
            np.sin(lat_ss) * np.cos(half_angle) +
            np.cos(lat_ss) * np.sin(half_angle) * np.cos(b)
        )
        dlon = np.arctan2(
            np.sin(b) * np.sin(half_angle) * np.cos(lat_ss),
            np.cos(half_angle) - np.sin(lat_ss) * np.sin(lat_c)
        )
        lon_c = lon_ss + dlon
        x, y, z = _latlon_to_xyz(np.degrees(lat_c), np.degrees(lon_c), R_EARTH * 1.002)
        circle[i] = [x, y, z]

    return circle


def _earth_sphere(n: int = 80) -> tuple:
    """Generate Earth sphere mesh with land/water coloring from Natural Earth."""
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = R_EARTH * np.outer(np.cos(u), np.sin(v))
    y = R_EARTH * np.outer(np.sin(u), np.sin(v))
    z = R_EARTH * np.outer(np.ones_like(u), np.cos(v))
    land_mask = _build_land_mask(n, n)
    return x, y, z, land_mask


# ── Natural Earth GeoJSON loader ──────────────────────────────────────

_GEOJSON_PATH = Path(__file__).resolve().parent.parent / "data" / "geo" / "ne_110m_land.geojson"


def _load_natural_earth() -> list[list[list[tuple[float, float]]]]:
    """Load Natural Earth 110m land polygons.

    Returns list of polygons, each polygon is a list of rings,
    each ring is a list of (lon, lat) tuples.
    """
    with open(_GEOJSON_PATH) as f:
        data = json.load(f)

    polygons = []
    for feat in data["features"]:
        geom = feat["geometry"]
        if geom["type"] == "Polygon":
            polygons.append(geom["coordinates"])
        elif geom["type"] == "MultiPolygon":
            for poly_coords in geom["coordinates"]:
                polygons.append(poly_coords)
    return polygons


def _point_in_polygon_ring(lat: float, lon: float,
                           ring: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon. Ring is [(lon, lat), ...]."""
    n = len(ring)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]  # lon, lat
        xj, yj = ring[j]
        if ((yi > lat) != (yj > lat)) and \
           (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _point_on_land(lat: float, lon: float,
                   polygons: list[list[list[tuple[float, float]]]]) -> bool:
    """Test if (lat, lon) is on land using Natural Earth polygons."""
    for poly_rings in polygons:
        # First ring is exterior
        if _point_in_polygon_ring(lat, lon, poly_rings[0]):
            # Check holes (interior rings)
            in_hole = False
            for hole in poly_rings[1:]:
                if _point_in_polygon_ring(lat, lon, hole):
                    in_hole = True
                    break
            if not in_hole:
                return True
    return False


def _build_land_mask(n_u: int, n_v: int) -> np.ndarray:
    """Build 2D land/water mask from Natural Earth data."""
    polygons = _load_natural_earth()
    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    mask = np.zeros((n_u, n_v))
    for i in range(n_u):
        lon_deg = np.degrees(u[i])
        if lon_deg > 180:
            lon_deg -= 360
        for j in range(n_v):
            lat_deg = 90 - np.degrees(v[j])
            if _point_on_land(lat_deg, lon_deg, polygons):
                mask[i, j] = 1.0
    return mask


# ── coastline outlines from Natural Earth ──────────────────────────────

def _coastlines() -> list[np.ndarray]:
    """Load coastline outlines from Natural Earth 110m land GeoJSON."""
    polygons = _load_natural_earth()
    result = []
    for poly_rings in polygons:
        # Use exterior ring only
        ring = poly_rings[0]
        pts = np.array([
            _latlon_to_xyz(lat, lon, R_EARTH * 1.002)
            for lon, lat in ring
        ])
        if len(pts) >= 3:
            result.append(pts)
    return result


# ── main animation builder ────────────────────────────────────────────

def create_constellation_animation(
    n_planes: int = 6,
    sats_per_plane: int = 8,
    inclination_deg: float = 53.0,
    n_frames: int = 120,
    frame_step_deg: float = 1.5,
    station_lat: float = 59.92,
    station_lon: float = 10.75,
) -> go.Figure:
    """Create animated 3D Starlink constellation visualization.

    Args:
        n_planes: Number of orbital planes.
        sats_per_plane: Satellites per plane.
        inclination_deg: Orbital inclination [deg].
        n_frames: Number of animation frames.
        frame_step_deg: True anomaly step per frame [deg].
        station_lat/lon: Ground station position.

    Returns:
        Plotly Figure with animation.
    """
    n_total = n_planes * sats_per_plane

    # Generate orbital planes
    orbits = []
    sat_phase_offsets = []
    for p in range(n_planes):
        raan = p * 360.0 / n_planes
        orbit = _generate_orbit(inclination_deg, raan, n_points=360)
        for s in range(sats_per_plane):
            phase = int(s * 360 / sats_per_plane)
            orbits.append(orbit)
            sat_phase_offsets.append(phase)

    # Ground station
    sx, sy, sz = _latlon_to_xyz(station_lat, station_lon)

    # Earth (with land/water mask)
    ex, ey, ez, land_mask = _earth_sphere(80)

    # Coastlines
    coastlines = _coastlines()

    # ── base traces (frame 0) ─────────────────────────────────────────

    traces = []

    # Earth sphere (land/water colored)
    traces.append(go.Surface(
        x=ex, y=ey, z=ez,
        colorscale=[[0, WATER], [1, LAND]],
        surfacecolor=land_mask,
        showscale=False,
        opacity=0.95,
        hoverinfo="skip",
        lighting=dict(ambient=0.65, diffuse=0.45, specular=0.05,
                      roughness=0.8, fresnel=0.1),
        name="Earth",
    ))

    # Coastline traces
    for ci, coast_pts in enumerate(coastlines):
        traces.append(go.Scatter3d(
            x=coast_pts[:, 0], y=coast_pts[:, 1], z=coast_pts[:, 2],
            mode="lines",
            line=dict(color=LAND_COAST, width=1.8),
            hoverinfo="skip",
            showlegend=False,
            name=f"coast_{ci}",
        ))

    # Orbital paths (thin lines)
    shown_planes = set()
    for i, orbit in enumerate(orbits):
        plane_idx = i // sats_per_plane
        if plane_idx not in shown_planes:
            shown_planes.add(plane_idx)
            traces.append(go.Scatter3d(
                x=orbit[:, 0], y=orbit[:, 1], z=orbit[:, 2],
                mode="lines",
                line=dict(color=ACCENT, width=0.5),
                opacity=0.15,
                hoverinfo="skip",
                showlegend=False,
                name=f"orbit_{plane_idx}",
            ))

    # Satellite markers (frame 0 positions)
    sat_x, sat_y, sat_z = [], [], []
    sat_labels = []
    for i in range(n_total):
        pos = orbits[i][sat_phase_offsets[i] % 360]
        sat_x.append(pos[0])
        sat_y.append(pos[1])
        sat_z.append(pos[2])
        p_idx = i // sats_per_plane + 1
        s_idx = i % sats_per_plane + 1
        sat_labels.append(f"Starlink P{p_idx}-S{s_idx}")

    sat_trace_idx = len(traces)
    traces.append(go.Scatter3d(
        x=sat_x, y=sat_y, z=sat_z,
        mode="markers",
        marker=dict(size=3, color=ACCENT, symbol="diamond",
                    line=dict(width=0)),
        text=sat_labels,
        hovertemplate="%{text}<br>x: %{x:.0f} km<br>y: %{y:.0f} km<br>z: %{z:.0f} km<br><i>Orbita LEO, h=550 km, v≈7.59 km/s</i><extra></extra>",
        name="Satelity",
        showlegend=True,
    ))

    # Ground station
    traces.append(go.Scatter3d(
        x=[sx], y=[sy], z=[sz],
        mode="markers+text",
        marker=dict(size=6, color=WARN, symbol="circle"),
        text=["📍 Stacja"],
        textposition="top center",
        textfont=dict(size=10, color=WARN),
        hovertemplate="Stacja naziemna<br>lat: %.2f°, lon: %.2f°<br><i>Odbiornik RTL-SDR + antena Ku-band</i><extra></extra>" % (station_lat, station_lon),
        name="Stacja",
        showlegend=True,
    ))

    # Signal lines to visible satellites (frame 0)
    sig_x, sig_y, sig_z = [], [], []
    visible_count = 0
    for i in range(n_total):
        pos = orbits[i][sat_phase_offsets[i] % 360]
        # Check elevation > 10°
        dx = np.array(pos) - np.array([sx, sy, sz])
        rng = np.linalg.norm(dx)
        # Approximate elevation
        station_norm = np.array([sx, sy, sz]) / np.linalg.norm([sx, sy, sz])
        sin_el = np.dot(dx, station_norm) / rng
        if sin_el > np.sin(10 * DEG):
            sig_x.extend([sx, pos[0], None])
            sig_y.extend([sy, pos[1], None])
            sig_z.extend([sz, pos[2], None])
            visible_count += 1

    sig_trace_idx = len(traces)
    traces.append(go.Scatter3d(
        x=sig_x, y=sig_y, z=sig_z,
        mode="lines",
        line=dict(color=ACCENT4, width=1.5),
        opacity=0.6,
        hoverinfo="skip",
        name=f"Sygnały ({visible_count} sat)",
        showlegend=True,
    ))

    # Coverage footprint for first visible satellite
    cov_trace_idx = len(traces)
    if visible_count > 0:
        first_vis_pos = None
        for i in range(n_total):
            pos = orbits[i][sat_phase_offsets[i] % 360]
            dx = np.array(pos) - np.array([sx, sy, sz])
            station_norm = np.array([sx, sy, sz]) / np.linalg.norm([sx, sy, sz])
            sin_el = np.dot(dx, station_norm) / np.linalg.norm(dx)
            if sin_el > np.sin(10 * DEG):
                first_vis_pos = pos
                break
        if first_vis_pos is not None:
            circle = _coverage_circle(np.array(first_vis_pos))
            traces.append(go.Scatter3d(
                x=circle[:, 0], y=circle[:, 1], z=circle[:, 2],
                mode="lines",
                line=dict(color=ACCENT5, width=2),
                opacity=0.5,
                hoverinfo="skip",
                name="Footprint",
                showlegend=True,
            ))
    else:
        traces.append(go.Scatter3d(
            x=[0], y=[0], z=[0], mode="markers",
            marker=dict(size=0, opacity=0),
            showlegend=False, name="Footprint",
        ))

    # ── animation frames ──────────────────────────────────────────────

    frames = []
    slider_steps = []

    for f in range(n_frames):
        step = int(f * frame_step_deg)

        # Update satellite positions
        f_sat_x, f_sat_y, f_sat_z = [], [], []
        for i in range(n_total):
            idx = (sat_phase_offsets[i] + step) % 360
            pos = orbits[i][idx]
            f_sat_x.append(pos[0])
            f_sat_y.append(pos[1])
            f_sat_z.append(pos[2])

        # Update signal lines
        f_sig_x, f_sig_y, f_sig_z = [], [], []
        f_vis_count = 0
        f_first_vis = None
        for i in range(n_total):
            idx_o = (sat_phase_offsets[i] + step) % 360
            pos = orbits[i][idx_o]
            dx = np.array(pos) - np.array([sx, sy, sz])
            rng = np.linalg.norm(dx)
            station_norm = np.array([sx, sy, sz]) / np.linalg.norm([sx, sy, sz])
            sin_el = np.dot(dx, station_norm) / rng
            if sin_el > np.sin(10 * DEG):
                f_sig_x.extend([sx, pos[0], None])
                f_sig_y.extend([sy, pos[1], None])
                f_sig_z.extend([sz, pos[2], None])
                f_vis_count += 1
                if f_first_vis is None:
                    f_first_vis = pos

        # Coverage circle
        if f_first_vis is not None:
            circle = _coverage_circle(np.array(f_first_vis))
            cov_x, cov_y, cov_z = circle[:, 0].tolist(), circle[:, 1].tolist(), circle[:, 2].tolist()
        else:
            cov_x, cov_y, cov_z = [0], [0], [0]

        frame_data = [
            go.Scatter3d(x=f_sat_x, y=f_sat_y, z=f_sat_z),
            go.Scatter3d(x=f_sig_x, y=f_sig_y, z=f_sig_z,
                         name=f"Sygnały ({f_vis_count} sat)"),
            go.Scatter3d(x=cov_x, y=cov_y, z=cov_z),
        ]

        t_min = f * frame_step_deg / 360 * 95.4  # approximate minutes
        frames.append(go.Frame(
            data=frame_data,
            traces=[sat_trace_idx, sig_trace_idx, cov_trace_idx],
            name=f"f{f}",
        ))
        slider_steps.append(dict(
            method="animate",
            args=[[f"f{f}"], dict(mode="immediate",
                                  frame=dict(duration=200, redraw=False),
                                  transition=dict(duration=50))],
            label=f"{t_min:.0f}m",
        ))

    # ── layout ────────────────────────────────────────────────────────

    fig = go.Figure(data=traces, frames=frames)

    fig.update_layout(
        title=dict(
            text="Konstelacja Starlink — animacja 3D",
            font=dict(family=FONT, size=18, color=TEXT),
            x=0.5,
        ),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(family=FONT, color=TEXT, size=11),
        showlegend=True,
        legend=dict(
            bgcolor="rgba(17,24,39,0.85)",
            bordercolor="rgba(56,189,248,0.2)",
            borderwidth=1,
            font=dict(size=10, color=TEXT),
            x=0.01, y=0.99,
        ),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor=BG,
            aspectmode="data",
            camera=dict(
                eye=dict(x=1.5, y=0.8, z=0.6),
                projection=dict(type="perspective"),
            ),
            uirevision="constant",
        ),
        margin=dict(l=0, r=0, t=50, b=80),
        height=750,

        # Animation controls
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.05, y=0.02,
            xanchor="left", yanchor="bottom",
            buttons=[
                dict(label="▶ Play",
                     method="animate",
                     args=[None, dict(
                         frame=dict(duration=200, redraw=False),
                         fromcurrent=True,
                         transition=dict(duration=50),
                         mode="immediate",
                     )]),
                dict(label="⏸ Pause",
                     method="animate",
                     args=[[None], dict(
                         frame=dict(duration=0, redraw=False),
                         mode="immediate",
                     )]),
            ],
            bgcolor="rgba(17,24,39,0.9)",
            bordercolor=ACCENT,
            font=dict(color=TEXT, size=12),
        )],

        sliders=[dict(
            active=0,
            steps=slider_steps,
            x=0.15, len=0.8,
            xanchor="left",
            y=0.02, yanchor="bottom",
            currentvalue=dict(
                prefix="Czas: ",
                font=dict(size=12, color=TEXT),
                visible=True,
            ),
            bgcolor="rgba(17,24,39,0.7)",
            bordercolor=ACCENT,
            borderwidth=1,
            activebgcolor=ACCENT,
            font=dict(color=TEXT_DIM, size=8),
            ticklen=3,
        )],

        # Info annotation
        annotations=[
            dict(
                text=(
                    f"<b>{n_total}</b> satelitów  •  "
                    f"<b>{n_planes}</b> płaszczyzn  •  "
                    f"inklinacja <b>{inclination_deg}°</b>  •  "
                    f"h = <b>550 km</b>  •  "
                    f"v ≈ <b>7.59 km/s</b>"
                ),
                x=0.5, y=1.0, xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=11, color=TEXT_DIM),
                bgcolor="rgba(17,24,39,0.7)",
                bordercolor="rgba(56,189,248,0.15)",
                borderwidth=1,
                borderpad=6,
            ),
            dict(
                text=(
                    "ℹ️ Najedź na satelitę, aby zobaczyć jego pozycję. "
                    "Pomarańczowe linie = sygnały LEO-PNT do stacji. "
                    "Różowy okrąg = footprint widoczności (elev > 10°)."
                ),
                x=0.5, y=-0.02, xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=10, color=TEXT_DIM),
                bgcolor="rgba(17,24,39,0.5)",
                borderpad=4,
            ),
        ],
    )

    return fig


# ── entry point ───────────────────────────────────────────────────────

def main():
    import sys
    print("🛰️  Generowanie animacji konstelacji…", file=sys.stderr)
    fig = create_constellation_animation()
    print("✅ Gotowe! Otwieranie przeglądarki…", file=sys.stderr)
    fig.show()


if __name__ == "__main__":
    main()
