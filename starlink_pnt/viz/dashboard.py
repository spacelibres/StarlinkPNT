"""Professional Starlink LEO-PNT interactive dashboard.

Dash + Plotly web dashboard with dark theme, 7 tabs:
  1. System Overview — KPI cards, skyplot, GDOP
  2. Kalman Filter — EKF convergence (7-state + full)
  3. Monte Carlo — SNR / sats / baseline performance curves
  4. Clock Sync — constellation clock ensemble
  5. Atmosphere — tomography + ionosphere
  6. Carrier Phase — LAMBDA ambiguity resolution
  7. E2E Pipeline — full signal processing chain

Launch: ``python -m starlink_pnt.viz.dashboard``
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, html, dcc, Input, Output, State
import dash_bootstrap_components as dbc

# ── colour palette (Nightfall) ─────────────────────────────────────────
BG = "#0b0e17"
CARD_BG = "#111827"
ACCENT = "#38bdf8"       # sky-400
ACCENT2 = "#818cf8"      # indigo-400
ACCENT3 = "#34d399"      # emerald-400
ACCENT4 = "#fb923c"      # orange-400
ACCENT5 = "#f472b6"      # pink-400
WARN = "#fbbf24"         # amber-400
ERR = "#ef4444"          # red-400
TEXT = "#e2e8f0"         # slate-200
TEXT_DIM = "#94a3b8"     # slate-400
GRID = "rgba(148,163,184,0.08)"
FONT = "Inter, -apple-system, system-ui, sans-serif"

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=12),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        margin=dict(l=50, r=20, t=40, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        colorway=[ACCENT, ACCENT2, ACCENT3, ACCENT4, ACCENT5, WARN, ERR],
    )
)

# ── helper layout builders ─────────────────────────────────────────────

def _kpi_card(title: str, value: str, subtitle: str = "", icon: str = ""):
    """Single KPI metric card."""
    return dbc.Card(
        dbc.CardBody([
            html.Div(icon, className="kpi-icon"),
            html.H4(value, className="kpi-value"),
            html.P(title, className="kpi-title"),
            html.Small(subtitle, className="kpi-sub"),
        ]),
        className="kpi-card",
    )


def _graph(fig_id: str, height: str = "400px"):
    return dcc.Graph(
        id=fig_id,
        config={"displayModeBar": True, "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
        style={"height": height},
    )


def _graph_with_info(fig_id: str, info_text: str, height: str = "400px"):
    """Graph wrapped with an info tooltip panel below."""
    return html.Div([
        _graph(fig_id, height),
        html.Div([
            html.Span("ℹ️", className="info-icon"),
            html.Span(info_text, className="info-text"),
        ], className="info-panel"),
    ])

# ── data generators  ──────────────────────────────────────────────────
# Wrap simulation calls (heavy), cached per session.

def _run_ekf_sim() -> dict:
    """7-state EKF simulation data."""
    from ..kalman import create_ekf, predict, update_tdoa
    from ..core.coordinates import geodetic_to_ecef

    rng = np.random.default_rng(42)
    true_pos = geodetic_to_ecef(59.92, 10.75, 30.0)
    ref_pos = geodetic_to_ecef(59.95, 10.80, 45.0)
    n_sats, n_epochs = 12, 60

    R_orbit = 6371e3 + 550e3
    sat_az = rng.uniform(0, 360, n_sats)
    sat_el = rng.uniform(25, 85, n_sats)

    init_pos = true_pos + rng.standard_normal(3) * 50.0
    ekf = create_ekf(init_pos)

    errors, sigmas, innovations = [], [], []
    for ep in range(n_epochs):
        t = ep * 1.0
        sat_pos = np.zeros((n_sats, 3))
        for j in range(n_sats):
            ang = np.radians(sat_az[j]) + 7500 / R_orbit * t
            el = np.radians(sat_el[j])
            sat_pos[j] = true_pos + R_orbit * np.array([
                np.cos(ang) * np.cos(el),
                np.sin(ang) * np.cos(el),
                np.sin(el),
            ])

        tdoa_true = np.array([
            np.linalg.norm(sat_pos[j] - true_pos) -
            np.linalg.norm(sat_pos[j] - ref_pos) + 150.0
            for j in range(n_sats)
        ])
        tdoa_meas = tdoa_true + rng.standard_normal(n_sats) * 3.0

        ekf = predict(ekf, 1.0)
        ekf = update_tdoa(ekf, sat_pos, ref_pos, tdoa_meas)

        err = np.linalg.norm(ekf.position_ecef - true_pos)
        sig = np.sqrt(np.sum(np.diag(ekf.P[:3, :3])))
        errors.append(err)
        sigmas.append(sig)
        innovations.append(ekf.innovation_history[-1] if ekf.innovation_history else 0)

    return dict(errors=errors, sigmas=sigmas, innovations=innovations,
                n_sats=n_sats, n_epochs=n_epochs)


def _run_full_ekf_sim() -> dict:
    from ..kalman_full import simulate_full_ekf
    return simulate_full_ekf(n_sats=12, n_epochs=60, seed=42)


def _run_monte_carlo_snr() -> dict:
    from ..monte_carlo import sweep_snr
    res = sweep_snr(n_trials=50, seed=42)
    return dict(x=res.parameter_values, mean=res.error_3d_mean,
                std=res.error_3d_std, p95=res.error_3d_p95,
                h=res.error_h_mean, v=res.error_v_mean,
                conv=res.convergence_rate, name=res.parameter_name)


def _run_monte_carlo_sats() -> dict:
    from ..monte_carlo import sweep_n_satellites
    res = sweep_n_satellites(n_trials=50, seed=42)
    return dict(x=res.parameter_values, mean=res.error_3d_mean,
                std=res.error_3d_std, p95=res.error_3d_p95,
                h=res.error_h_mean, v=res.error_v_mean,
                conv=res.convergence_rate, name=res.parameter_name)


def _run_monte_carlo_baseline() -> dict:
    from ..monte_carlo import sweep_baseline
    res = sweep_baseline(n_trials=50, seed=42)
    return dict(x=res.parameter_values, mean=res.error_3d_mean,
                std=res.error_3d_std, p95=res.error_3d_p95,
                h=res.error_h_mean, v=res.error_v_mean,
                conv=res.convergence_rate, name=res.parameter_name)


def _run_clock_sim() -> dict:
    from ..clock.estimator import simulate_constellation_clocks
    times, offsets = simulate_constellation_clocks(n_satellites=100, duration_s=7200, dt_s=10)
    return dict(times=times, offsets=offsets)


def _run_tomography_sim() -> dict:
    from ..gnss.tomography import simulate_tomography
    return simulate_tomography(n_stations=6, n_satellites=60, seed=42)


def _run_carrier_phase_sim() -> dict:
    from ..carrier_phase import simulate_ambiguity_resolution
    return simulate_ambiguity_resolution(n_sats=6, n_epochs=10, seed=42)


def _run_e2e_pipeline() -> dict:
    from ..pipeline import run_e2e_pipeline
    res = run_e2e_pipeline(n_satellites=8, snr_db=10.0, seed=42)
    return dict(
        error_3d=res.error_3d_m, error_enu=res.error_enu_m,
        tdoa_errors_ns=res.tdoa_errors_ns, tdoa_rms_ns=res.tdoa_rms_ns,
        solver_rms=res.solver_rms_m, gdop=res.gdop,
        converged=res.converged, n_sats=res.n_satellites,
    )


# ── plot builders ─────────────────────────────────────────────────────

def _fig_ekf_convergence(data: dict) -> go.Figure:
    epochs = list(range(data["n_epochs"]))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.65, 0.35],
                        subplot_titles=["Zbieżność pozycji EKF (7-stanów)",
                                        "Innowacje znormalizowane"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"],
                      title_text="Filtr Kalmana — 7 stanów",
                      showlegend=True, height=520)

    # Error + sigma band
    fig.add_trace(go.Scatter(
        x=epochs, y=data["errors"], name="Błąd 3D [m]",
        line=dict(color=ACCENT, width=2.5),
        hovertemplate="Epoka %{x}<br>Błąd pozycji: <b>%{y:.2f} m</b><br><i>Odległość euklidesowa (3D) między estymowaną a prawdziwą pozycją odbiornika</i><extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=epochs, y=data["sigmas"], name="σ (3D) [m]",
        line=dict(color=ACCENT2, width=1.5, dash="dash"),
        hovertemplate="Epoka %{x}<br>σ (3D): <b>%{y:.2f} m</b><br><i>Formalna niepewność (1σ) z macierzy kowariancji EKF — przedział ufności ~68%</i><extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=epochs + epochs[::-1],
        y=[s * 3 for s in data["sigmas"]] + [0] * len(epochs),
        fill="toself", fillcolor="rgba(56,189,248,0.08)",
        line=dict(width=0), name="3σ", showlegend=False,
    ), row=1, col=1)
    fig.update_yaxes(type="log", title_text="Błąd [m]", row=1, col=1)

    # Innovations
    fig.add_trace(go.Scatter(
        x=epochs, y=data["innovations"], name="NIS",
        mode="markers+lines",
        line=dict(color=ACCENT3, width=1), marker=dict(size=4),
        hovertemplate="Epoka %{x}<br>NIS: <b>%{y:.2f}</b><br><i>Normalized Innovation Squared — miara spójności filtru. Wartości ~1 = filtr optymalny. &gt;3 = filtr niedostrojony</i><extra></extra>",
    ), row=2, col=1)
    fig.add_hline(y=1, line=dict(color=WARN, dash="dot", width=1),
                  annotation_text="optymalny NIS=1",
                  annotation=dict(font_color=WARN, font_size=10),
                  row=2, col=1)
    fig.update_yaxes(title_text="NIS", row=2, col=1)
    fig.update_xaxes(title_text="Epoka", row=2, col=1)
    return fig


def _fig_full_ekf(data: dict) -> go.Figure:
    n = data["n_epochs"]
    epochs = list(range(n))
    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Błąd pozycji", "Błąd zegara",
                                        "Błąd ZWD troposfery", "Błąd VTEC jonosfery"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"],
                      title_text="Pełny EKF wielostanowy",
                      showlegend=False, height=520)

    fig.add_trace(go.Scatter(x=epochs, y=data["position_errors"],
                             line=dict(color=ACCENT, width=2),
                             hovertemplate="Epoka %{x}<br>Błąd pozycji: <b>%{y:.2f} m</b><br><i>Pełny EKF: pozycja + prędkość + zegar + troposfera + jonosfera + zegary satelitów</i><extra></extra>"), row=1, col=1)
    fig.update_yaxes(type="log", title_text="[m]", row=1, col=1)

    fig.add_trace(go.Scatter(x=epochs, y=data["clock_errors"],
                             line=dict(color=ACCENT2, width=2),
                             hovertemplate="Epoka %{x}<br>Błąd zegara: <b>%{y:.1f} m</b><br><i>Odchylenie biasu zegara odbiornika od prawdziwej wartości (w metrach = ns × c)</i><extra></extra>"), row=1, col=2)
    fig.update_yaxes(title_text="[m]", row=1, col=2)

    fig.add_trace(go.Scatter(x=epochs, y=[e * 100 for e in data["zwd_errors"]],
                             line=dict(color=ACCENT3, width=2),
                             hovertemplate="Epoka %{x}<br>Błąd ZWD: <b>%{y:.2f} cm</b><br><i>Zenith Wet Delay — opóźnienie troposferyczne w zenicie spowodowane parą wodną</i><extra></extra>"), row=2, col=1)
    fig.update_yaxes(title_text="[cm]", row=2, col=1)

    fig.add_trace(go.Scatter(x=epochs, y=data["vtec_errors"],
                             line=dict(color=ACCENT4, width=2),
                             hovertemplate="Epoka %{x}<br>Błąd VTEC: <b>%{y:.2f} TECU</b><br><i>Vertical Total Electron Content — gęstość elektronów w jonosferze. 1 TECU = 10¹⁶ e⁻/m²</i><extra></extra>"), row=2, col=2)
    fig.update_yaxes(title_text="[TECU]", row=2, col=2)
    for r in [1, 2]:
        for c in [1, 2]:
            fig.update_xaxes(title_text="Epoka", row=r, col=c)
    return fig


def _fig_monte_carlo(snr: dict, sats: dict, bl: dict) -> go.Figure:
    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Błąd vs SNR", "Błąd vs liczba satelitów",
                                        "Błąd vs linia bazowa", "Convergence rate"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"],
                      title_text="Analiza Monte Carlo",
                      showlegend=False, height=560)

    for col_i, d in enumerate([snr, sats, bl], 1):
        r = 1 if col_i <= 2 else 2
        c = col_i if col_i <= 2 else col_i - 2
        # Shaded P95
        x_rev = d["x"][::-1].tolist() if hasattr(d["x"], "tolist") else list(d["x"])[::-1]
        y_upper = d["p95"].tolist() if hasattr(d["p95"], "tolist") else list(d["p95"])
        fig.add_trace(go.Scatter(
            x=list(d["x"]) + x_rev,
            y=y_upper + [0] * len(x_rev),
            fill="toself", fillcolor="rgba(56,189,248,0.10)",
            line=dict(width=0), showlegend=False,
        ), row=r, col=c)
        fig.add_trace(go.Scatter(
            x=list(d["x"]), y=list(d["mean"]),
            line=dict(color=ACCENT, width=2.5), name="Średnia 3D",
            hovertemplate="%{x:.1f}<br>Średni błąd 3D: <b>%{y:.1f} m</b><br><i>Średnia ze 50 prób Monte Carlo — mierzy oczekiwaną dokładność pozycjonowania</i><extra></extra>",
        ), row=r, col=c)
        fig.add_trace(go.Scatter(
            x=list(d["x"]), y=list(d["h"]),
            line=dict(color=ACCENT3, width=1.5, dash="dash"), name="Poziomy",
            hovertemplate="%{x:.1f}<br>Błąd poziomy: <b>%{y:.1f} m</b><br><i>Składowa East-North — typowo lepsza niż składowa pionowa w nawigacji LEO</i><extra></extra>",
        ), row=r, col=c)
        fig.add_trace(go.Scatter(
            x=list(d["x"]), y=list(d["v"]),
            line=dict(color=ACCENT4, width=1.5, dash="dot"), name="Pionowy",
            hovertemplate="%{x:.1f}<br>Błąd pionowy: <b>%{y:.1f} m</b><br><i>Składowa Up — typowo gorsza z uwagi na geometrię TDOA (satelity głównie nad odbiornikiem)</i><extra></extra>",
        ), row=r, col=c)
        fig.update_yaxes(type="log", title_text="Błąd [m]", row=r, col=c)
        fig.update_xaxes(title_text=d["name"], row=r, col=c)

    # Convergence
    for col_i, d in enumerate([snr, sats, bl]):
        fig.add_trace(go.Scatter(
            x=list(d["x"]), y=(d["conv"] * 100).tolist(),
            name=d["name"],
            line=dict(width=2),
            hovertemplate="%{x:.1f}<br>Zbieżność: <b>%{y:.0f}%</b><br><i>Procent prób w których solver TDOA zbiegł do rozwiązania (Gauss-Newton &lt; 100 iteracji)</i><extra></extra>",
        ), row=2, col=2)
    fig.update_yaxes(title_text="Zbieżność [%]", range=[0, 105], row=2, col=2)
    fig.update_xaxes(title_text="Parametr", row=2, col=2)
    return fig


def _fig_clocks(data: dict) -> go.Figure:
    times_min = data["times"] / 60
    offsets = data["offsets"]
    n_show = min(20, len(offsets))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.55, 0.45],
                        subplot_titles=["Indywidualne zegary satelitów",
                                        "Średnia zespołowa"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"],
                      title_text="Synchronizacja zegarów konstelacji",
                      showlegend=False, height=520)

    for i in range(n_show):
        fig.add_trace(go.Scatter(
            x=times_min, y=offsets[i] * 1e9, opacity=0.35,
            line=dict(width=0.8),
            hovertemplate="t = %{x:.1f} min<br>Offset: <b>%{y:.1f} ns</b><br><i>Indywidualny offset zegara satelity — model: wielomian 3. stopnia + oscylacja termalna</i><extra></extra>",
        ), row=1, col=1)
    fig.update_yaxes(title_text="Offset [ns]", row=1, col=1)

    # Ensemble
    all_off = np.array(offsets)
    ensemble_mean = np.mean(all_off, axis=0) * 1e9
    ensemble_std = np.std(all_off, axis=0) * 1e9 / np.sqrt(len(offsets))

    fig.add_trace(go.Scatter(
        x=times_min, y=ensemble_mean, name="Średnia",
        line=dict(color=ACCENT, width=2.5),
        hovertemplate="t = %{x:.1f} min<br>Średnia: <b>%{y:.3f} ns</b><br><i>Średnia zespołowa N zegarów — redukuje szum o √N. Pasmo ±3σ pokazuje niepewność estymacji</i><extra></extra>",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=np.concatenate([times_min, times_min[::-1]]),
        y=np.concatenate([ensemble_mean + 3 * ensemble_std,
                          (ensemble_mean - 3 * ensemble_std)[::-1]]),
        fill="toself", fillcolor="rgba(56,189,248,0.15)",
        line=dict(width=0), showlegend=False,
    ), row=2, col=1)
    fig.update_yaxes(title_text="Średnia [ns]", row=2, col=1)
    fig.update_xaxes(title_text="Czas [min]", row=2, col=1)
    return fig


def _fig_tomography(data: dict) -> go.Figure:
    grid = data["grid"]
    true_f = data["true_field"]
    solved_f = data["solved_field"]
    n_layers = grid.n_layers

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Prawdziwe pole [ppm]",
                                        "Rekonstrukcja [ppm]",
                                        "Profil pionowy"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"],
                      title_text=f"Tomografia atmosferyczna  •  korelacja {data['correlation']:.3f}  •  RMS {data['rms_error_ppm']:.1f} ppm",
                      showlegend=False, height=420)

    # Reshape to 2D (lat×lon) for middle layer
    n_lat, n_lon = grid.n_lat, grid.n_lon
    mid_k = n_layers // 2
    for col_i, field in enumerate([true_f, solved_f], 1):
        layer = np.zeros((n_lat, n_lon))
        for i in range(n_lat):
            for j in range(n_lon):
                layer[i, j] = field[grid.voxel_index(i, j, mid_k)]
        fig.add_trace(go.Heatmap(
            z=layer, colorscale="Viridis",
            showscale=col_i == 2,
            colorbar=dict(title="ppm", x=0.68),
        ), row=1, col=col_i)
        fig.update_xaxes(title_text="Lon idx", row=1, col=col_i)
        fig.update_yaxes(title_text="Lat idx", row=1, col=col_i)

    # Vertical profiles (averaged horizontally)
    h_centers = [(grid.height_edges_km[k] + grid.height_edges_km[k + 1]) / 2
                 for k in range(n_layers)]
    true_profile = np.zeros(n_layers)
    solved_profile = np.zeros(n_layers)
    for k in range(n_layers):
        vals_t, vals_s = [], []
        for i in range(n_lat):
            for j in range(n_lon):
                vals_t.append(true_f[grid.voxel_index(i, j, k)])
                vals_s.append(solved_f[grid.voxel_index(i, j, k)])
        true_profile[k] = np.mean(vals_t)
        solved_profile[k] = np.mean(vals_s)

    fig.add_trace(go.Scatter(x=true_profile, y=h_centers, name="Prawdziwy",
                             line=dict(color=ACCENT, width=2.5),
                             hovertemplate="N_w = %{x:.1f} ppm<br>h = %{y:.1f} km<br><i>Prawdziwa refraktywność mokra — zanika eksponencjalnie z wysokością (skala ~2.2 km)</i><extra></extra>"), row=1, col=3)
    fig.add_trace(go.Scatter(x=solved_profile, y=h_centers, name="Rekonstrukcja",
                             line=dict(color=ACCENT4, width=2, dash="dash"),
                             hovertemplate="N_w = %{x:.1f} ppm<br>h = %{y:.1f} km<br><i>Rekonstrukcja LSQR — inwersja macierzy obserwacji z regularyzacją Tichonowa (tłumienie)</i><extra></extra>"), row=1, col=3)
    fig.update_xaxes(title_text="Refraktywność [ppm]", row=1, col=3)
    fig.update_yaxes(title_text="Wysokość [km]", row=1, col=3)
    return fig


def _fig_carrier_phase(data: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Prawdziwe vs estymowane N",
                                        "Wyniki LAMBDA"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"],
                      title_text="Rozwiązywanie niejednoznaczności fazy nośnej (Ku-band, λ=26.47 mm)",
                      showlegend=True, height=400)

    n_dd = data["n_dd"]
    true_N = data["true_ambiguities"]
    x = list(range(n_dd))

    fig.add_trace(go.Bar(x=x, y=true_N, name="Prawdziwe N",
                         marker_color=ACCENT, opacity=0.7,
                         hovertemplate="DD para %{x}<br>N = <b>%{y}</b><br><i>Prawdziwa całkowita niejednoznaczność fazy — do odzyskania z pomiarów podwójnych różnic</i><extra></extra>"), row=1, col=1)
    fig.update_xaxes(title_text="DD para", row=1, col=1)
    fig.update_yaxes(title_text="Niejednoznaczność N", row=1, col=1)

    # Ratio test comparison
    se = data["single_epoch"]
    me = data["multi_epoch"]
    categories = ["Jedna epoka", "Wiele epok"]
    ratios = [se["ratio"], me["ratio"]]
    colors = [ACCENT3 if se["correct"] else ERR,
              ACCENT3 if me["correct"] else ERR]
    fig.add_trace(go.Bar(x=categories, y=ratios, name="Ratio test",
                         marker_color=colors, text=[f"{r:.0f}" for r in ratios],
                         textposition="outside",
                         hovertemplate="%{x}<br>Ratio: <b>%{y:.0f}</b><br><i>Ratio test LAMBDA — stosunek 2. do 1. najlepszego kandydata. Ratio ≥ 3 → pewna fiksacja. Kolor zielony = poprawny wynik</i><extra></extra>"), row=1, col=2)
    fig.add_hline(y=3, line=dict(color=WARN, dash="dot", width=2),
                  annotation_text="próg = 3", row=1, col=2)
    fig.update_yaxes(type="log", title_text="Ratio test", row=1, col=2)
    return fig


def _fig_e2e_pipeline(data: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Błędy TDOA na satelit",
                                        "Błąd pozycji ENU"])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"],
                      title_text=f"Pipeline E2E  •  błąd 3D = {data['error_3d']:.2f} m  •  GDOP = {data['gdop']:.1f}",
                      showlegend=False, height=400)

    n = len(data["tdoa_errors_ns"])
    sat_labels = [f"SAT-{i+1}" for i in range(n)]

    colors = ["#34d399" if abs(e) < 5 else "#fbbf24" if abs(e) < 20 else "#ef4444"
              for e in data["tdoa_errors_ns"]]
    fig.add_trace(go.Bar(x=sat_labels, y=data["tdoa_errors_ns"],
                         marker_color=colors,
                         hovertemplate="%{x}<br>Błąd TDOA: <b>%{y:.2f} ns</b><br><i>Różnica między zmierzonym a prawdziwym TDOA. Zielony &lt;5 ns, żółty &lt;20 ns, czerwony &gt;20 ns. 1 ns ≈ 0.3 m</i><extra></extra>"), row=1, col=1)
    fig.update_yaxes(title_text="Błąd TDOA [ns]", row=1, col=1)

    enu = data["error_enu"]
    labels = ["East", "North", "Up"]
    vals = [float(enu[0]), float(enu[1]), float(enu[2])]
    colors2 = [ACCENT, ACCENT2, ACCENT3]
    fig.add_trace(go.Bar(x=labels, y=vals, marker_color=colors2,
                         text=[f"{v:.2f} m" for v in vals],
                         textposition="outside",
                         hovertemplate="%{x}<br>Błąd: <b>%{y:.2f} m</b><br><i>Składowe błędu w układzie ENU (East-North-Up) — lokalny układ odniesienia przy odbiorniku</i><extra></extra>"), row=1, col=2)
    fig.update_yaxes(title_text="Błąd [m]", row=1, col=2)
    return fig


# ── DASH APPLICATION ──────────────────────────────────────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
body { background: #0b0e17; color: #e2e8f0; font-family: Inter, sans-serif; margin: 0; }
.kpi-card {
    background: #111827; border: 1px solid rgba(56,189,248,0.15);
    border-radius: 12px; text-align: center; padding: 16px;
    transition: transform 0.2s, border-color 0.3s;
}
.kpi-card:hover { transform: translateY(-2px); border-color: #38bdf8; }
.kpi-icon { font-size: 28px; margin-bottom: 4px; }
.kpi-value { color: #38bdf8; font-size: 28px; font-weight: 700; margin: 4px 0; }
.kpi-title { color: #94a3b8; font-size: 13px; margin: 0; font-weight: 500; }
.kpi-sub { color: #64748b; font-size: 11px; }
.tab-panel { padding: 24px 0; }
.section-title { color: #e2e8f0; font-weight: 600; margin-bottom: 16px; font-size: 15px; }
.graph-card {
    background: #111827; border: 1px solid rgba(148,163,184,0.08);
    border-radius: 12px; padding: 16px; margin-bottom: 16px;
}
.brand-header {
    background: linear-gradient(135deg, #0b0e17 0%, #1e1b4b 100%);
    border-bottom: 1px solid rgba(56,189,248,0.2);
    padding: 18px 32px; display: flex; align-items: center; gap: 16px;
}
.brand-title { font-size: 22px; font-weight: 700; color: #e2e8f0; margin: 0; }
.brand-sub { font-size: 12px; color: #94a3b8; margin: 0; }
.brand-badge {
    background: rgba(56,189,248,0.15); color: #38bdf8; padding: 2px 10px;
    border-radius: 999px; font-size: 11px; font-weight: 600;
}
.info-panel {
    display: flex; align-items: flex-start; gap: 8px;
    background: rgba(56,189,248,0.06); border: 1px solid rgba(56,189,248,0.12);
    border-radius: 8px; padding: 10px 14px; margin-top: 8px;
    transition: opacity 0.3s;
}
.info-panel:hover { background: rgba(56,189,248,0.10); }
.info-icon { font-size: 16px; flex-shrink: 0; margin-top: 1px; }
.info-text { color: #94a3b8; font-size: 12px; line-height: 1.5; }
"""

def _app_layout() -> html.Div:
    return html.Div([
        # ── header
        html.Div([
            html.Div("🛰️", style={"fontSize": "32px"}),
            html.Div([
                html.H1("Starlink LEO-PNT", className="brand-title"),
                html.P("Passive Positioning System Dashboard", className="brand-sub"),
            ]),
            html.Span("v2.0", className="brand-badge"),
        ], className="brand-header"),

        dbc.Container([
            dcc.Tabs(id="main-tabs", value="tab-overview", children=[
                dcc.Tab(label="📊 Przegląd", value="tab-overview",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="🎯 Filtr Kalmana", value="tab-ekf",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="🎲 Monte Carlo", value="tab-mc",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="⏱️ Zegary", value="tab-clocks",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="🌍 Atmosfera", value="tab-atmo",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="📡 Faza nośna", value="tab-phase",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="🔗 Pipeline E2E", value="tab-e2e",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="📻 Spectrum / IQ", value="tab-spectrum",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="🔴 Live Monitor", value="tab-live",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
                dcc.Tab(label="📈 Jakość sygnału", value="tab-quality",
                        style={"backgroundColor": BG, "color": TEXT_DIM, "border": "none",
                               "padding": "10px 20px"},
                        selected_style={"backgroundColor": CARD_BG, "color": ACCENT,
                                        "borderTop": f"2px solid {ACCENT}",
                                        "borderLeft": "none", "borderRight": "none",
                                        "borderBottom": "none", "padding": "10px 20px"}),
            ], style={"marginTop": "16px"}),
            html.Div(id="tab-content"),

            # ── Precomputed data store
            dcc.Store(id="store-computed", data=None),
            dcc.Loading(id="loading", type="dot", color=ACCENT,
                        children=html.Div(id="loading-target")),
        ], fluid=True, style={"maxWidth": "1400px"}),
    ])


def _build_overview_tab(d: dict):
    ekf = d["ekf"]
    full = d["full_ekf"]
    e2e = d["e2e"]
    phase = d["carrier"]
    tomo = d["tomography"]
    clk = d["clocks"]

    return html.Div([
        # KPI row
        dbc.Row([
            dbc.Col(_kpi_card("Dokładność EKF (7-st)",
                              f'{ekf["errors"][-1]:.1f} m',
                              f'{ekf["n_sats"]} satelitów, {ekf["n_epochs"]} epok', "🎯"), md=2),
            dbc.Col(_kpi_card("Pełny EKF",
                              f'{full["final_position_error_m"]:.1f} m',
                              f'{full["n_states"]} stanów', "🧮"), md=2),
            dbc.Col(_kpi_card("Pipeline E2E",
                              f'{e2e["error_3d"]:.1f} m',
                              f'SNR 10 dB, {e2e["n_sats"]} sat', "🔗"), md=2),
            dbc.Col(_kpi_card("Ratio LAMBDA",
                              f'{phase["multi_epoch"]["ratio"]:.0f}',
                              "λ = 26.47 mm", "📡"), md=2),
            dbc.Col(_kpi_card("Tomografia",
                              f'{tomo["correlation"]:.3f}',
                              f'RMS {tomo["rms_error_ppm"]:.1f} ppm', "🌍"), md=2),
            dbc.Col(_kpi_card("Zegary σ_ens",
                              f'{np.std(np.mean(np.array(clk["offsets"]), axis=0)) * 1e9:.2f} ns',
                              f'{len(clk["offsets"])} satelitów', "⏱️"), md=2),
        ], className="g-3 mb-4"),

        # Dual graph row
        dbc.Row([
            dbc.Col(html.Div(
                _graph_with_info("fig-overview-ekf",
                    "Filtr Kalmana (EKF) estymuje pozycję odbiornika z pomiarów TDOA. "
                    "Niebieska linia = błąd 3D (powinien maleć). Przerywana = formalna niepewność (1σ). "
                    "Dolny panel: NIS (Normalized Innovation Squared) — jeśli oscyluje wokół 1, filtr jest optymalnie dostrojony.",
                    "360px"),
                className="graph-card"), md=6),
            dbc.Col(html.Div(
                _graph_with_info("fig-overview-e2e",
                    "Pipeline End-to-End: symulacja IQ → korelacja krzyżowa → ekstrakcja TDOA → solver pozycji. "
                    "Lewy wykres: błąd TDOA na satelit [ns] (1 ns ≈ 0.3 m). Prawy: błąd pozycji w lokalnym układzie ENU (East-North-Up).",
                    "360px"),
                className="graph-card"), md=6),
        ]),
    ], className="tab-panel")


def _build_ekf_tab():
    return html.Div([
        dbc.Row([
            dbc.Col(html.Div(
                _graph_with_info("fig-ekf7",
                    "EKF 7-stanowy: estymuje pozycję XYZ (3), prędkość (3) i bias zegara (1). "
                    "Górny panel: zbieżność błędu 3D z pasem ±3σ. Dolny: znormalizowane innowacje (NIS) — "
                    "wartości ~1 oznaczają optymalny filtr, >3 sugeruje niespójność modelu.",
                    "520px"),
                className="graph-card"), md=6),
            dbc.Col(html.Div(
                _graph_with_info("fig-ekf-full",
                    "Pełny EKF wielostanowy: jednoczesna estymacja pozycji, prędkości, zegara (bias + drift), "
                    "troposfery (ZWD + gradient), jonosfery (VTEC na satelit) i zegarów satelitów. "
                    "4 panele pokazują zbieżność najważniejszych składowych wektora stanu.",
                    "520px"),
                className="graph-card"), md=6),
        ]),
    ], className="tab-panel")


def _build_mc_tab():
    return html.Div([
        html.Div(
            _graph_with_info("fig-mc",
                "Analiza Monte Carlo: 50 prób dla każdej wartości parametru. "
                "Wykres 1: Błąd vs SNR — im wyższy stosunek sygnału do szumu, tym lepsza dokładność TDOA (ograniczenie Craméra-Rao). "
                "Wykres 2: Błąd vs liczba satelitów — więcej satelitów = lepsza geometria (niższy GDOP). "
                "Wykres 3: Błąd vs linia bazowa — odległość między stacją a reference station. "
                "Wykres 4: Procent zbieżnych rozwiązań. Zacieniowane pole = 95. percentyl.",
                "560px"),
            className="graph-card"),
    ], className="tab-panel")


def _build_clocks_tab():
    return html.Div([
        html.Div(
            _graph_with_info("fig-clocks",
                "Synchronizacja zegarów 100 satelitów Starlink. "
                "Górny panel: indywidualne offsety — każdy satelita ma zegar modelowany wielomianem + oscylacja termalna (okres ≈ okres orbitalny). "
                "Dolny panel: średnia zespołowa — uśredniając N zegarów, szum redukuje się o √N "
                "(dla 100 sat: 20 ns → ~0.2 ns). Pasmo ±3σ pokazuje niepewność średniej.",
                "520px"),
            className="graph-card"),
    ], className="tab-panel")


def _build_atmo_tab():
    return html.Div([
        html.Div(
            _graph_with_info("fig-tomo",
                "Tomografia atmosferyczna: rekonstrukcja 3D pola refraktywności mokrej z obserwacji opóźnień skośnych. "
                "Lewy heatmap: prawdziwe pole (warstwa środkowa). Środkowy: rekonstrukcja LSQR z regularyzacją Tichonowa. "
                "Prawy: profil pionowy — refraktywność zanika eksponencjalnie z wysokością (skala ~2.2 km). "
                "Korelacja ≈ 0.93 oznacza dobrą rekonstrukcję przy 6 stacjach i 60 satelitach.",
                "420px"),
            className="graph-card"),
    ], className="tab-panel")


def _build_phase_tab():
    return html.Div([
        html.Div(
            _graph_with_info("fig-phase",
                "Rozwiązywanie niejednoznaczności fazy nośnej algorytmem LAMBDA na częstotliwości Ku-band (λ = 26.47 mm). "
                "Lewy wykres: prawdziwe wartości niejednoznaczności N (liczby całkowite) — do odzyskania z zaszumionych pomiarów podwójnych różnic. "
                "Prawy: ratio test — stosunek drugiego do pierwszego najlepszego kandydata. "
                "Ratio ≥ 3 = pewna fiksacja. Zielony = poprawny wynik, czerwony = błąd.",
                "400px"),
            className="graph-card"),
    ], className="tab-panel")


def _build_e2e_tab():
    return html.Div([
        html.Div(
            _graph_with_info("fig-e2e",
                "Pipeline end-to-end: pełny łańcuch przetwarzania od symulacji IQ do estymacji pozycji. "
                "Etapy: generacja OFDM IQ na 2 stacjach → korelacja krzyżowa → ekstrakcja TDOA → solver Gauss-Newton. "
                "Lewy wykres: błąd TDOA na satelit (kolor: zielony <5 ns, żółty <20 ns, czerwony >20 ns). "
                "Prawy: składowe błędu ENU. GDOP (Geometric DOP) mierzy wpływ geometrii satelitów na dokładność.",
                "400px"),
            className="graph-card"),
    ], className="tab-panel")


def _build_spectrum_tab():
    return html.Div([
        html.Div([
            html.H5("📻 Analiza widmowa IQ", className="card-title"),
            html.P("Załaduj plik IQ (raw/cu8/cs8/ci16/wav/SigMF/npy) lub użyj demo.",
                   style={"color": TEXT_DIM, "fontSize": "13px"}),
            dbc.Row([
                dbc.Col([
                    dbc.Input(id="iq-file-path", type="text",
                              placeholder="Ścieżka do pliku IQ...",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=5),
                dbc.Col([
                    dbc.Input(id="iq-sample-rate", type="number", value=2.4e6,
                              placeholder="Sample rate [Hz]",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=2),
                dbc.Col([
                    dbc.Input(id="iq-center-freq", type="number", value=1.55e9,
                              placeholder="Center freq [Hz]",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=2),
                dbc.Col([
                    dbc.Button("Analizuj", id="btn-analyze-iq", color="primary",
                               className="w-100"),
                ], width=1),
                dbc.Col([
                    dbc.Button("Demo", id="btn-demo-iq", color="secondary",
                               className="w-100"),
                ], width=1),
            ], className="mb-3"),
        ], className="graph-card", style={"padding": "16px"}),

        dbc.Row([
            dbc.Col([
                html.Div(_graph("fig-spectrum-psd", "350px"), className="graph-card"),
            ], width=6),
            dbc.Col([
                html.Div(_graph("fig-spectrum-waterfall", "350px"), className="graph-card"),
            ], width=6),
        ]),
        dbc.Row([
            dbc.Col([
                html.Div(_graph("fig-spectrum-time", "300px"), className="graph-card"),
            ], width=6),
            dbc.Col([
                html.Div(id="spectrum-info-panel", className="graph-card",
                         style={"padding": "16px", "minHeight": "300px"}),
            ], width=6),
        ]),
    ], className="tab-panel")


def _build_live_tab():
    """Build the live spectrum monitor tab."""
    return html.Div([
        html.Div([
            html.H5("🔴 Live Spectrum Monitor", className="card-title"),
            html.P("Monitorowanie widma w czasie rzeczywistym z SDR.",
                   style={"color": TEXT_DIM, "fontSize": "13px"}),
            dbc.Row([
                dbc.Col([
                    dbc.Input(id="live-freq", type="number", value=1.55e9,
                              placeholder="Center freq [Hz]",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=2),
                dbc.Col([
                    dbc.Input(id="live-rate", type="number", value=2.4e6,
                              placeholder="Sample rate [Hz]",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=2),
                dbc.Col([
                    dbc.Input(id="live-gain", type="number", value=40.0,
                              placeholder="Gain [dB]",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=1),
                dbc.Col([
                    dbc.Input(id="live-interval", type="number", value=1.0,
                              placeholder="Interval [s]",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=1),
                dbc.Col([
                    dbc.Button("▶ Start", id="btn-live-start", color="success",
                               className="w-100"),
                ], width=1),
                dbc.Col([
                    dbc.Button("⏹ Stop", id="btn-live-stop", color="danger",
                               className="w-100"),
                ], width=1),
                dbc.Col([
                    dbc.Button("Demo", id="btn-live-demo", color="secondary",
                               className="w-100"),
                ], width=1),
            ], className="mb-3"),
        ], className="graph-card", style={"padding": "16px"}),

        # KPI row
        dbc.Row(id="live-kpi-row", className="g-3 mb-3"),

        # Graphs
        dbc.Row([
            dbc.Col(html.Div(_graph("fig-live-psd", "350px"), className="graph-card"), width=6),
            dbc.Col(html.Div(_graph("fig-live-waterfall", "350px"), className="graph-card"), width=6),
        ]),
        dbc.Row([
            dbc.Col(html.Div(_graph("fig-live-history", "300px"), className="graph-card"), width=6),
            dbc.Col(html.Div(id="live-detection-panel", className="graph-card",
                             style={"padding": "16px", "minHeight": "300px"}), width=6),
        ]),

        # Auto-refresh timer (hidden)
        dcc.Interval(id="live-interval-timer", interval=2000, disabled=True),
        dcc.Store(id="live-monitor-state", data={"running": False}),
    ], className="tab-panel")


def _build_quality_tab():
    """Build the signal quality metrics tab."""
    return html.Div([
        html.Div([
            html.H5("📈 Metryki jakości sygnału", className="card-title"),
            html.P("Analiza EVM, I/Q, SFDR i parametrów widmowych.",
                   style={"color": TEXT_DIM, "fontSize": "13px"}),
            dbc.Row([
                dbc.Col([
                    dbc.Input(id="qual-file-path", type="text",
                              placeholder="Ścieżka do pliku IQ...",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=5),
                dbc.Col([
                    dbc.Input(id="qual-sample-rate", type="number", value=2.4e6,
                              placeholder="Sample rate [Hz]",
                              style={"backgroundColor": BG, "color": TEXT, "border": f"1px solid {TEXT_DIM}"}),
                ], width=2),
                dbc.Col([
                    dbc.Button("Analizuj", id="btn-quality-analyze", color="primary",
                               className="w-100"),
                ], width=1),
                dbc.Col([
                    dbc.Button("Demo", id="btn-quality-demo", color="secondary",
                               className="w-100"),
                ], width=1),
            ], className="mb-3"),
        ], className="graph-card", style={"padding": "16px"}),

        # KPI row
        dbc.Row(id="quality-kpi-row", className="g-3 mb-3"),

        dbc.Row([
            dbc.Col(html.Div(_graph("fig-quality-constellation", "350px"), className="graph-card"), width=4),
            dbc.Col(html.Div(_graph("fig-quality-iq-hist", "350px"), className="graph-card"), width=4),
            dbc.Col(html.Div(id="quality-metrics-panel", className="graph-card",
                             style={"padding": "16px", "minHeight": "350px"}), width=4),
        ]),
    ], className="tab-panel")


# ── precompute all simulation data at startup ─────────────────────────

def _compute_all() -> dict:
    """Run all simulations once. Called at startup."""
    import sys
    print("⚡ Uruchamianie symulacji…", file=sys.stderr)

    ekf = _run_ekf_sim()
    print("  ✓ EKF 7-stanów", file=sys.stderr)
    full_ekf = _run_full_ekf_sim()
    print("  ✓ EKF pełny", file=sys.stderr)
    mc_snr = _run_monte_carlo_snr()
    print("  ✓ Monte Carlo SNR", file=sys.stderr)
    mc_sats = _run_monte_carlo_sats()
    print("  ✓ Monte Carlo satelity", file=sys.stderr)
    mc_bl = _run_monte_carlo_baseline()
    print("  ✓ Monte Carlo baseline", file=sys.stderr)
    clocks = _run_clock_sim()
    print("  ✓ Zegary", file=sys.stderr)
    tomo = _run_tomography_sim()
    print("  ✓ Tomografia", file=sys.stderr)
    carrier = _run_carrier_phase_sim()
    print("  ✓ Faza nośna", file=sys.stderr)
    e2e = _run_e2e_pipeline()
    print("  ✓ Pipeline E2E", file=sys.stderr)
    print("✅ Wszystkie symulacje gotowe!", file=sys.stderr)

    return dict(ekf=ekf, full_ekf=full_ekf,
                mc_snr=mc_snr, mc_sats=mc_sats, mc_bl=mc_bl,
                clocks=clocks, tomography=tomo, carrier=carrier, e2e=e2e)


# ── Dash application factory ──────────────────────────────────────────

def create_app() -> Dash:
    app = Dash(
        __name__,
        external_stylesheets=[dbc.themes.SLATE],
        suppress_callback_exceptions=True,
        title="Starlink LEO-PNT Dashboard",
    )

    # Inject custom CSS
    app.index_string = f"""<!DOCTYPE html>
<html>
<head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>{CSS}</style>
</head>
<body>
    {{%app_entry%}}
    {{%config%}}
    {{%scripts%}}
    {{%renderer%}}
</body>
</html>"""

    # Precompute data
    data = _compute_all()

    app.layout = _app_layout()

    # ── callbacks ──────────────────────────────────────────────────────

    @app.callback(
        Output("tab-content", "children"),
        Input("main-tabs", "value"),
    )
    def render_tab(tab):
        if tab == "tab-overview":
            return _build_overview_tab(data)
        if tab == "tab-ekf":
            return _build_ekf_tab()
        if tab == "tab-mc":
            return _build_mc_tab()
        if tab == "tab-clocks":
            return _build_clocks_tab()
        if tab == "tab-atmo":
            return _build_atmo_tab()
        if tab == "tab-phase":
            return _build_phase_tab()
        if tab == "tab-e2e":
            return _build_e2e_tab()
        if tab == "tab-spectrum":
            return _build_spectrum_tab()
        if tab == "tab-live":
            return _build_live_tab()
        if tab == "tab-quality":
            return _build_quality_tab()
        return html.Div()

    # Overview tab graphs
    @app.callback(
        Output("fig-overview-ekf", "figure"),
        Input("main-tabs", "value"),
    )
    def update_overview_ekf(tab):
        if tab != "tab-overview":
            return go.Figure()
        return _fig_ekf_convergence(data["ekf"])

    @app.callback(
        Output("fig-overview-e2e", "figure"),
        Input("main-tabs", "value"),
    )
    def update_overview_e2e(tab):
        if tab != "tab-overview":
            return go.Figure()
        return _fig_e2e_pipeline(data["e2e"])

    # EKF tab
    @app.callback(
        Output("fig-ekf7", "figure"),
        Input("main-tabs", "value"),
    )
    def update_ekf7(tab):
        if tab != "tab-ekf":
            return go.Figure()
        return _fig_ekf_convergence(data["ekf"])

    @app.callback(
        Output("fig-ekf-full", "figure"),
        Input("main-tabs", "value"),
    )
    def update_ekf_full(tab):
        if tab != "tab-ekf":
            return go.Figure()
        return _fig_full_ekf(data["full_ekf"])

    # Monte Carlo
    @app.callback(
        Output("fig-mc", "figure"),
        Input("main-tabs", "value"),
    )
    def update_mc(tab):
        if tab != "tab-mc":
            return go.Figure()
        return _fig_monte_carlo(data["mc_snr"], data["mc_sats"], data["mc_bl"])

    # Clocks
    @app.callback(
        Output("fig-clocks", "figure"),
        Input("main-tabs", "value"),
    )
    def update_clocks(tab):
        if tab != "tab-clocks":
            return go.Figure()
        return _fig_clocks(data["clocks"])

    # Atmosphere
    @app.callback(
        Output("fig-tomo", "figure"),
        Input("main-tabs", "value"),
    )
    def update_tomo(tab):
        if tab != "tab-atmo":
            return go.Figure()
        return _fig_tomography(data["tomography"])

    # Carrier phase
    @app.callback(
        Output("fig-phase", "figure"),
        Input("main-tabs", "value"),
    )
    def update_phase(tab):
        if tab != "tab-phase":
            return go.Figure()
        return _fig_carrier_phase(data["carrier"])

    # E2E
    @app.callback(
        Output("fig-e2e", "figure"),
        Input("main-tabs", "value"),
    )
    def update_e2e(tab):
        if tab != "tab-e2e":
            return go.Figure()
        return _fig_e2e_pipeline(data["e2e"])

    # ── Spectrum / IQ tab callbacks ───────────────────────────────────

    def _load_iq_for_analysis(filepath, sample_rate, center_freq):
        """Load IQ file or generate demo data."""
        if filepath:
            from pathlib import Path
            from ..signal.iq_loader import load_iq_file
            iq_data = load_iq_file(Path(filepath), sample_rate=sample_rate,
                                   center_freq=center_freq)
            return iq_data.samples, iq_data.sample_rate or sample_rate, iq_data.center_freq or center_freq
        return None, sample_rate, center_freq

    def _make_demo_iq(sample_rate):
        """Generate demo IQ with multiple tones."""
        rng = np.random.default_rng(42)
        dur = 0.05  # 50 ms
        n = int(dur * sample_rate)
        t = np.arange(n) / sample_rate
        sig = np.zeros(n, dtype=np.complex128)
        # Multiple tones simulating signals at different offsets
        for f_off, amp in [(-400e3, 0.8), (150e3, 1.0), (600e3, 0.5), (-100e3, 0.3)]:
            sig += amp * np.exp(1j * 2 * np.pi * f_off * t)
            # Add slow drift to some
            if abs(f_off) > 200e3:
                sig += amp * 0.3 * np.exp(1j * 2 * np.pi * (f_off + 50e3 * t / dur) * t)
        noise = np.sqrt(0.01) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        return (sig + noise).astype(np.complex64)

    @app.callback(
        [Output("fig-spectrum-psd", "figure"),
         Output("fig-spectrum-waterfall", "figure"),
         Output("fig-spectrum-time", "figure"),
         Output("spectrum-info-panel", "children")],
        [Input("btn-analyze-iq", "n_clicks"),
         Input("btn-demo-iq", "n_clicks")],
        [State("iq-file-path", "value"),
         State("iq-sample-rate", "value"),
         State("iq-center-freq", "value")],
        prevent_initial_call=True,
    )
    def update_spectrum(n_analyze, n_demo, filepath, sample_rate, center_freq):
        from dash import ctx
        from ..signal.spectrum import compute_psd, compute_waterfall, find_peaks as find_spec_peaks

        sample_rate = float(sample_rate or 2.4e6)
        center_freq = float(center_freq or 0)

        triggered = ctx.triggered_id
        iq = None

        if triggered == "btn-demo-iq":
            iq = _make_demo_iq(sample_rate)
        elif triggered == "btn-analyze-iq" and filepath:
            try:
                iq, sample_rate, center_freq = _load_iq_for_analysis(
                    filepath, sample_rate, center_freq)
            except Exception as e:
                err_div = html.Div([
                    html.H5("❌ Błąd", style={"color": ERR}),
                    html.P(str(e), style={"color": TEXT_DIM}),
                ])
                return go.Figure(), go.Figure(), go.Figure(), err_div

        if iq is None:
            empty = go.Figure()
            empty.update_layout(**PLOTLY_TEMPLATE["layout"])
            return empty, empty, empty, html.Div("Brak danych")

        cf = center_freq if center_freq else None

        # PSD
        spec = compute_psd(iq, sample_rate, nfft=4096, center_freq=cf)
        fig_psd = go.Figure()
        fig_psd.add_trace(go.Scatter(
            x=spec.freqs_hz / 1e6, y=spec.power_dbfs,
            mode="lines", line=dict(color=ACCENT, width=1),
            name="PSD",
        ))
        fig_psd.add_hline(y=spec.noise_floor_db, line=dict(color=WARN, dash="dot", width=1),
                          annotation_text=f"Noise floor: {spec.noise_floor_db:.1f} dB")
        fig_psd.update_layout(**PLOTLY_TEMPLATE["layout"],
                              title="Power Spectral Density",
                              xaxis_title="Frequency [MHz]", yaxis_title="Power [dBFS]")

        # Waterfall
        wf = compute_waterfall(iq, sample_rate, nfft=2048, center_freq=cf)
        fig_wf = go.Figure(data=go.Heatmap(
            x=wf.times_s * 1000, y=wf.freqs_hz / 1e6, z=wf.power_dbfs,
            colorscale="Viridis", colorbar=dict(title="dBFS"),
        ))
        fig_wf.update_layout(**PLOTLY_TEMPLATE["layout"],
                             title="Waterfall",
                             xaxis_title="Time [ms]", yaxis_title="Frequency [MHz]")

        # Time domain (amplitude)
        max_pts = 10000
        step = max(1, len(iq) // max_pts)
        t_ms = np.arange(0, len(iq), step) / sample_rate * 1000
        amp = np.abs(iq[::step])
        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(
            x=t_ms, y=amp,
            mode="lines", line=dict(color=ACCENT3, width=1),
            name="|IQ|",
        ))
        fig_time.update_layout(**PLOTLY_TEMPLATE["layout"],
                               title="Time Domain (Amplitude)",
                               xaxis_title="Time [ms]", yaxis_title="Amplitude")

        # Peaks table
        peaks = find_spec_peaks(spec, min_snr_db=6.0)
        peak_rows = []
        for i, p in enumerate(peaks[:15]):
            peak_rows.append(html.Tr([
                html.Td(f"{i+1}", style={"color": TEXT_DIM}),
                html.Td(f"{p.freq_hz/1e6:.4f} MHz", style={"color": ACCENT}),
                html.Td(f"{p.power_db:.1f} dB"),
                html.Td(f"{p.snr_db:.1f} dB", style={"color": ACCENT3}),
                html.Td(f"{p.bandwidth_hz/1e3:.1f} kHz"),
            ]))

        info = html.Div([
            html.H5(f"Analiza — {len(iq):,} próbek", style={"color": ACCENT}),
            html.P(f"Fs: {sample_rate/1e6:.3f} MS/s | "
                   f"Czas: {len(iq)/sample_rate*1000:.1f} ms | "
                   f"RBW: {spec.rbw_hz:.0f} Hz | "
                   f"Noise floor: {spec.noise_floor_db:.1f} dBFS",
                   style={"color": TEXT_DIM, "fontSize": "13px"}),
            html.H6(f"Znalezione piki: {len(peaks)}", className="mt-2"),
            dbc.Table([
                html.Thead(html.Tr([
                    html.Th("#"), html.Th("Freq"), html.Th("Power"),
                    html.Th("SNR"), html.Th("BW (-3dB)"),
                ])),
                html.Tbody(peak_rows),
            ], bordered=False, dark=True, hover=True, size="sm",
               style={"fontSize": "12px"}) if peak_rows else html.P("Brak pików powyżej progu"),
        ])

        return fig_psd, fig_wf, fig_time, info

    # ── Live Monitor tab callbacks ────────────────────────────────────

    # Shared monitor instance for the app session
    _live_monitor = {"instance": None}

    def _make_demo_monitor_snap():
        """Generate a demo snapshot without SDR hardware."""
        rng = np.random.default_rng()
        sr = 2.4e6
        dur = 0.05
        n = int(dur * sr)
        t = np.arange(n) / sr
        sig = np.zeros(n, dtype=np.complex64)
        # Drifting tones simulating LEO signals
        for f_off, amp, drift in [(-300e3, 0.7, 20e3), (200e3, 1.0, -15e3), (500e3, 0.4, 30e3)]:
            sig += amp * np.exp(1j * 2 * np.pi * (f_off + drift * t / dur) * t)
        noise = np.sqrt(0.02) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        iq = (sig + noise).astype(np.complex64)

        from ..signal.spectrum import compute_psd, compute_waterfall, find_peaks as find_spec_peaks
        from ..signal.detector import scan_for_starlink
        from datetime import datetime, timezone

        spec = compute_psd(iq, sr, nfft=4096)
        peaks = find_spec_peaks(spec, min_snr_db=6.0)
        wf = compute_waterfall(iq, sr, nfft=2048)
        det = scan_for_starlink(iq, sr)

        return {
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "psd_freqs": spec.freqs_hz.tolist(),
            "psd_power": spec.power_dbfs.tolist(),
            "noise_floor_db": spec.noise_floor_db,
            "peak_power_db": spec.peak_power_db,
            "snr_db": spec.snr_db,
            "n_peaks": len(peaks),
            "peaks": [{"freq_hz": p.freq_hz, "power_db": p.power_db,
                        "snr_db": p.snr_db} for p in peaks[:10]],
            "wf_freqs": wf.freqs_hz.tolist(),
            "wf_times": wf.times_s.tolist(),
            "wf_power": wf.power_dbfs.tolist(),
            "n_signals": len(det.signals),
            "n_starlink": sum(1 for s in det.signals if s.is_starlink_candidate),
            "signals": [{"freq": s.center_freq_hz, "power": s.power_db,
                         "drift": s.doppler_rate_hz_s, "conf": s.confidence,
                         "starlink": s.is_starlink_candidate}
                        for s in det.signals[:10]],
        }

    @app.callback(
        [Output("fig-live-psd", "figure"),
         Output("fig-live-waterfall", "figure"),
         Output("fig-live-history", "figure"),
         Output("live-detection-panel", "children"),
         Output("live-kpi-row", "children")],
        [Input("btn-live-demo", "n_clicks"),
         Input("live-interval-timer", "n_intervals")],
        prevent_initial_call=True,
    )
    def update_live_monitor(n_demo, n_intervals):
        snap = _make_demo_monitor_snap()

        # PSD
        fig_psd = go.Figure()
        fig_psd.add_trace(go.Scatter(
            x=np.array(snap["psd_freqs"]) / 1e6, y=snap["psd_power"],
            mode="lines", line=dict(color=ACCENT, width=1), name="PSD",
        ))
        fig_psd.add_hline(y=snap["noise_floor_db"], line=dict(color=WARN, dash="dot", width=1),
                          annotation_text=f"NF: {snap['noise_floor_db']:.1f} dB")
        fig_psd.update_layout(**PLOTLY_TEMPLATE["layout"],
                              title=f"Live PSD — {snap['timestamp']}",
                              xaxis_title="Frequency [MHz]", yaxis_title="Power [dBFS]")

        # Waterfall
        fig_wf = go.Figure(data=go.Heatmap(
            x=np.array(snap["wf_times"]) * 1000,
            y=np.array(snap["wf_freqs"]) / 1e6,
            z=snap["wf_power"],
            colorscale="Viridis", colorbar=dict(title="dBFS"),
        ))
        fig_wf.update_layout(**PLOTLY_TEMPLATE["layout"],
                             title="Live Waterfall",
                             xaxis_title="Time [ms]", yaxis_title="Frequency [MHz]")

        # SNR history (placeholder with current value)
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=snap["snr_db"],
            title={"text": "Peak SNR [dB]"},
            gauge={
                "axis": {"range": [0, 40]},
                "bar": {"color": ACCENT},
                "steps": [
                    {"range": [0, 10], "color": "rgba(239,68,68,0.2)"},
                    {"range": [10, 20], "color": "rgba(251,191,36,0.2)"},
                    {"range": [20, 40], "color": "rgba(52,211,153,0.2)"},
                ],
                "threshold": {"line": {"color": ACCENT3, "width": 2}, "value": 15},
            },
        ))
        fig_hist.update_layout(**PLOTLY_TEMPLATE["layout"], height=280)

        # Detection panel
        sig_rows = []
        for i, s in enumerate(snap["signals"]):
            is_sl = "✓" if s["starlink"] else "—"
            sig_rows.append(html.Tr([
                html.Td(str(i + 1), style={"color": TEXT_DIM}),
                html.Td(f"{s['freq']/1e6:.4f} MHz", style={"color": ACCENT}),
                html.Td(f"{s['power']:.1f} dB"),
                html.Td(f"{s['drift']:.0f} Hz/s"),
                html.Td(is_sl, style={"color": ACCENT3 if s["starlink"] else TEXT_DIM}),
                html.Td(f"{s['conf']:.0%}"),
            ]))

        det_panel = html.Div([
            html.H5(f"Detekcja: {snap['n_signals']} sygnałów ({snap['n_starlink']} Starlink)",
                     style={"color": ACCENT}),
            dbc.Table([
                html.Thead(html.Tr([
                    html.Th("#"), html.Th("Freq"), html.Th("Power"),
                    html.Th("Drift"), html.Th("SL?"), html.Th("Conf"),
                ])),
                html.Tbody(sig_rows),
            ], bordered=False, dark=True, hover=True, size="sm",
               style={"fontSize": "12px"}) if sig_rows else html.P("Brak sygnałów"),
        ])

        # KPIs
        kpi_row = [
            dbc.Col(_kpi_card("Noise Floor", f"{snap['noise_floor_db']:.1f} dB", "", "📊"), md=2),
            dbc.Col(_kpi_card("Peak SNR", f"{snap['snr_db']:.1f} dB", "", "📡"), md=2),
            dbc.Col(_kpi_card("Piki", str(snap["n_peaks"]), "", "🔍"), md=2),
            dbc.Col(_kpi_card("Sygnały", str(snap["n_signals"]), "", "📶"), md=2),
            dbc.Col(_kpi_card("Starlink", str(snap["n_starlink"]), "", "🛰️"), md=2),
            dbc.Col(_kpi_card("Czas", snap["timestamp"], "", "⏱️"), md=2),
        ]

        return fig_psd, fig_wf, fig_hist, det_panel, kpi_row

    # ── Signal Quality tab callbacks ──────────────────────────────────

    def _make_quality_demo():
        """Generate demo quality data."""
        rng = np.random.default_rng(42)
        sr = 2.4e6
        n = int(0.05 * sr)
        t = np.arange(n) / sr
        sig = np.exp(1j * 2 * np.pi * 200e3 * t)
        noise = np.sqrt(0.01) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        return (sig + noise).astype(np.complex64), sr

    @app.callback(
        [Output("fig-quality-constellation", "figure"),
         Output("fig-quality-iq-hist", "figure"),
         Output("quality-metrics-panel", "children"),
         Output("quality-kpi-row", "children")],
        [Input("btn-quality-analyze", "n_clicks"),
         Input("btn-quality-demo", "n_clicks")],
        [State("qual-file-path", "value"),
         State("qual-sample-rate", "value")],
        prevent_initial_call=True,
    )
    def update_quality(n_analyze, n_demo, filepath, sample_rate):
        from dash import ctx
        from ..signal.quality import quality_report

        sample_rate = float(sample_rate or 2.4e6)
        iq = None

        triggered = ctx.triggered_id
        if triggered == "btn-quality-demo":
            iq, sample_rate = _make_quality_demo()
        elif triggered == "btn-quality-analyze" and filepath:
            from pathlib import Path
            from ..signal.iq_loader import load_iq_file
            iq_data = load_iq_file(Path(filepath), sample_rate=sample_rate)
            iq = iq_data.samples
            sample_rate = iq_data.sample_rate or sample_rate

        if iq is None:
            empty = go.Figure()
            empty.update_layout(**PLOTLY_TEMPLATE["layout"])
            return empty, empty, html.Div("Brak danych"), []

        report = quality_report(iq, sample_rate)

        # Constellation diagram (I/Q scatter, decimated)
        max_pts = 5000
        step = max(1, len(iq) // max_pts)
        iq_dec = iq[::step]
        fig_const = go.Figure()
        fig_const.add_trace(go.Scattergl(
            x=iq_dec.real, y=iq_dec.imag,
            mode="markers",
            marker=dict(size=2, color=ACCENT, opacity=0.5),
            name="I/Q",
        ))
        fig_const.update_layout(**PLOTLY_TEMPLATE["layout"],
                                title="Konstelacja I/Q",
                                xaxis_title="I", yaxis_title="Q",
                                xaxis=dict(scaleanchor="y", scaleratio=1))

        # I/Q histogram
        fig_hist = make_subplots(rows=1, cols=2, subplot_titles=("I", "Q"))
        fig_hist.add_trace(go.Histogram(
            x=iq_dec.real, nbinsx=100,
            marker_color=ACCENT, opacity=0.7, name="I",
        ), row=1, col=1)
        fig_hist.add_trace(go.Histogram(
            x=iq_dec.imag, nbinsx=100,
            marker_color=ACCENT2, opacity=0.7, name="Q",
        ), row=1, col=2)
        fig_hist.update_layout(**PLOTLY_TEMPLATE["layout"],
                               title="Rozkład I/Q", showlegend=False)

        # Metrics panel
        iq_s = report.iq_stats
        sp = report.spectral
        rows = [
            ("Średnia moc", f"{iq_s.mean_power_dbfs:.1f} dBFS"),
            ("Moc szczytowa", f"{iq_s.peak_power_dbfs:.1f} dBFS"),
            ("Crest factor", f"{iq_s.crest_factor_db:.1f} dB"),
            ("DC offset I", f"{iq_s.dc_offset_i:.6f}"),
            ("DC offset Q", f"{iq_s.dc_offset_q:.6f}"),
            ("I/Q imbalance", f"{iq_s.iq_imbalance:.4f}"),
            ("Błąd fazy I/Q", f"{iq_s.iq_phase_error_deg:.3f}°"),
            ("Clipping", f"{iq_s.clipping_ratio:.4%}"),
            ("─── Widmo ───", ""),
            ("Noise floor", f"{sp.noise_floor_db:.1f} dB"),
            ("Peak SNR", f"{sp.peak_snr_db:.1f} dB"),
            ("SFDR", f"{sp.spurious_free_dynamic_range_db:.1f} dB"),
            ("OBW (99%)", f"{sp.occupied_bandwidth_hz/1e3:.1f} kHz"),
            ("Channel power", f"{sp.channel_power_db:.1f} dB"),
            ("Spectral flatness", f"{sp.spectral_flatness:.4f}"),
        ]
        if report.evm:
            rows.extend([
                ("─── EVM ───", ""),
                ("EVM RMS", f"{report.evm.evm_rms_percent:.1f}%"),
                ("EVM Peak", f"{report.evm.evm_peak_percent:.1f}%"),
                ("EVM [dB]", f"{report.evm.evm_db:.1f} dB"),
                ("Symbole", str(report.evm.n_symbols)),
            ])

        metrics_rows = [html.Tr([
            html.Td(name, style={"color": ACCENT if "───" in name else TEXT_DIM}),
            html.Td(val, style={"fontWeight": "bold"}),
        ]) for name, val in rows]

        panel = html.Div([
            html.H5("Metryki jakości", style={"color": ACCENT}),
            dbc.Table([html.Tbody(metrics_rows)],
                      bordered=False, dark=True, size="sm",
                      style={"fontSize": "12px"}),
        ])

        # KPIs
        kpi_row = [
            dbc.Col(_kpi_card("Mean Power", f"{iq_s.mean_power_dbfs:.1f} dBFS", "", "📊"), md=2),
            dbc.Col(_kpi_card("SNR", f"{sp.peak_snr_db:.1f} dB", "", "📡"), md=2),
            dbc.Col(_kpi_card("SFDR", f"{sp.spurious_free_dynamic_range_db:.1f} dB", "", "📏"), md=2),
            dbc.Col(_kpi_card("I/Q Imbalance", f"{iq_s.iq_imbalance:.4f}", "ideal=1.0", "⚖️"), md=2),
        ]
        if report.evm:
            kpi_row.append(
                dbc.Col(_kpi_card("EVM RMS", f"{report.evm.evm_rms_percent:.1f}%", "", "📐"), md=2))

        return fig_const, fig_hist, panel, kpi_row

    return app


# ── entry point ───────────────────────────────────────────────────────

def main():
    app = create_app()
    import webbrowser
    import threading
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8050")).start()
    app.run(debug=False, host="127.0.0.1", port=8050)


if __name__ == "__main__":
    main()
