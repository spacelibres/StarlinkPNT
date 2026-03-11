"""Extended Kalman Filter — full multi-state LEO-PNT estimator.

Modular state vector with configurable blocks:

  Block           States   Description
  ─────────────   ──────   ───────────────────────────────────
  Receiver pos      3      ECEF position [m]
  Receiver vel      3      ECEF velocity [m/s]
  Clock bias        1      Receiver clock × c [m]
  Clock drift       1      Clock drift × c [m/s]
  Tropo ZWD         1      Zenith wet delay [m]
  Tropo gradient    2      N-S / E-W gradient [m]
  Iono VTEC       N_sat    Vertical TEC per sat [TECU]
  Sat clock       N_sat    Per-satellite clock offset × c [m]
  HW biases         B      Receiver hardware biases [m]

Total states: 11 + 2·N_sat + B

For 60 satellites, B=3: 11 + 120 + 3 = 134 states.

Measurements:
  - TDOA (range differences) [m]
  - Doppler (range-rate differences) [m/s]
  - ZTD constraint from GNSS network [m]
  - Ionosphere constraint from IONEX [TECU]
"""

import logging
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

logger = logging.getLogger(__name__)

C_LIGHT = 299_792_458.0  # speed of light [m/s]
KU_FREQ = 11.325e9        # Ku-band center [Hz]
K_IONO = 40.3             # ionospheric constant [m³/s²]


# ── State layout ───────────────────────────────────────────────────────

class StateBlock(NamedTuple):
    """Contiguous block in the state vector."""
    offset: int
    size: int

    @property
    def sl(self) -> slice:
        return slice(self.offset, self.offset + self.size)


@dataclass
class StateLayout:
    """Describes where each sub-state lives in the full state vector."""
    pos: StateBlock          # 3: ECEF position [m]
    vel: StateBlock          # 3: ECEF velocity [m/s]
    clk_bias: StateBlock     # 1: receiver clock bias × c [m]
    clk_drift: StateBlock    # 1: receiver clock drift × c [m/s]
    tropo_zwd: StateBlock    # 1: zenith wet delay [m]
    tropo_grad: StateBlock   # 2: N-S / E-W gradient [m]
    iono_vtec: StateBlock    # N_sat: vertical TEC per sat [TECU]
    sat_clk: StateBlock      # N_sat: per-satellite clock offset × c [m]
    hw_bias: StateBlock      # B: hardware biases [m]
    n_total: int
    n_sats: int
    n_hw_biases: int


def build_layout(n_sats: int, n_hw_biases: int = 3) -> StateLayout:
    """Build state layout for given number of satellites."""
    o = 0

    pos        = StateBlock(o, 3); o += 3
    vel        = StateBlock(o, 3); o += 3
    clk_bias   = StateBlock(o, 1); o += 1
    clk_drift  = StateBlock(o, 1); o += 1
    tropo_zwd  = StateBlock(o, 1); o += 1
    tropo_grad = StateBlock(o, 2); o += 2
    iono_vtec  = StateBlock(o, n_sats); o += n_sats
    sat_clk    = StateBlock(o, n_sats); o += n_sats
    hw_bias    = StateBlock(o, n_hw_biases); o += n_hw_biases

    return StateLayout(
        pos=pos, vel=vel, clk_bias=clk_bias, clk_drift=clk_drift,
        tropo_zwd=tropo_zwd, tropo_grad=tropo_grad,
        iono_vtec=iono_vtec, sat_clk=sat_clk, hw_bias=hw_bias,
        n_total=o, n_sats=n_sats, n_hw_biases=n_hw_biases,
    )


# ── Full EKF state ────────────────────────────────────────────────────

@dataclass
class FullEkfState:
    """Full multi-state EKF."""
    x: np.ndarray
    P: np.ndarray
    layout: StateLayout
    timestamp: float = 0.0
    n_updates: int = 0
    sat_ids: list = field(default_factory=list)  # NORAD IDs in order

    # ── Accessors ──
    @property
    def position_ecef(self) -> np.ndarray:
        return self.x[self.layout.pos.sl].copy()

    @property
    def velocity_ecef(self) -> np.ndarray:
        return self.x[self.layout.vel.sl].copy()

    @property
    def clock_bias_m(self) -> float:
        return float(self.x[self.layout.clk_bias.offset])

    @property
    def clock_drift_mps(self) -> float:
        return float(self.x[self.layout.clk_drift.offset])

    @property
    def tropo_zwd_m(self) -> float:
        return float(self.x[self.layout.tropo_zwd.offset])

    @property
    def tropo_gradient(self) -> np.ndarray:
        return self.x[self.layout.tropo_grad.sl].copy()

    @property
    def iono_vtec(self) -> np.ndarray:
        return self.x[self.layout.iono_vtec.sl].copy()

    @property
    def sat_clock_offsets(self) -> np.ndarray:
        return self.x[self.layout.sat_clk.sl].copy()

    @property
    def hw_biases(self) -> np.ndarray:
        return self.x[self.layout.hw_bias.sl].copy()

    @property
    def position_sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P[self.layout.pos.sl, self.layout.pos.sl]))

    @property
    def n_states(self) -> int:
        return self.layout.n_total

    def sat_index(self, norad_id: int) -> int | None:
        try:
            return self.sat_ids.index(norad_id)
        except ValueError:
            return None


# ── Initialization ─────────────────────────────────────────────────────

def create_full_ekf(
    initial_position_ecef: np.ndarray,
    sat_ids: list[int],
    n_hw_biases: int = 3,
    sigma_pos: float = 100.0,
    sigma_vel: float = 1.0,
    sigma_clk_bias: float = 3000.0,   # ~10 μs
    sigma_clk_drift: float = 30.0,    # ~100 ns/s
    sigma_tropo_zwd: float = 0.3,     # 30 cm
    sigma_tropo_grad: float = 0.01,   # 1 cm
    sigma_iono_vtec: float = 10.0,    # 10 TECU
    sigma_sat_clk: float = 1000.0,    # ~3 μs
    sigma_hw_bias: float = 10.0,      # 10 m
) -> FullEkfState:
    """Initialize the full EKF.

    Args:
        initial_position_ecef: Approximate initial position [m].
        sat_ids: NORAD IDs of tracked satellites (defines state size).
        n_hw_biases: Number of hardware bias states.
        sigma_*: Initial uncertainty for each state block.

    Returns:
        Initialized FullEkfState.
    """
    n_sats = len(sat_ids)
    layout = build_layout(n_sats, n_hw_biases)
    n = layout.n_total

    x = np.zeros(n)
    x[layout.pos.sl] = initial_position_ecef
    # Troposphere: a-priori ZWD ~0.15 m (moderate humidity)
    x[layout.tropo_zwd.offset] = 0.15
    # Ionosphere: a-priori VTEC ~15 TECU (moderate solar activity)
    x[layout.iono_vtec.sl] = 15.0

    P = np.zeros((n, n))
    _set_block_diag(P, layout.pos, sigma_pos)
    _set_block_diag(P, layout.vel, sigma_vel)
    _set_block_diag(P, layout.clk_bias, sigma_clk_bias)
    _set_block_diag(P, layout.clk_drift, sigma_clk_drift)
    _set_block_diag(P, layout.tropo_zwd, sigma_tropo_zwd)
    _set_block_diag(P, layout.tropo_grad, sigma_tropo_grad)
    _set_block_diag(P, layout.iono_vtec, sigma_iono_vtec)
    _set_block_diag(P, layout.sat_clk, sigma_sat_clk)
    _set_block_diag(P, layout.hw_bias, sigma_hw_bias)

    return FullEkfState(
        x=x, P=P, layout=layout,
        sat_ids=list(sat_ids),
    )


def _set_block_diag(P: np.ndarray, block: StateBlock, sigma: float) -> None:
    for i in range(block.size):
        P[block.offset + i, block.offset + i] = sigma ** 2


# ── Prediction ─────────────────────────────────────────────────────────

@dataclass
class ProcessNoise:
    """Process noise parameters."""
    q_pos: float = 0.1        # position random walk [m²/s]
    q_vel: float = 0.01       # velocity random walk [m²/s³]
    q_clk_bias: float = 10.0  # clock bias [m²/s]
    q_clk_drift: float = 0.1  # clock drift [m²/s³]
    q_tropo_zwd: float = 1e-6 # ZWD random walk [m²/s]
    q_tropo_grad: float = 1e-8  # gradient random walk [m²/s]
    q_iono_vtec: float = 0.01 # VTEC random walk [TECU²/s]
    q_sat_clk: float = 1.0    # satellite clock [m²/s]
    q_hw_bias: float = 1e-8   # hardware bias [m²/s]


def predict_full(
    state: FullEkfState,
    dt_s: float,
    pn: ProcessNoise | None = None,
) -> FullEkfState:
    """Full EKF prediction step.

    Dynamics:
      - Position: integrated from velocity
      - Velocity: constant (zero acceleration)
      - Clock bias: integrated from drift
      - Clock drift: random walk
      - Troposphere: random walk (slow-varying)
      - Ionosphere: random walk (moderate variation)
      - Satellite clocks: random walk (drift-dominated)
      - HW biases: random walk (near-constant)
    """
    if pn is None:
        pn = ProcessNoise()

    L = state.layout
    n = L.n_total

    # State transition matrix
    F = np.eye(n)
    # Position from velocity
    for i in range(3):
        F[L.pos.offset + i, L.vel.offset + i] = dt_s
    # Clock bias from drift
    F[L.clk_bias.offset, L.clk_drift.offset] = dt_s

    # Process noise covariance
    Q = np.zeros((n, n))

    # Position-velocity cross-correlation
    for i in range(3):
        pi = L.pos.offset + i
        vi = L.vel.offset + i
        Q[pi, pi] = pn.q_pos * dt_s + pn.q_vel * dt_s**3 / 3
        Q[vi, vi] = pn.q_vel * dt_s
        Q[pi, vi] = pn.q_vel * dt_s**2 / 2
        Q[vi, pi] = Q[pi, vi]

    # Clock bias-drift cross-correlation
    bi = L.clk_bias.offset
    di = L.clk_drift.offset
    Q[bi, bi] = pn.q_clk_bias * dt_s + pn.q_clk_drift * dt_s**3 / 3
    Q[di, di] = pn.q_clk_drift * dt_s
    Q[bi, di] = pn.q_clk_drift * dt_s**2 / 2
    Q[di, bi] = Q[bi, di]

    # Independent random walks
    _add_rw_noise(Q, L.tropo_zwd, pn.q_tropo_zwd, dt_s)
    _add_rw_noise(Q, L.tropo_grad, pn.q_tropo_grad, dt_s)
    _add_rw_noise(Q, L.iono_vtec, pn.q_iono_vtec, dt_s)
    _add_rw_noise(Q, L.sat_clk, pn.q_sat_clk, dt_s)
    _add_rw_noise(Q, L.hw_bias, pn.q_hw_bias, dt_s)

    # Propagate
    x_pred = F @ state.x
    P_pred = F @ state.P @ F.T + Q
    P_pred = (P_pred + P_pred.T) / 2  # force symmetry

    return FullEkfState(
        x=x_pred, P=P_pred, layout=L,
        timestamp=state.timestamp + dt_s,
        n_updates=state.n_updates,
        sat_ids=state.sat_ids,
    )


def _add_rw_noise(Q: np.ndarray, block: StateBlock, q: float, dt: float) -> None:
    for i in range(block.size):
        Q[block.offset + i, block.offset + i] += q * dt


# ── TDOA measurement update ───────────────────────────────────────────

def _iono_delay_correction(vtec_tecu: float, elevation_deg: float,
                           freq_hz: float = KU_FREQ) -> float:
    """Ionospheric slant delay [m] for given VTEC and elevation."""
    # Obliquity factor (single-layer model at 450 km)
    Re = 6371.0  # km
    z = np.radians(90.0 - elevation_deg)
    sin_zp = Re / (Re + 450.0) * np.sin(z)
    M = 1.0 / np.sqrt(1.0 - sin_zp**2)
    return K_IONO * vtec_tecu * 1e16 * M / freq_hz**2


def _tropo_slant_delay(zwd_m: float, grad_ns: float, grad_ew: float,
                       elevation_deg: float, azimuth_deg: float) -> float:
    """Tropospheric slant wet delay [m] with gradient."""
    # Simplified Niell wet mapping
    el_rad = np.radians(elevation_deg)
    m_w = 1.0 / (np.sin(el_rad) + 0.00146 / (np.tan(el_rad) + 0.0232))
    # Gradient contribution (Chen & Herring model)
    cot_el = 1.0 / np.tan(max(el_rad, 0.01))
    az_rad = np.radians(azimuth_deg)
    grad_delay = cot_el * (grad_ns * np.cos(az_rad) + grad_ew * np.sin(az_rad))
    return zwd_m * m_w + grad_delay


def update_tdoa_full(
    state: FullEkfState,
    sat_positions: np.ndarray,
    sat_azimuths: np.ndarray,
    sat_elevations: np.ndarray,
    ref_position: np.ndarray,
    tdoa_measurements_m: np.ndarray,
    measurement_sigma_m: float = 3.0,
    use_iono: bool = True,
    use_tropo: bool = True,
) -> FullEkfState:
    """Full EKF TDOA update with atmospheric corrections.

    Observation model:
      h_i(x) = (|sat_i - r| + iono_i + tropo_i + sat_clk_i + hw_bias[0])
             - |sat_i - r_ref| + clk_bias

    Args:
        sat_positions: (N, 3) satellite ECEF positions [m].
        sat_azimuths: (N,) azimuths [deg] from receiver to satellite.
        sat_elevations: (N,) elevations [deg].
        ref_position: (3,) reference station ECEF [m].
        tdoa_measurements_m: (N,) TDOA × c measurements [m].
        measurement_sigma_m: Measurement noise std [m].
        use_iono: Include ionosphere states in model.
        use_tropo: Include troposphere states in model.

    Returns:
        Updated FullEkfState.
    """
    L = state.layout
    n = L.n_total
    n_obs = len(sat_positions)
    r = state.x[L.pos.sl]
    clk = state.x[L.clk_bias.offset]

    h = np.zeros(n_obs)
    H = np.zeros((n_obs, n))

    for i in range(n_obs):
        d_rover = sat_positions[i] - r
        range_rover = np.linalg.norm(d_rover)
        range_ref = np.linalg.norm(sat_positions[i] - ref_position)
        e_los = -d_rover / range_rover  # unit vector from sat to receiver

        # Geometric range difference
        h_i = range_rover - range_ref + clk

        # Position Jacobian
        H[i, L.pos.sl] = e_los
        # Clock bias
        H[i, L.clk_bias.offset] = 1.0

        # Satellite clock offset
        if i < L.n_sats:
            sat_clk_i = state.x[L.sat_clk.offset + i]
            h_i += sat_clk_i
            H[i, L.sat_clk.offset + i] = 1.0

        # Troposphere correction
        if use_tropo:
            zwd = state.x[L.tropo_zwd.offset]
            gns, gew = state.x[L.tropo_grad.sl]
            el_i = sat_elevations[i]
            az_i = sat_azimuths[i]
            tropo_delay = _tropo_slant_delay(zwd, gns, gew, el_i, az_i)
            h_i += tropo_delay

            # Jacobian: dh/d(zwd)
            el_rad = np.radians(el_i)
            m_w = 1.0 / (np.sin(el_rad) + 0.00146 / (np.tan(el_rad) + 0.0232))
            H[i, L.tropo_zwd.offset] = m_w

            # dh/d(gradient)
            cot_el = 1.0 / np.tan(max(el_rad, 0.01))
            az_rad = np.radians(az_i)
            H[i, L.tropo_grad.offset] = cot_el * np.cos(az_rad)
            H[i, L.tropo_grad.offset + 1] = cot_el * np.sin(az_rad)

        # Ionosphere correction
        if use_iono and i < L.n_sats:
            vtec_i = state.x[L.iono_vtec.offset + i]
            el_i = sat_elevations[i]
            iono_delay = _iono_delay_correction(vtec_i, el_i)
            h_i += iono_delay

            # Jacobian: dh/d(vtec_i) — linearized
            Re = 6371.0
            z = np.radians(90.0 - el_i)
            sin_zp = Re / (Re + 450.0) * np.sin(z)
            M = 1.0 / np.sqrt(1.0 - sin_zp**2)
            H[i, L.iono_vtec.offset + i] = K_IONO * 1e16 * M / KU_FREQ**2

        # Hardware bias (first bias = group delay)
        if L.n_hw_biases > 0:
            h_i += state.x[L.hw_bias.offset]
            H[i, L.hw_bias.offset] = 1.0

        h[i] = h_i

    # Kalman update
    y = tdoa_measurements_m - h
    R = np.eye(n_obs) * measurement_sigma_m**2
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)

    x_upd = state.x + K @ y
    P_upd = (np.eye(n) - K @ H) @ state.P
    P_upd = (P_upd + P_upd.T) / 2

    return FullEkfState(
        x=x_upd, P=P_upd, layout=L,
        timestamp=state.timestamp,
        n_updates=state.n_updates + 1,
        sat_ids=state.sat_ids,
    )


# ── Doppler measurement update ────────────────────────────────────────

def update_doppler_full(
    state: FullEkfState,
    sat_positions: np.ndarray,
    sat_velocities: np.ndarray,
    doppler_measurements_mps: np.ndarray,
    measurement_sigma_mps: float = 0.5,
) -> FullEkfState:
    """Full EKF Doppler update.

    Observation: ρ_dot_i = (v_sat - v_recv) · e_los + clk_drift
    """
    L = state.layout
    n = L.n_total
    n_obs = len(sat_positions)
    r = state.x[L.pos.sl]
    v = state.x[L.vel.sl]

    h = np.zeros(n_obs)
    H = np.zeros((n_obs, n))

    for i in range(n_obs):
        d = sat_positions[i] - r
        rng = np.linalg.norm(d)
        e_los = d / rng
        rel_vel = sat_velocities[i] - v
        h[i] = np.dot(rel_vel, e_los) + state.x[L.clk_drift.offset]

        H[i, L.vel.sl] = -e_los
        H[i, L.clk_drift.offset] = 1.0

    y = doppler_measurements_mps - h
    R = np.eye(n_obs) * measurement_sigma_mps**2
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)

    x_upd = state.x + K @ y
    P_upd = (np.eye(n) - K @ H) @ state.P
    P_upd = (P_upd + P_upd.T) / 2

    return FullEkfState(
        x=x_upd, P=P_upd, layout=L,
        timestamp=state.timestamp,
        n_updates=state.n_updates + 1,
        sat_ids=state.sat_ids,
    )


# ── ZTD constraint update ─────────────────────────────────────────────

def update_ztd_constraint(
    state: FullEkfState,
    ztd_observed_m: float,
    zhd_m: float = 2.3,
    sigma_m: float = 0.01,
) -> FullEkfState:
    """Constrain troposphere ZWD with external GNSS ZTD measurement.

    ZTD = ZHD + ZWD → ZWD = ZTD - ZHD is directly observed.
    """
    L = state.layout
    n = L.n_total

    zwd_obs = ztd_observed_m - zhd_m
    H = np.zeros((1, n))
    H[0, L.tropo_zwd.offset] = 1.0

    y = np.array([zwd_obs - state.x[L.tropo_zwd.offset]])
    R = np.array([[sigma_m**2]])
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)

    x_upd = state.x + (K @ y).flatten()
    P_upd = (np.eye(n) - K @ H) @ state.P
    P_upd = (P_upd + P_upd.T) / 2

    return FullEkfState(
        x=x_upd, P=P_upd, layout=L,
        timestamp=state.timestamp,
        n_updates=state.n_updates + 1,
        sat_ids=state.sat_ids,
    )


# ── Ionosphere constraint update ──────────────────────────────────────

def update_iono_constraint(
    state: FullEkfState,
    sat_index: int,
    vtec_observed_tecu: float,
    sigma_tecu: float = 3.0,
) -> FullEkfState:
    """Constrain per-satellite VTEC with external IONEX data."""
    L = state.layout
    n = L.n_total

    if sat_index >= L.n_sats:
        return state

    H = np.zeros((1, n))
    H[0, L.iono_vtec.offset + sat_index] = 1.0

    y = np.array([vtec_observed_tecu - state.x[L.iono_vtec.offset + sat_index]])
    R = np.array([[sigma_tecu**2]])
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)

    x_upd = state.x + (K @ y).flatten()
    P_upd = (np.eye(n) - K @ H) @ state.P
    P_upd = (P_upd + P_upd.T) / 2

    return FullEkfState(
        x=x_upd, P=P_upd, layout=L,
        timestamp=state.timestamp,
        n_updates=state.n_updates + 1,
        sat_ids=state.sat_ids,
    )


# ── Satellite clock constraint update ─────────────────────────────────

def update_sat_clock_constraint(
    state: FullEkfState,
    sat_index: int,
    clock_offset_m: float,
    sigma_m: float = 50.0,
) -> FullEkfState:
    """Constrain per-satellite clock with external orbit prediction."""
    L = state.layout
    n = L.n_total

    if sat_index >= L.n_sats:
        return state

    H = np.zeros((1, n))
    H[0, L.sat_clk.offset + sat_index] = 1.0

    y = np.array([clock_offset_m - state.x[L.sat_clk.offset + sat_index]])
    R = np.array([[sigma_m**2]])
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)

    x_upd = state.x + (K @ y).flatten()
    P_upd = (np.eye(n) - K @ H) @ state.P
    P_upd = (P_upd + P_upd.T) / 2

    return FullEkfState(
        x=x_upd, P=P_upd, layout=L,
        timestamp=state.timestamp,
        n_updates=state.n_updates + 1,
        sat_ids=state.sat_ids,
    )


# ── Simulation ─────────────────────────────────────────────────────────

def simulate_full_ekf(
    n_sats: int = 12,
    n_epochs: int = 60,
    dt_s: float = 1.0,
    tdoa_sigma_m: float = 3.0,
    doppler_sigma_mps: float = 0.5,
    seed: int = 42,
) -> dict:
    """Simulate the full multi-state EKF.

    Creates a synthetic scenario with:
      - True receiver at Oslo
      - n_sats Starlink satellites in random orbits
      - TDOA + Doppler measurements every epoch
      - ZTD + IONEX constraints every 30 s

    Returns dict with position_errors, zwd_errors, vtec_errors, final state.
    """
    rng = np.random.default_rng(seed)

    # True receiver position (Oslo)
    from .core.coordinates import geodetic_to_ecef
    true_pos = geodetic_to_ecef(59.92, 10.75, 30.0)
    true_vel = np.array([0.0, 0.0, 0.0])
    true_clk_bias = 150.0    # 0.5 μs × c
    true_clk_drift = 0.3     # 1 ns/s × c
    true_zwd = 0.18          # meters
    true_vtec = 12.0         # TECU (moderate)

    # Reference station (nearby)
    ref_pos = geodetic_to_ecef(59.95, 10.80, 45.0)

    # Satellite orbits: random positions at ~550 km, moving at ~7.5 km/s
    R_orbit = 6371e3 + 550e3
    sat_ids = list(range(40001, 40001 + n_sats))
    sat_az0 = rng.uniform(0, 360, n_sats)
    sat_el0 = rng.uniform(25, 85, n_sats)
    sat_vel_dir = rng.standard_normal((n_sats, 3))
    sat_vel_dir /= np.linalg.norm(sat_vel_dir, axis=1, keepdims=True)

    # Per-satellite clock offsets (constant over simulation) ~0.3 μs
    true_sat_clk = rng.standard_normal(n_sats) * 100.0

    # Initial EKF (offset from truth)
    init_pos = true_pos + rng.standard_normal(3) * 50.0
    state = create_full_ekf(
        init_pos, sat_ids, n_hw_biases=0,
        sigma_sat_clk=200.0,     # better a-priori from orbit prediction
        sigma_iono_vtec=5.0,     # IONEX gives ~5 TECU accuracy
    )

    # Tighter process noise: sat clocks are constant, tropo/iono slowly varying
    pn = ProcessNoise(
        q_sat_clk=0.01,     # Nearly constant satellite clocks
        q_iono_vtec=0.001,  # Slow ionosphere variation
    )

    pos_errors = []
    zwd_errors = []
    vtec_errors = []
    clk_errors = []

    for epoch in range(n_epochs):
        t = epoch * dt_s

        # True clock evolution
        true_bias_t = true_clk_bias + true_clk_drift * t
        true_zwd_t = true_zwd + 0.001 * np.sin(2 * np.pi * t / 300)  # slow variation

        # Generate satellite positions for this epoch
        sat_pos = np.zeros((n_sats, 3))
        sat_vel = np.zeros((n_sats, 3))
        sat_el = np.zeros(n_sats)
        sat_az = np.zeros(n_sats)

        for j in range(n_sats):
            # Simple orbital motion
            ang = np.radians(sat_az0[j]) + 7500.0 / R_orbit * t
            el = np.radians(sat_el0[j])
            # Position in ECEF (simplified: rotate around Earth)
            sat_pos[j] = true_pos + R_orbit * np.array([
                np.cos(ang) * np.cos(el),
                np.sin(ang) * np.cos(el),
                np.sin(el),
            ])
            sat_vel[j] = 7500.0 * sat_vel_dir[j]
            sat_el[j] = sat_el0[j]  # simplified
            sat_az[j] = (sat_az0[j] + np.degrees(7500.0 / R_orbit * t)) % 360

        # True TDOA measurements
        tdoa_true = np.zeros(n_sats)
        for j in range(n_sats):
            range_rover = np.linalg.norm(sat_pos[j] - true_pos)
            range_ref = np.linalg.norm(sat_pos[j] - ref_pos)
            iono_delay = _iono_delay_correction(true_vtec, sat_el[j])
            tropo_delay = _tropo_slant_delay(true_zwd_t, 0.0005, -0.0003,
                                              sat_el[j], sat_az[j])
            tdoa_true[j] = (range_rover - range_ref + true_bias_t
                            + iono_delay + tropo_delay + true_sat_clk[j])

        tdoa_meas = tdoa_true + rng.standard_normal(n_sats) * tdoa_sigma_m

        # True Doppler
        doppler_true = np.zeros(n_sats)
        for j in range(n_sats):
            d = sat_pos[j] - true_pos
            e_los = d / np.linalg.norm(d)
            doppler_true[j] = np.dot(sat_vel[j] - true_vel, e_los) + true_clk_drift

        doppler_meas = doppler_true + rng.standard_normal(n_sats) * doppler_sigma_mps

        # EKF step
        state = predict_full(state, dt_s, pn=pn)
        state = update_tdoa_full(
            state, sat_pos, sat_az, sat_el, ref_pos,
            tdoa_meas, tdoa_sigma_m,
        )
        state = update_doppler_full(
            state, sat_pos, sat_vel, doppler_meas, doppler_sigma_mps,
        )

        # ZTD constraint every 30 s
        if epoch % 30 == 0:
            ztd_obs = 2.3 + true_zwd_t + rng.normal(0, 0.005)
            state = update_ztd_constraint(state, ztd_obs, zhd_m=2.3, sigma_m=0.01)

        # IONEX constraint every 30 s
        if epoch % 30 == 0:
            for j in range(n_sats):
                vtec_obs = true_vtec + rng.normal(0, 2.0)
                state = update_iono_constraint(state, j, vtec_obs, sigma_tecu=3.0)

        # Satellite clock constraint every 10 s (from orbit prediction)
        if epoch % 10 == 0:
            for j in range(n_sats):
                clk_obs = true_sat_clk[j] + rng.normal(0, 30.0)
                state = update_sat_clock_constraint(state, j, clk_obs, sigma_m=50.0)

        # Record errors
        pos_err = np.linalg.norm(state.position_ecef - true_pos)
        pos_errors.append(pos_err)
        zwd_errors.append(abs(state.tropo_zwd_m - true_zwd_t))
        vtec_mean_err = np.mean(np.abs(state.iono_vtec - true_vtec))
        vtec_errors.append(vtec_mean_err)
        clk_errors.append(abs(state.clock_bias_m - true_bias_t))

    logger.info(
        f"Full EKF: {n_sats} sats, {n_epochs} epochs, "
        f"final pos error = {pos_errors[-1]:.2f} m, "
        f"ZWD error = {zwd_errors[-1]*100:.1f} cm"
    )

    return {
        "state": state,
        "position_errors": pos_errors,
        "zwd_errors": zwd_errors,
        "vtec_errors": vtec_errors,
        "clock_errors": clk_errors,
        "n_states": state.n_states,
        "n_epochs": n_epochs,
        "final_position_error_m": pos_errors[-1],
        "final_zwd_error_m": zwd_errors[-1],
    }
