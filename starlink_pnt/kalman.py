"""Extended Kalman Filter for LEO-PNT position/clock estimation.

State vector (simplified prototype — 7 states):
  x = [x, y, z, vx, vy, vz, cdt]
      position [m], velocity [m/s], receiver clock bias × c [m]

Full system (future): 544 states including:
  - Receiver position (3) + velocity (3) + clock (2)
  - Per-satellite clock offsets (N × 3)
  - Troposphere voxels (~100)
  - Ionosphere TEC (~50)
  - Receiver hardware biases (~10)

Measurements:
  - TDOA range differences [m]
  - FDOA (Doppler differences) [Hz → m/s]
  - Troposphere ZTD constraints from GNSS
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class EkfState:
    """Extended Kalman Filter state."""

    x: np.ndarray                    # State vector [7]
    P: np.ndarray                    # Covariance matrix [7×7]
    timestamp: float = 0.0           # Current epoch [s]
    n_updates: int = 0
    innovation_history: list = field(default_factory=list)

    @property
    def position_ecef(self) -> np.ndarray:
        return self.x[:3]

    @property
    def velocity_ecef(self) -> np.ndarray:
        return self.x[3:6]

    @property
    def clock_bias_m(self) -> float:
        return float(self.x[6])

    @property
    def clock_bias_s(self) -> float:
        from .core import C
        return self.clock_bias_m / C

    @property
    def position_sigma_m(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P[:3, :3]))


def create_ekf(
    initial_position_ecef: np.ndarray,
    position_sigma_m: float = 100.0,
    velocity_sigma_ms: float = 1.0,
    clock_sigma_m: float = 300.0,  # ~1 μs
) -> EkfState:
    """Initialize EKF with initial position estimate.

    Args:
        initial_position_ecef: Initial position [m].
        position_sigma_m: Initial position uncertainty [m].
        velocity_sigma_ms: Initial velocity uncertainty [m/s].
        clock_sigma_m: Initial clock uncertainty [m].

    Returns:
        Initialized EKF state.
    """
    x = np.zeros(7)
    x[:3] = initial_position_ecef

    P = np.diag([
        position_sigma_m**2, position_sigma_m**2, position_sigma_m**2,
        velocity_sigma_ms**2, velocity_sigma_ms**2, velocity_sigma_ms**2,
        clock_sigma_m**2,
    ])

    return EkfState(x=x, P=P)


def predict(
    state: EkfState,
    dt_s: float,
    process_noise_position: float = 0.1,    # m²/s — position random walk
    process_noise_velocity: float = 0.01,   # m²/s³ — velocity random walk
    process_noise_clock: float = 10.0,      # m²/s — clock drift
) -> EkfState:
    """EKF prediction step (constant velocity model).

    State transition: x(t+dt) = F·x(t)
    F = [[I, dt·I, 0],
         [0,    I, 0],
         [0,    0, 1]]
    """
    F = np.eye(7)
    F[0, 3] = dt_s
    F[1, 4] = dt_s
    F[2, 5] = dt_s

    # Process noise
    Q = np.zeros((7, 7))
    # Position: σ²_p = q_p·dt + q_v·dt³/3
    for i in range(3):
        Q[i, i] = process_noise_position * dt_s + process_noise_velocity * dt_s**3 / 3
        Q[i + 3, i + 3] = process_noise_velocity * dt_s
        Q[i, i + 3] = process_noise_velocity * dt_s**2 / 2
        Q[i + 3, i] = Q[i, i + 3]
    Q[6, 6] = process_noise_clock * dt_s

    x_pred = F @ state.x
    P_pred = F @ state.P @ F.T + Q

    return EkfState(
        x=x_pred, P=P_pred,
        timestamp=state.timestamp + dt_s,
        n_updates=state.n_updates,
        innovation_history=state.innovation_history,
    )


def update_tdoa(
    state: EkfState,
    satellite_positions: np.ndarray,
    reference_position: np.ndarray,
    tdoa_measurements_m: np.ndarray,
    measurement_sigma_m: float = 3.0,
) -> EkfState:
    """EKF update with TDOA measurements.

    Observation model:
        h_i(x) = |sat_i - r| - |sat_i - r_ref| + cdt

    Args:
        state: Current EKF state.
        satellite_positions: (N, 3) satellite ECEF [m].
        reference_position: (3,) reference station ECEF [m].
        tdoa_measurements_m: (N,) TDOA × c [m].
        measurement_sigma_m: Measurement noise std [m].

    Returns:
        Updated EKF state.
    """
    n_sats = len(satellite_positions)
    r = state.x[:3]
    cdt = state.x[6]

    # Predicted measurements and Jacobian
    h = np.zeros(n_sats)
    H = np.zeros((n_sats, 7))

    for i in range(n_sats):
        d_rover = satellite_positions[i] - r
        range_rover = np.linalg.norm(d_rover)
        range_ref = np.linalg.norm(satellite_positions[i] - reference_position)

        h[i] = range_rover - range_ref + cdt

        # Jacobian: dh/dx = -(sat-r)/|sat-r| for position, 1 for clock
        e = -d_rover / range_rover
        H[i, :3] = e
        H[i, 6] = 1.0

    # Innovation
    z = tdoa_measurements_m
    y = z - h

    # Measurement noise
    R = np.eye(n_sats) * measurement_sigma_m**2

    # Kalman gain
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)

    # Update
    x_upd = state.x + K @ y
    P_upd = (np.eye(7) - K @ H) @ state.P

    # Force symmetry
    P_upd = (P_upd + P_upd.T) / 2

    # Store innovation norm for monitoring
    innov = float(np.sqrt(y @ np.linalg.inv(S) @ y / n_sats))
    history = state.innovation_history.copy()
    history.append(innov)

    return EkfState(
        x=x_upd, P=P_upd,
        timestamp=state.timestamp,
        n_updates=state.n_updates + 1,
        innovation_history=history,
    )


def update_doppler(
    state: EkfState,
    satellite_positions: np.ndarray,
    satellite_velocities: np.ndarray,
    doppler_measurements_ms: np.ndarray,
    measurement_sigma_ms: float = 0.5,
) -> EkfState:
    """EKF update with Doppler (range-rate) measurements.

    Observation: ρ_dot = (sat_vel - recv_vel) · e_los + clock_drift

    Args:
        satellite_positions: (N, 3) satellite ECEF [m].
        satellite_velocities: (N, 3) satellite ECEF velocity [m/s].
        doppler_measurements_ms: (N,) observed range-rates [m/s].
        measurement_sigma_ms: Measurement noise [m/s].
    """
    n_sats = len(satellite_positions)
    r = state.x[:3]
    v = state.x[3:6]

    h = np.zeros(n_sats)
    H = np.zeros((n_sats, 7))

    for i in range(n_sats):
        d = satellite_positions[i] - r
        range_m = np.linalg.norm(d)
        e_los = d / range_m

        # Predicted range-rate
        rel_vel = satellite_velocities[i] - v
        h[i] = np.dot(rel_vel, e_los)

        # Jacobian w.r.t. velocity (simplified — ignoring position dependence of e_los)
        H[i, 3:6] = -e_los

    z = doppler_measurements_ms
    y = z - h

    R = np.eye(n_sats) * measurement_sigma_ms**2
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)

    x_upd = state.x + K @ y
    P_upd = (np.eye(7) - K @ H) @ state.P
    P_upd = (P_upd + P_upd.T) / 2

    return EkfState(
        x=x_upd, P=P_upd,
        timestamp=state.timestamp,
        n_updates=state.n_updates + 1,
        innovation_history=state.innovation_history,
    )


def run_ekf_simulation(
    rover_ecef: np.ndarray,
    ref_ecef: np.ndarray,
    sat_positions_series: list[np.ndarray],
    tdoa_series_m: list[np.ndarray],
    dt_s: float = 1.0,
    measurement_sigma_m: float = 3.0,
) -> list[EkfState]:
    """Run EKF over a time series of TDOA measurements.

    Args:
        rover_ecef: True rover position (for initialization).
        ref_ecef: Reference station position.
        sat_positions_series: List of (N_i, 3) satellite position arrays per epoch.
        tdoa_series_m: List of (N_i,) TDOA measurement arrays [m] per epoch.
        dt_s: Time step between epochs [s].
        measurement_sigma_m: Measurement noise [m].

    Returns:
        List of EKF states, one per epoch.
    """
    # Initialize with offset from true position
    init_pos = rover_ecef + np.random.randn(3) * 50  # 50m initial error
    state = create_ekf(init_pos, position_sigma_m=100.0)

    states = [state]

    for i in range(len(sat_positions_series)):
        # Predict
        state = predict(state, dt_s)

        # Update with TDOA
        state = update_tdoa(
            state,
            sat_positions_series[i],
            ref_ecef,
            tdoa_series_m[i],
            measurement_sigma_m=measurement_sigma_m,
        )

        states.append(state)

    return states
