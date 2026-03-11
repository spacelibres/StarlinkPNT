"""TDOA-based position solver.

Solves the rover position from multiple TDOA measurements relative
to a reference station. Each TDOA defines a hyperboloid — intersection
of hyperboloids gives 3D position.

Observation equation:
  Δρ_i = |r_sat_i - r_rover| - |r_sat_i - r_ref| + c·δt_rover
"""

import numpy as np
from scipy.optimize import least_squares


def tdoa_residual(
    state: np.ndarray,
    satellite_positions: np.ndarray,
    reference_position: np.ndarray,
    tdoa_measurements: np.ndarray,
) -> np.ndarray:
    """Compute residuals for TDOA least-squares.

    Args:
        state: [x, y, z, cdt] — rover ECEF position + clock bias × c [m].
        satellite_positions: (N, 3) satellite ECEF positions [m].
        reference_position: (3,) reference station ECEF [m].
        tdoa_measurements: (N,) TDOA range differences [m] (already × c).

    Returns:
        residuals: (N,) vector.
    """
    r_rover = state[:3]
    cdt = state[3]

    range_rover = np.linalg.norm(satellite_positions - r_rover, axis=1)
    range_ref = np.linalg.norm(satellite_positions - reference_position, axis=1)

    predicted_tdoa = range_rover - range_ref + cdt
    return predicted_tdoa - tdoa_measurements


def tdoa_jacobian(
    state: np.ndarray,
    satellite_positions: np.ndarray,
    reference_position: np.ndarray,
    tdoa_measurements: np.ndarray,
) -> np.ndarray:
    """Analytical Jacobian for TDOA least-squares.

    Returns:
        J: (N, 4) Jacobian matrix.
    """
    r_rover = state[:3]
    n_sats = len(satellite_positions)

    range_rover = np.linalg.norm(satellite_positions - r_rover, axis=1)

    # Direction cosines (rover to satellite)
    e = (r_rover - satellite_positions) / range_rover[:, np.newaxis]

    J = np.zeros((n_sats, 4))
    J[:, :3] = e  # dΔρ/dx, dΔρ/dy, dΔρ/dz
    J[:, 3] = 1.0  # dΔρ/d(cdt)

    return J


def solve_position_tdoa(
    satellite_positions: np.ndarray,
    reference_position: np.ndarray,
    tdoa_measurements_s: np.ndarray,
    initial_guess: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict:
    """Solve rover position from TDOA measurements.

    Args:
        satellite_positions: (N, 3) satellite ECEF positions [m].
        reference_position: (3,) reference station ECEF position [m].
        tdoa_measurements_s: (N,) TDOA measurements [seconds].
        initial_guess: (3,) initial ECEF guess [m]. Defaults to reference position.
        weights: (N,) measurement weights (inverse variance). None = equal weights.

    Returns:
        dict with keys: position_ecef, clock_bias_s, residuals_m, dop, covariance
    """
    from ..core import C

    n_sats = len(satellite_positions)
    if n_sats < 4:
        raise ValueError(f"Need >= 4 satellites, got {n_sats}")

    # Convert TDOA from seconds to meters (range difference)
    tdoa_m = tdoa_measurements_s * C

    # Initial state: reference position + zero clock
    if initial_guess is None:
        x0 = np.append(reference_position, 0.0)
    else:
        x0 = np.append(initial_guess, 0.0)

    # Weighted residual function
    if weights is not None:
        w = np.sqrt(weights)

        def weighted_residual(state):
            return w * tdoa_residual(state, satellite_positions, reference_position, tdoa_m)

        def weighted_jacobian(state):
            return w[:, np.newaxis] * tdoa_jacobian(
                state, satellite_positions, reference_position, tdoa_m
            )
    else:
        def weighted_residual(state):
            return tdoa_residual(state, satellite_positions, reference_position, tdoa_m)

        def weighted_jacobian(state):
            return tdoa_jacobian(state, satellite_positions, reference_position, tdoa_m)

    result = least_squares(
        weighted_residual,
        x0,
        jac=weighted_jacobian,
        method="lm",
        ftol=1e-12,
        xtol=1e-12,
        max_nfev=100,
    )

    position_ecef = result.x[:3]
    clock_bias_m = result.x[3]
    clock_bias_s = clock_bias_m / C

    # Covariance & DOP
    J = tdoa_jacobian(result.x, satellite_positions, reference_position, tdoa_m)
    try:
        covariance = np.linalg.inv(J.T @ J)
        gdop = np.sqrt(np.trace(covariance))
        pdop = np.sqrt(np.trace(covariance[:3, :3]))
    except np.linalg.LinAlgError:
        covariance = np.full((4, 4), np.nan)
        gdop = np.nan
        pdop = np.nan

    return {
        "position_ecef": position_ecef,
        "clock_bias_s": clock_bias_s,
        "residuals_m": result.fun,
        "rms_m": np.sqrt(np.mean(result.fun**2)),
        "gdop": gdop,
        "pdop": pdop,
        "covariance": covariance,
        "n_satellites": n_sats,
        "converged": result.success,
    }


def double_difference_tdoa(
    tdoa_rover_ref: np.ndarray,
    reference_satellite_idx: int = 0,
) -> np.ndarray:
    """Form double-differences to eliminate receiver clock bias.

    Args:
        tdoa_rover_ref: (N,) single-difference TDOA measurements.
        reference_satellite_idx: Index of reference satellite.

    Returns:
        dd: (N-1,) double-difference measurements.
    """
    ref_val = tdoa_rover_ref[reference_satellite_idx]
    dd = np.delete(tdoa_rover_ref - ref_val, reference_satellite_idx)
    return dd


def compute_dop(
    satellite_positions: np.ndarray,
    station_position: np.ndarray,
) -> dict:
    """Compute dilution of precision for given satellite geometry.

    Returns:
        Dict with gdop, pdop, hdop, vdop, tdop.
    """
    ranges = np.linalg.norm(satellite_positions - station_position, axis=1)
    e = (station_position - satellite_positions) / ranges[:, np.newaxis]

    H = np.column_stack([e, np.ones(len(e))])

    try:
        Q = np.linalg.inv(H.T @ H)
        gdop = np.sqrt(np.trace(Q))
        pdop = np.sqrt(Q[0, 0] + Q[1, 1] + Q[2, 2])
        tdop = np.sqrt(Q[3, 3])
        # H/V DOP requires ENU rotation — return ECEF-based for now
        hdop = np.sqrt(Q[0, 0] + Q[1, 1])
        vdop = np.sqrt(Q[2, 2])
    except np.linalg.LinAlgError:
        gdop = pdop = hdop = vdop = tdop = np.nan

    return {"gdop": gdop, "pdop": pdop, "hdop": hdop, "vdop": vdop, "tdop": tdop}
