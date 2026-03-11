"""Carrier phase ambiguity resolution for Ku-band LEO-PNT.

Carrier phase provides millimeter-level precision but has an integer ambiguity:
  φ = ρ/λ + N + iono + tropo + clock + noise
where N is the integer number of full wavelengths.

Ku-band wavelength: λ = c / f ≈ 26.5 mm  (at 11.325 GHz)

Double-difference carrier phase eliminates receiver and satellite clocks:
  ΔΔφ = ΔΔρ/λ + ΔΔN + ΔΔiono + ΔΔtropo + ΔΔnoise

Methods:
  1. Float solution: least-squares with real-valued N
  2. LAMBDA: integer least-squares for fast ambiguity resolution
  3. Partial fixing: fix best-determined ambiguities first
  4. Validation: ratio test, discrimination test

Key insight for Starlink:
  - λ_Ku ≈ 26.5 mm vs λ_L1 ≈ 190 mm → ~7× harder to resolve
  - But LEO geometry changes fast → decorrelates ambiguities quickly
  - Multi-epoch approach with satellite motion is essential
"""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

C_LIGHT = 299_792_458.0
KU_FREQ_HZ = 11.325e9
LAMBDA_KU = C_LIGHT / KU_FREQ_HZ  # ~26.5 mm


@dataclass
class AmbiguityState:
    """Carrier phase ambiguity state."""
    float_ambiguities: np.ndarray    # Float solution [cycles]
    covariance: np.ndarray           # Ambiguity covariance [cycles²]
    fixed_ambiguities: np.ndarray | None  # Integer solution (None if not fixed)
    n_ambiguities: int
    ratio_test: float                # LAMBDA ratio test value
    success: bool                    # Whether integer fixing succeeded
    n_fixed: int                     # Number of fixed ambiguities (partial fix)
    satellite_pairs: list[tuple[int, int]]  # (sat_i, sat_j) for DD


def compute_dd_carrier_phase(
    carrier_phases_cycles: np.ndarray,
    ref_sat_index: int = 0,
) -> np.ndarray:
    """Compute double-difference carrier phases.

    DD eliminates receiver clock: ΔΔφ_ij = (φ_i - φ_ref) - (φ_i_base - φ_ref_base)
    For single-station passive: we use satellite differencing only.

    Args:
        carrier_phases_cycles: (N,) carrier phases from N satellites [cycles].
        ref_sat_index: Reference satellite index.

    Returns:
        (N-1,) single-difference phases [cycles].
    """
    ref = carrier_phases_cycles[ref_sat_index]
    mask = np.ones(len(carrier_phases_cycles), dtype=bool)
    mask[ref_sat_index] = False
    return carrier_phases_cycles[mask] - ref


def float_solution(
    dd_phases: np.ndarray,
    dd_ranges_m: np.ndarray,
    phase_sigma_cycles: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float ambiguity solution.

    ΔΔφ = ΔΔρ/λ + ΔΔN  →  ΔΔN ≈ ΔΔφ - ΔΔρ/λ

    Args:
        dd_phases: (M,) double-difference carrier phases [cycles].
        dd_ranges_m: (M,) double-difference geometric ranges [m].
        phase_sigma_cycles: Phase noise [cycles].

    Returns:
        float_N: (M,) float ambiguities [cycles].
        Q_N: (M, M) float ambiguity covariance [cycles²].
    """
    float_N = dd_phases - dd_ranges_m / LAMBDA_KU
    Q_N = np.eye(len(dd_phases)) * (2 * phase_sigma_cycles**2)
    return float_N, Q_N


def lambda_decorrelation(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LAMBDA decorrelation (Z-transformation).

    Reduces the ambiguity covariance matrix to a more diagonal form
    using integer Gauss transformations, making integer search faster.

    Args:
        Q: (n, n) ambiguity covariance matrix.

    Returns:
        Z: (n, n) integer transformation matrix.
        Q_z: (n, n) decorrelated covariance.
    """
    n = len(Q)
    L = np.linalg.cholesky(Q)
    D = np.diag(L) ** 2
    Z = np.eye(n, dtype=float)

    # Iterative Gram-Schmidt integer decorrelation
    for i in range(n - 1, 0, -1):
        for j in range(i - 1, -1, -1):
            mu = L[i, j] / L[j, j]
            mu_round = round(mu)
            if mu_round != 0:
                L[i, :j + 1] -= mu_round * L[j, :j + 1]
                Z[i, :] -= mu_round * Z[j, :]

    # Sort by conditional variance (ascending)
    idx = np.argsort(D)
    Z = Z[idx]

    Q_z = Z @ Q @ Z.T
    return Z, Q_z


def lambda_search(
    float_N: np.ndarray,
    Q_N: np.ndarray,
    n_candidates: int = 2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """LAMBDA integer least-squares search.

    Finds the integer vector closest to the float solution
    in the metric defined by Q_N.

    Args:
        float_N: (n,) float ambiguity estimates [cycles].
        Q_N: (n, n) ambiguity covariance [cycles²].
        n_candidates: Number of best candidates to find.

    Returns:
        best: (n,) best integer ambiguity vector [cycles].
        second: (n,) second-best integer ambiguity vector [cycles].
        ratio: Ratio test value (dist_2nd / dist_1st).
    """
    n = len(float_N)

    # Decorrelate
    Z, Q_z = lambda_decorrelation(Q_N)
    z_float = Z @ float_N

    # Sequential conditional rounding (ILS search)
    try:
        L = np.linalg.cholesky(Q_z)
        L_inv = np.linalg.inv(L)
    except np.linalg.LinAlgError:
        # Fallback: simple rounding
        z_int = np.round(z_float).astype(int)
        Z_inv = np.linalg.inv(Z)
        best = Z_inv @ z_int
        return np.round(best).astype(int), np.round(best).astype(int) + 1, 1.0

    # Enumerate candidates using tree search (simplified)
    best_dist = np.inf
    second_dist = np.inf
    best_z = np.round(z_float).astype(int)
    second_z = best_z.copy()

    # Search around the float solution
    search_radius = 2
    from itertools import product as iter_product
    if n <= 6:
        ranges = [range(int(z_float[i]) - search_radius,
                        int(z_float[i]) + search_radius + 1) for i in range(n)]
        for candidate in iter_product(*ranges):
            c = np.array(candidate, dtype=float)
            diff = c - z_float
            dist = diff @ np.linalg.inv(Q_z) @ diff
            if dist < best_dist:
                second_dist = best_dist
                second_z = best_z.copy()
                best_dist = dist
                best_z = c.astype(int)
            elif dist < second_dist:
                second_dist = dist
                second_z = c.astype(int)
    else:
        # For large n, use sequential conditional rounding
        best_z = np.round(z_float).astype(int)
        diff = best_z - z_float
        best_dist = diff @ np.linalg.inv(Q_z) @ diff

        # Perturb each component by ±1 to find second-best
        for k in range(n):
            for delta in [-1, 1]:
                c = best_z.copy()
                c[k] += delta
                diff = c.astype(float) - z_float
                dist = diff @ np.linalg.inv(Q_z) @ diff
                if dist < second_dist and dist > best_dist:
                    second_dist = dist
                    second_z = c

    # Transform back
    Z_inv = np.round(np.linalg.inv(Z)).astype(int)
    best_orig = Z_inv @ best_z
    second_orig = Z_inv @ second_z

    ratio = second_dist / max(best_dist, 1e-30)

    return best_orig, second_orig, ratio


def resolve_ambiguities(
    dd_phases: np.ndarray,
    dd_ranges_m: np.ndarray,
    phase_sigma_cycles: float = 0.01,
    ratio_threshold: float = 3.0,
    satellite_pairs: list[tuple[int, int]] | None = None,
) -> AmbiguityState:
    """Full ambiguity resolution pipeline.

    1. Compute float solution
    2. LAMBDA search for integer candidates
    3. Ratio test validation

    Args:
        dd_phases: (M,) DD carrier phases [cycles].
        dd_ranges_m: (M,) DD geometric ranges [m].
        phase_sigma_cycles: Phase measurement noise [cycles].
        ratio_threshold: Minimum ratio for accepting fix (typically 2-3).
        satellite_pairs: List of (sat_i, sat_j) pairs for each DD.

    Returns:
        AmbiguityState with float/fixed solutions and validation.
    """
    n = len(dd_phases)

    # Float solution
    float_N, Q_N = float_solution(dd_phases, dd_ranges_m, phase_sigma_cycles)

    # LAMBDA search
    best_int, second_int, ratio = lambda_search(float_N, Q_N)

    # Validation
    success = ratio >= ratio_threshold

    if satellite_pairs is None:
        satellite_pairs = [(0, i + 1) for i in range(n)]

    # Partial fixing: count how many are close to integer
    residuals = np.abs(float_N - best_int)
    n_fixed = int(np.sum(residuals < 0.3))

    return AmbiguityState(
        float_ambiguities=float_N,
        covariance=Q_N,
        fixed_ambiguities=best_int if success else None,
        n_ambiguities=n,
        ratio_test=ratio,
        success=success,
        n_fixed=n_fixed,
        satellite_pairs=satellite_pairs,
    )


def apply_ambiguity_correction(
    dd_phases: np.ndarray,
    ambiguities: np.ndarray,
) -> np.ndarray:
    """Apply resolved ambiguities to get corrected ranges.

    corrected_range = (φ - N) × λ

    Returns:
        (M,) corrected DD ranges [m].
    """
    return (dd_phases - ambiguities) * LAMBDA_KU


def multi_epoch_float(
    dd_phases_epochs: list[np.ndarray],
    dd_ranges_epochs: list[np.ndarray],
    phase_sigma_cycles: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-epoch float solution using stacked observations.

    Ambiguities are constant across epochs (no cycle slips assumed),
    so stacking L epochs gives L×M observations for M unknowns.

    Args:
        dd_phases_epochs: List of (M,) DD phases per epoch.
        dd_ranges_epochs: List of (M,) DD ranges per epoch.

    Returns:
        float_N: (M,) float ambiguities [cycles].
        Q_N: (M, M) covariance [cycles²].
    """
    n_epochs = len(dd_phases_epochs)
    M = len(dd_phases_epochs[0])

    # Stack: each epoch gives one equation per ambiguity
    # ΔΔφ_k - ΔΔρ_k/λ = N (same N for all epochs k)
    residuals = np.zeros((n_epochs, M))
    for k in range(n_epochs):
        residuals[k] = dd_phases_epochs[k] - dd_ranges_epochs[k] / LAMBDA_KU

    # Weighted average (all equal weights for now)
    float_N = np.mean(residuals, axis=0)
    Q_N = np.eye(M) * (2 * phase_sigma_cycles**2 / n_epochs)

    return float_N, Q_N


def simulate_ambiguity_resolution(
    n_sats: int = 6,
    n_epochs: int = 10,
    phase_sigma_cycles: float = 0.01,
    seed: int = 42,
) -> dict:
    """Simulate carrier phase ambiguity resolution.

    Creates a scenario with known integer ambiguities and tests
    whether they can be resolved from noisy phase measurements.

    Returns:
        Dict with success rate, errors, ratio values.
    """
    rng = np.random.default_rng(seed)
    n_dd = n_sats - 1  # Double differences

    # True integer ambiguities
    true_N = rng.integers(-1000, 1000, size=n_dd)

    # Generate multi-epoch observations
    dd_phases_all = []
    dd_ranges_all = []

    # True DD ranges change with geometry (satellite motion)
    base_ranges = rng.uniform(1e3, 1e5, n_dd)

    for epoch in range(n_epochs):
        # Geometry changes: range variation ~100 m/epoch (LEO fast motion)
        range_change = 100.0 * epoch * rng.standard_normal(n_dd)
        dd_ranges = base_ranges + range_change

        # True phase = range/λ + N
        true_phase = dd_ranges / LAMBDA_KU + true_N
        # Add noise
        dd_phases = true_phase + rng.normal(0, phase_sigma_cycles, n_dd)

        dd_phases_all.append(dd_phases)
        dd_ranges_all.append(dd_ranges)

    # Single-epoch resolution
    single_result = resolve_ambiguities(
        dd_phases_all[-1], dd_ranges_all[-1], phase_sigma_cycles,
    )

    # Multi-epoch resolution
    float_N, Q_N = multi_epoch_float(dd_phases_all, dd_ranges_all, phase_sigma_cycles)
    best_int, second_int, ratio = lambda_search(float_N, Q_N)
    multi_success = ratio >= 3.0

    # Check correctness
    single_correct = (single_result.fixed_ambiguities is not None and
                      np.all(single_result.fixed_ambiguities == true_N))
    multi_correct = np.all(best_int == true_N)

    return {
        "n_sats": n_sats,
        "n_epochs": n_epochs,
        "n_dd": n_dd,
        "true_ambiguities": true_N,
        "single_epoch": {
            "success": single_result.success,
            "correct": single_correct,
            "ratio": single_result.ratio_test,
            "n_fixed": single_result.n_fixed,
        },
        "multi_epoch": {
            "success": multi_success,
            "correct": multi_correct,
            "ratio": ratio,
            "float_residual_rms": float(np.sqrt(np.mean((float_N - true_N)**2))),
        },
        "wavelength_mm": LAMBDA_KU * 1000,
    }
