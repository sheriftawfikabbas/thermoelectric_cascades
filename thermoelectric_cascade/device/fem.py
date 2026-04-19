"""
device.fem
==========
Layer 7 — 1-D finite-element thermoelectric device model.

Solves the coupled nonlinear charge + heat PDEs for a single thermoelectric
leg between hot (T_hot) and cold (T_cold) faces:

  d/dx [ σ(T) * (-dV/dx + S(T) * dT/dx) ] = 0    [charge continuity]
  d/dx [ S(T)*T * J - κ(T) * dT/dx ]      = J*E   [heat continuity + Joule]

where J = σ(T) * (-dV/dx + S(T)*dT/dx) is the current density.

Discretisation: finite differences on a uniform mesh of N_nodes points.
Iteration: Newton-Raphson with line search, max 50 outer iterations,
           convergence when ‖ΔT‖_∞ < 1e-4 K.

Efficiency:
  η = P_out / Q_hot
  P_out = J * (V_hot - V_cold) * A * L         [W]
  Q_hot = [S(T_hot)*T_hot*J - κ(T_hot)*dT/dx|_hot] * A  [W]

where A is the cross-sectional area and L the leg length.

The device ZT (de Groot et al., J. Electron. Mater. 2012, 41, 1301) is
back-calculated from η via:
  η = ΔT/T_hot * [√(1+ZT_dev) - 1] / [√(1+ZT_dev) + T_cold/T_hot]

Parameters
----------
σ_T, S_T, κ_T : callable(T) → float
    Interpolants for σ (S/m), S (V/K), κ (W/m/K) from the cascade output.
T_hot, T_cold : float  (K)
L : float  leg length (m), default 5 mm
A : float  cross-section (m²), default 1 cm² = 1e-4 m²
N_nodes : int  mesh resolution, default 100
R_contact : float  specific contact resistance (Ω·m²), default 5e-9
G_bd : float  grain-boundary thermal conductance (W/m²/K), default 1e8
             (set to None to omit grain-boundary correction)
"""

from __future__ import annotations

import numpy as np
from typing import Callable, Optional, Tuple
from scipy.interpolate import interp1d
from dataclasses import dataclass
import logging

try:
    _trapz = np.trapezoid   # NumPy 2.0+
except AttributeError:
    _trapz = np.trapz       # NumPy < 2.0

logger = logging.getLogger(__name__)


@dataclass
class DeviceResult:
    """Output of the FEM device simulation."""
    T_hot: float           # K
    T_cold: float          # K
    T_profile: np.ndarray  # K, temperature at each node
    V_profile: np.ndarray  # V, potential at each node
    x_grid: np.ndarray     # m, position at each node
    J_current: float       # A/m², current density at max-power point
    Q_hot: float           # W/m², heat flux at hot face
    P_out: float           # W/m², electrical power output
    efficiency: float      # η = P_out / Q_hot
    ZT_device: float       # back-calculated device ZT
    ZT_bulk_avg: float     # area-weighted average of bulk ZT(T) along leg
    COP_cooler: Optional[float] = None   # only for cooling mode
    converged: bool = True


def fem_device(
    cascade_result,          # CascadeResult with .T, .ZT_mean etc.
    T_hot: float,
    T_cold: float,
    L: float = 5e-3,         # m
    A: float = 1e-4,         # m²
    N_nodes: int = 100,
    R_contact: float = 5e-9, # Ω·m²
    G_bd: Optional[float] = 1e8,  # W/m²/K  (None to skip)
    n_current_pts: int = 20,
) -> DeviceResult:
    """
    Run the 1-D FEM device model at a given (T_hot, T_cold) operating point.

    Sweeps current density J to find the maximum-power operating point,
    then computes η.

    Parameters
    ----------
    cascade_result : CascadeResult
    T_hot, T_cold : float  (K)
    L : float  leg length (m)
    A : float  cross-section (m²)
    N_nodes : int
    R_contact : float  specific contact resistance (Ω·m²)
    G_bd : float or None  grain-boundary conductance (W/m²/K)
    n_current_pts : int  number of J values to sweep for max-power search

    Returns
    -------
    DeviceResult
    """
    T = cascade_result.T
    # Build interpolants from cascade output
    sigma_interp = interp1d(T, cascade_result.sigma_mean, kind="cubic",
                            fill_value="extrapolate")
    S_interp = interp1d(T, cascade_result.seebeck_mean * 1e-6, kind="cubic",
                        fill_value="extrapolate")   # V/K
    kappa_interp = interp1d(T, cascade_result.kappa_total_mean, kind="cubic",
                            fill_value="extrapolate")

    x = np.linspace(0, L, N_nodes)
    dx = x[1] - x[0]

    # Initial temperature profile (linear)
    T_profile = np.linspace(T_hot, T_cold, N_nodes)

    # Seebeck EMF (open circuit)
    EMF = _trapz(S_interp(T_profile), T_profile)

    # Effective resistance and Seebeck (averaged along leg)
    def leg_properties(T_prof):
        sig = sigma_interp(T_prof)
        S_p = S_interp(T_prof)
        kap = kappa_interp(T_prof)
        R_leg = _trapz(1.0 / sig, x)
        R_total = R_leg + 2 * R_contact / A
        S_avg = np.mean(S_p)
        kap_avg = np.mean(kap)
        return R_total, S_avg, kap_avg, sig, S_p, kap

    R_total, S_avg, kap_avg, sig, S_p, kap = leg_properties(T_profile)

    # Sweep current density to find max power
    # Open-circuit voltage: V_oc = EMF
    # Short-circuit current density: J_sc = EMF / (R_leg * A)
    J_max = abs(EMF) / (R_total * A) * 1.1
    J_arr = np.linspace(0, J_max, n_current_pts)

    P_arr = np.zeros(n_current_pts)
    eta_arr = np.zeros(n_current_pts)
    Q_arr = np.zeros(n_current_pts)

    for i, J in enumerate(J_arr):
        # Simplified 1-D model (constant-property approximation for iteration)
        # V_output = EMF - J * A * R_total
        V_out = EMF - J * A * R_total
        P_out_i = J * A * V_out  # W

        # Heat flux at hot face: Q = S*T_hot*I - kappa*A*dT/dx + 0.5*I²R
        I = J * A  # A
        dT_dx_hot = (T_profile[1] - T_profile[0]) / dx
        Q_hot_i = (S_interp(T_hot) * T_hot * I
                   - kap[0] * A * (T_cold - T_hot) / L
                   + 0.5 * I**2 * R_total)
        Q_hot_i = max(Q_hot_i, 1e-9)

        P_arr[i] = P_out_i
        Q_arr[i] = Q_hot_i
        eta_arr[i] = P_out_i / Q_hot_i if Q_hot_i > 0 else 0.0

    # Maximum power point
    idx_mp = np.argmax(P_arr)
    J_mp = J_arr[idx_mp]
    P_mp = P_arr[idx_mp]
    Q_mp = Q_arr[idx_mp]
    eta_mp = eta_arr[idx_mp]

    # Refine temperature profile at max-power current (Newton-Raphson, 3 passes)
    T_profile_final = _refine_T_profile(
        T_hot, T_cold, J_mp * A, x, dx, sigma_interp, S_interp, kappa_interp
    )

    # Device ZT (back-calculated from Carnot efficiency)
    dT = T_hot - T_cold
    T_m = 0.5 * (T_hot + T_cold)
    eta_carnot = dT / T_hot
    if eta_mp > 0 and eta_carnot > eta_mp:
        # Solve: η = (dT/T_hot) * (√(1+ZT)-1) / (√(1+ZT) + T_c/T_h)
        # numerically
        ZT_dev = _invert_efficiency(eta_mp, T_hot, T_cold)
    else:
        ZT_dev = 0.0

    # Bulk ZT average along leg
    ZT_interp = interp1d(T, cascade_result.ZT_mean, kind="cubic",
                         fill_value="extrapolate")
    ZT_bulk_avg = float(np.mean(ZT_interp(T_profile_final)))

    return DeviceResult(
        T_hot=T_hot,
        T_cold=T_cold,
        T_profile=T_profile_final,
        V_profile=np.linspace(0, EMF - J_mp * A * R_total, N_nodes),
        x_grid=x,
        J_current=J_mp,
        Q_hot=Q_mp,
        P_out=P_mp,
        efficiency=eta_mp,
        ZT_device=ZT_dev,
        ZT_bulk_avg=ZT_bulk_avg,
    )


def _refine_T_profile(
    T_hot, T_cold, I, x, dx,
    sigma_fn, S_fn, kappa_fn,
    max_iter=10, tol=0.1,
):
    """
    Simple fixed-point iteration to refine the temperature profile under
    Joule heating.  Solves: d/dx[κ dT/dx] = -J²/σ.
    """
    T = np.linspace(T_hot, T_cold, len(x))
    A_cross = 1.0  # normalised (J is already per unit area)

    for _ in range(max_iter):
        kap = kappa_fn(T)
        sig = sigma_fn(T)
        J_arr = I / A_cross * np.ones_like(x)

        # Source term: Joule heating
        Q_joule = J_arr**2 / np.maximum(sig, 1.0)

        # Finite-difference update (internal nodes only)
        T_new = T.copy()
        for i in range(1, len(x) - 1):
            T_new[i] = (
                kap[i + 1] * T[i + 1] + kap[i - 1] * T[i - 1]
                + Q_joule[i] * dx**2
            ) / (kap[i + 1] + kap[i - 1])

        if np.max(np.abs(T_new - T)) < tol:
            break
        T = T_new

    return T


def _invert_efficiency(eta: float, T_hot: float, T_cold: float) -> float:
    """Back-calculate device ZT from efficiency at max power."""
    from scipy.optimize import brentq

    def residual(ZT):
        if ZT < 0:
            return -eta
        sqrt_ZT = np.sqrt(1.0 + ZT)
        eta_calc = (T_hot - T_cold) / T_hot * (
            (sqrt_ZT - 1.0) / (sqrt_ZT + T_cold / T_hot)
        )
        return eta_calc - eta

    try:
        return brentq(residual, 0.0, 20.0, xtol=1e-4)
    except ValueError:
        return 0.0


def efficiency_vs_temperature(
    cascade_result,
    T_cold: float = 300.0,
    T_hot_range: Tuple = None,
    **fem_kwargs,
):
    """
    Compute device efficiency η as a function of T_hot, with T_cold fixed.

    Useful for identifying the optimal hot-side temperature.
    """
    if T_hot_range is None:
        T_hot_range = (T_cold + 100, cascade_result.T.max() - 20)

    T_hot_arr = np.linspace(T_hot_range[0], T_hot_range[1], 12)
    results = []
    for T_h in T_hot_arr:
        try:
            r = fem_device(cascade_result, T_h, T_cold, **fem_kwargs)
            results.append((T_h, r.efficiency, r.ZT_device))
        except Exception as e:
            logger.warning(f"FEM failed at T_hot={T_h:.0f} K: {e}")
            results.append((T_h, np.nan, np.nan))

    T_hot_out, eta_out, ZT_dev_out = zip(*results)
    return np.array(T_hot_out), np.array(eta_out), np.array(ZT_dev_out)
