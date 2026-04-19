"""
surrogates.phonon_callaway
==========================
Layer 3 surrogate for the LLM2 cascade.

Debye-Callaway lattice thermal conductivity
--------------------------------------------
The Callaway integral model solves the phonon Boltzmann transport equation
in the single-mode relaxation-time approximation (RTA) with three
competing scattering channels:

  1/τ_C(ω, T) = 1/τ_U(ω, T)   [Umklapp]
              + 1/τ_dis(ω)      [mass-disorder / Rayleigh]
              + 1/τ_gb          [grain-boundary]

giving

  κ_L(T) = (k_B / 2π² v_s) * (k_B T / ħ)³
             ∫_0^{x_D} τ_C(x, T) * x⁴ e^x / (e^x - 1)² dx

where x = ħω / k_B T, x_D = θ_D / T.

Scattering rates
----------------
Umklapp (modified Slack-Gruneisen form):
  1/τ_U = B_U * ω² * T * exp(-θ_D / 3T)
  B_U = ħ γ² / (M_avg v_s² θ_D)

Mass-fluctuation disorder (Klemens 1955):
  1/τ_dis = (V_0 / 4π v_s³) * Γ * ω⁴
  Γ = Σ_i f_i (Δm_i / m_avg)² (same as LLM1 Klemens parameter)

Grain boundary (Casimir 1938):
  1/τ_gb = v_s / L_grain

The speed of sound v_s is estimated from the Debye temperature:
  v_s = k_B θ_D / (ħ * (6π² n)^{1/3})

where n = N_atoms / V_cell is the number density.

Comparison with LLM1 Layer 3
------------------------------
LLM1 uses a Gaussian-process surrogate trained on 28 literature κ_L values.
LLM2 replaces this with the first-principles Callaway integral — no fitted
data points, only material parameters (θ_D, γ, V, M_avg, composition).
The tradeoff: LLM2 Layer 3 is parameter-free but depends more sensitively
on the Grüneisen parameter; LLM1 ML has better empirical calibration but
requires training data.

References
----------
Callaway J., Phys. Rev. 1959, 113, 1046.
Klemens P. G., Proc. Phys. Soc. A 1955, 68, 1113.
Morelli D. T. & Slack G. A., in High Thermal Conductivity Materials,
  Springer 2006, pp. 37-68.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .phonon import PhononResult, _klemens_parameter

# Physical constants (SI)
kB_SI   = 1.38065e-23   # J/K
hbar_SI = 1.05457e-34   # J·s
kB_eV   = 8.617333e-5   # eV/K


def callaway_kappa_L(
    material,
    T: np.ndarray,
    grain_size_nm: float = 1e6,
    gruneisen_delta: float = 0.0,
    disorder_factor: float = 1.0,
    n_quad: int = 200,
) -> PhononResult:
    """
    Layer 3 surrogate (LLM2): κ_L(T) from the Debye-Callaway integral.

    Uses Umklapp + mass-disorder + grain-boundary scattering within the
    single-mode relaxation-time approximation.

    Parameters
    ----------
    material : Material
    T : array of temperatures (K)
    grain_size_nm : float
        Grain size L (nm) for the Casimir grain-boundary term.
        Default 1e6 nm (effectively single crystal / no GB scattering).
    gruneisen_delta : float
        Perturbation to the Grüneisen parameter for UQ sampling (unitless).
    disorder_factor : float
        Multiplicative factor on the Klemens disorder strength Γ.
    n_quad : int
        Number of Gauss-Legendre quadrature points for the Callaway integral.
        Default 200 (converges to < 0.1 % for all physical inputs).

    Returns
    -------
    PhononResult
        Same dataclass as ``scph_kappa_L``; fully drop-in compatible.
        ``source`` is set to 'Callaway_BTE_surrogate'.
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))

    # ── Material parameters ──────────────────────────────────────────────────
    theta_D   = float(material.debye_temperature)          # K
    gamma_0   = float(material.gruneisen_parameter) + gruneisen_delta
    gamma_0   = max(gamma_0, 0.1)                          # floor: γ > 0
    V_A3      = float(material.volume) / int(material.n_atoms)  # Å³/atom
    V_m3      = V_A3 * 1e-30                               # m³/atom
    M_avg_kg  = float(material.avg_atomic_mass) * 1.66054e-27   # kg/atom
    n_m3      = 1.0 / V_m3                                 # atoms/m³

    # ── Debye speed of sound v_s ─────────────────────────────────────────────
    # v_s = k_B θ_D / (ħ (6π² n)^{1/3})
    v_s = kB_SI * theta_D / (hbar_SI * (6.0 * np.pi**2 * n_m3) ** (1.0 / 3.0))

    # ── Klemens mass-disorder parameter Γ ───────────────────────────────────
    gamma_klemens = _klemens_parameter(material.composition, disorder_factor)

    # Disorder scattering prefactor: A_dis = V_0 Γ / (4π v_s³)
    A_dis = V_m3 * gamma_klemens / (4.0 * np.pi * v_s ** 3)

    # Grain-boundary scattering rate: Γ_gb = v_s / L_grain (s⁻¹)
    L_grain_m = grain_size_nm * 1e-9
    rate_gb   = v_s / L_grain_m

    # ── Umklapp scattering prefactor ─────────────────────────────────────────
    # B_U = ħ γ² / (M_avg v_s² θ_D)  [units: 1/(K·s)]
    B_U = hbar_SI * gamma_0 ** 2 / (M_avg_kg * v_s ** 2 * theta_D)

    # ── Gauss-Legendre quadrature points on (0, 1) mapped to (0, x_D = θ_D/T)
    xi_pts, xi_wts = np.polynomial.legendre.leggauss(n_quad)
    # Map from (-1,1) to (0, 1) via t = (xi + 1)/2; x = t * x_D
    t_pts = 0.5 * (xi_pts + 1.0)    # in (0, 1)
    t_wts = 0.5 * xi_wts             # Jacobian for change of variables

    # ── Cahill-Pohl minimum κ_L ──────────────────────────────────────────────
    kappa_min_SI = 0.5 * kB_SI * n_m3 ** (2.0 / 3.0) * (1.2 * v_s + 0.6 * v_s)
    kappa_L_min  = np.ones_like(T) * kappa_min_SI

    # ── Prefactor: (k_B / 2π² v_s) * (k_B T / ħ)³ ──────────────────────────
    # At each T the prefactor changes via (k_B T / ħ)³.
    # Factor out: C_pre(T) = k_B / (2 π² v_s) * (k_B T / ħ)³

    kappa_L = np.zeros_like(T)
    gamma_eff_arr = np.zeros_like(T)

    for i_T, Ti in enumerate(T):
        x_D = theta_D / Ti
        x_pts = t_pts * x_D   # quadrature nodes in (0, x_D)

        # Bose-Einstein weighting kernel  x⁴ e^x / (e^x - 1)²
        exp_x = np.exp(np.minimum(x_pts, 500.0))
        be_kernel = x_pts ** 4 * exp_x / (exp_x - 1.0) ** 2

        # Scattering rates at each x (= ħω/k_BT)
        omega_pts = x_pts * kB_SI * Ti / hbar_SI   # rad/s

        # Umklapp: 1/τ_U = B_U ω² T exp(-θ_D / 3T)
        rate_U = B_U * omega_pts ** 2 * Ti * np.exp(-theta_D / (3.0 * Ti))

        # Disorder (Rayleigh): 1/τ_dis = A_dis ω⁴
        rate_dis = A_dis * omega_pts ** 4

        # Total scattering rate
        rate_total = rate_U + rate_dis + rate_gb

        # Relaxation time τ_C = 1 / rate_total
        tau_C = np.where(rate_total > 0.0, 1.0 / rate_total, 0.0)

        # Integrand: τ_C * kernel  (weighted)
        integrand = tau_C * be_kernel

        # Quadrature: integral ≈ x_D * Σ_j w_j * integrand(x_D * t_j)
        integral_val = x_D * np.dot(t_wts, integrand)

        # κ_L(T) = [k_B / (2π² v_s)] * (k_B Ti / ħ)³ * integral_val
        C_pre = kB_SI / (2.0 * np.pi ** 2 * v_s) * (kB_SI * Ti / hbar_SI) ** 3
        kappa_L[i_T] = max(C_pre * integral_val, kappa_L_min[i_T])

        # Effective Grüneisen: γ_eff enters through B_U; track for output
        gamma_eff_arr[i_T] = gamma_0

    # ── Phonon MFP spectrum ──────────────────────────────────────────────────
    # For the device model (Layer 7 grain-boundary correction).
    # Use first temperature point as representative.
    omega_D_THz  = kB_eV * theta_D / 4.136e-3
    omega_grid   = np.linspace(0.05, 1.0, 30) * omega_D_THz   # THz
    omega_grid_SI = omega_grid * 2.0 * np.pi * 1e12            # rad/s
    Ti_rep        = float(T[len(T) // 2])   # mid-range representative T

    rate_U_rep  = B_U * omega_grid_SI ** 2 * Ti_rep * np.exp(-theta_D / (3.0 * Ti_rep))
    rate_dis_rep = A_dis * omega_grid_SI ** 4
    rate_tot_rep = rate_U_rep + rate_dis_rep + rate_gb
    tau_rep      = np.where(rate_tot_rep > 0.0, 1.0 / rate_tot_rep, 0.0)
    mfp_rep_nm   = v_s * tau_rep * 1e9   # m → nm

    # Broadcast to (N_T, N_omega); scale with temperature via τ ∝ 1/T
    T_scale    = (Ti_rep / T) ** 1.5
    mfp_spectrum = np.outer(T_scale, mfp_rep_nm)

    # ── Uncertainty: ±25% (analytical Callaway accuracy vs experiment) ───────
    kappa_L_uncertainty = 0.25 * kappa_L

    return PhononResult(
        T=T,
        kappa_L=kappa_L,
        kappa_L_min=kappa_L_min,
        gruneisen_eff=gamma_eff_arr,
        mfp_spectrum=mfp_spectrum,
        omega_grid=omega_grid,
        klemens_gamma=gamma_klemens,
        kappa_L_uncertainty=kappa_L_uncertainty,
        source="Callaway_BTE_surrogate",
    )
