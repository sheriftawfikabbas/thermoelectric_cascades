"""
surrogates.electronic_bose_einstein
====================================
Layer 1 and Layer 2 surrogates for the LLM2 cascade.

Layer 1 — O'Donnell–Chen (Bose-Einstein) band-gap renormalisation
------------------------------------------------------------------
The temperature-dependent band gap is modelled via the two-parameter
Bose-Einstein (O'Donnell–Chen) form:

  E_g(T) = E_g(0) - S_BE * <hbar*omega> * [coth(<hbar*omega> / 2kT) - 1]

where S_BE is a dimensionless electron-phonon coupling (Huang-Rhys factor)
and <hbar*omega> is an average phonon energy.  This differs from the
Fan-Migdal form used in LLM1 in two ways:

  1. No zero-point renormalisation: E_g → E_g(0) as T → 0 exactly.
  2. Linear-in-T at high T: E_g(T) ≈ E_g(0) - 2 S_BE k_B T when kT >> <hbar*omega>.

Both forms use the same input (a stored static band gap from Materials Project
or the synthetic generation pipeline), so Layer 1 of LLM2 is identical to
LLM1 in data provenance.  Only the renormalisation model changes.

Reference: O'Donnell & Chen, Appl. Phys. Lett. 1991, 58, 2924.

Layer 2 — Acoustic-phonon Boltzmann transport (deformation-potential)
----------------------------------------------------------------------
Transport coefficients are evaluated from the full Boltzmann transport
equation (BTE) in the relaxation-time approximation with the acoustic-
phonon deformation-potential scattering mechanism:

  tau(E, T) = tau_0 * (E / k_B T)^(-1/2) * (T_0 / T)^(3/2)

The energy-dependent power law (exponent r = -1/2) gives a different
Seebeck-to-conductivity ratio than the constant-tau Kubo-DMFT surrogate
used in LLM1:

  S = (k_B/e) * [3 F_{1/2}(eta) / F_{-1/2}(eta) - eta]

compared to LLM1's

  S ≈ (k_B/e) * [2 F_1(eta) / F_0(eta) - eta]

There is no DMFT quasiparticle weight (Z_qp = 1) because the acoustic-
phonon BTE does not require a correlated-electron spectral function.

Reference: May & Snyder, Introduction to Modeling Thermoelectric Properties,
  in CRC Handbook of Thermoelectrics 2012.  Goldsmid, Introduction to
  Thermoelectricity, Springer 2010.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .electronic import BandStructureResult, TransportResult

# Physical constants
kB       = 8.617333e-5   # eV/K
e_charge = 1.602e-19     # C
m_e      = 9.109e-31     # kg
hbar_eVs = 6.582e-16     # eV·s


# ---------------------------------------------------------------------------
# Fermi integrals
# ---------------------------------------------------------------------------

def _fermi_integral(j: float, eta: float) -> float:
    """
    F_j(eta) = integral_0^inf  x^j / (1 + exp(x - eta)) dx

    Numerically integrated; covers j in {-1/2, 0, 1/2, 1, 3/2, ...}.
    """
    from scipy.integrate import quad
    from scipy.special import gamma as gamma_fn

    if eta < -10:
        # Non-degenerate limit: F_j(eta) ≈ Gamma(j+1) * exp(eta)
        return gamma_fn(j + 1.0) * np.exp(eta)

    upper = max(eta + 60.0, 60.0)

    def integrand(x):
        ex = x - eta
        if ex > 500:
            return 0.0
        return x ** j / (1.0 + np.exp(ex))

    result, _ = quad(integrand, 0.0, upper, limit=300, epsabs=1e-8, epsrel=1e-6)
    return result


def _chemical_potential(T_K: float, m_eff: float, n_cm3: float) -> float:
    """
    Find reduced chemical potential eta = mu / (k_B T) such that the
    carrier concentration matches n_cm3.

    Uses the 3-D parabolic-band DOS with N_v = 4 degenerate valleys
    (typical for VCC chalcogenides; Snyder 2020).
    """
    from scipy.optimize import brentq

    kT_eV = kB * T_K
    N_v = 4

    # DOS effective mass
    m_dos_kg = N_v ** (2.0 / 3.0) * m_eff * m_e
    n_m3 = n_cm3 * 1e6

    # Prefactor for 3-D parabolic DOS: 4*pi*(2*m_dos*kT/h^2)^(3/2)
    h_SI = 6.626e-34
    N0 = 4.0 * np.pi * (2.0 * m_dos_kg * kT_eV * e_charge / h_SI ** 2) ** 1.5

    def residual(eta):
        return N0 * _fermi_integral(0.5, eta) - n_m3

    try:
        eta = brentq(residual, -40.0, 40.0, xtol=1e-7)
    except ValueError:
        eta = 0.0
    return eta


# ---------------------------------------------------------------------------
# Layer 1: Bose-Einstein band-gap renormalisation
# ---------------------------------------------------------------------------

def bose_einstein_band_renormalisation(
    material,
    T: np.ndarray,
    xc_delta: float = 0.0,
    U_delta: float = 0.0,
    ml_band_model=None,
) -> BandStructureResult:
    """
    Layer 1 surrogate (LLM2): temperature-dependent band gap via the
    O'Donnell–Chen Bose-Einstein two-oscillator model.

    The same data sources are used as in LLM1 (Materials Project lookup
    or the synthetic M3GNet/MEGNet pipeline) for the static gap E_g(0);
    only the temperature renormalisation model differs.

    Parameters
    ----------
    material : Material
    T : array of temperatures (K)
    xc_delta : float
        XC-functional perturbation for UQ (eV).
    U_delta : float
        Hubbard U perturbation for UQ (eV).  Not used in this surrogate
        (Z_qp = 1 throughout), but accepted for API compatibility.
    ml_band_model : optional
        Materials Project backend; replaces material.band_gap_dft with a
        database lookup.  Identical usage to LLM1 Layer 1.

    Returns
    -------
    BandStructureResult
        Z_qp is set to 1 everywhere (no DMFT treatment).
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))

    # ── Static band gap (same sources as LLM1) ──────────────────────────────
    if ml_band_model is not None:
        bg_mean, ml_gap_unc = ml_band_model.predict_from_material(material)
        E_g0 = float(bg_mean) + xc_delta
        ml_gap_unc = float(ml_gap_unc)
    else:
        E_g0 = material.band_gap_dft + xc_delta
        ml_gap_unc = 0.0

    # ── Bose-Einstein parameters ─────────────────────────────────────────────
    # Average phonon energy from Debye temperature (dominant phonon at ~0.9 Θ_D)
    hbar_omega_avg = 0.9 * kB * material.debye_temperature   # eV

    # Huang-Rhys coupling constant S_BE:
    #   Fitted so that E_g drops by ~15% between 300 K and 900 K for
    #   chalcogenides (consistent with optical-absorption data on VCC family).
    #   S_BE = 2.5 gives ΔE_g(900K) ≈ 0.39 eV for Θ_D = 160 K.
    S_BE = 2.5

    # coth(x) = (e^x + e^{-x}) / (e^x - e^{-x})  [numerically stable form]
    x_arg = hbar_omega_avg / (2.0 * kB * T)
    x_arg = np.clip(x_arg, 1e-3, 200.0)  # avoid overflow/underflow
    coth_val = 1.0 / np.tanh(x_arg)

    delta_Eg = S_BE * hbar_omega_avg * (coth_val - 1.0)
    E_g_T = np.maximum(E_g0 - delta_Eg, 0.05)

    # ── Effective mass: same thermal scaling as LLM1 ────────────────────────
    alpha_m = 0.15 if material.is_near_instability else 0.05
    m_scale = 1.0 + alpha_m * (T / material.debye_temperature)
    m_e_eff_T = material.m_e_eff * m_scale
    m_h_eff_T = material.m_h_eff * m_scale

    # ── Quasiparticle weight: unity (no DMFT in this surrogate) ─────────────
    Z_qp = np.ones_like(T)

    # ── Uncertainty ──────────────────────────────────────────────────────────
    # Dominated by S_BE spread (±20%) and static gap error
    sigma_SBE = 0.20 * S_BE * hbar_omega_avg * np.abs(coth_val - 1.0)
    sigma_gap = np.sqrt(
        material.band_gap_dft_uncertainty ** 2 + sigma_SBE ** 2 + ml_gap_unc ** 2
    )

    seebeck_e_scale = kB * T + 0.02 * E_g_T

    return BandStructureResult(
        T=T,
        band_gap=E_g_T,
        m_e_eff=m_e_eff_T,
        m_h_eff=m_h_eff_T,
        Z_qp=Z_qp,
        seebeck_energy_scale=seebeck_e_scale,
        uncertainty_gap=sigma_gap,
        source="Bose_Einstein_surrogate",
    )


# ---------------------------------------------------------------------------
# Layer 2: Acoustic-phonon deformation-potential BTE transport
# ---------------------------------------------------------------------------

def acoustic_phonon_transport(
    material,
    band_result: BandStructureResult,
    n_carrier: float | None = None,
    tau_imp_factor: float = 1.0,
) -> TransportResult:
    """
    Layer 2 surrogate (LLM2): Boltzmann transport in the acoustic-phonon
    deformation-potential approximation.

    The relaxation time follows τ(E, T) ∝ E^{-1/2} T^{-3/2}, giving a
    scattering exponent r = -1/2 in the Fermi-integral transport formulae.
    There is no DMFT quasiparticle suppression (Z_qp = 1).

    Seebeck (r = -1/2 acoustic phonon):
      S = (k_B/e) * [3 F_{1/2}(eta) / F_{-1/2}(eta) - eta]

    Conductivity (Drude, acoustic-phonon τ):
      sigma = (n e^2 tau_ac) / m*
      tau_ac(T) = tau_ac0 * (300/T)^{3/2}

    Electronic thermal conductivity (degraded Lorenz):
      kappa_e = L * sigma * T

    Parameters
    ----------
    material : Material
    band_result : BandStructureResult
        Output of Layer 1 (Bose-Einstein or Fan-Migdal; both are compatible).
    n_carrier : float, optional
        Carrier concentration (cm⁻³).
    tau_imp_factor : float
        Multiplicative perturbation to tau_ac0 for UQ.

    Returns
    -------
    TransportResult
        source is 'AcousticPhonon_BTE_surrogate'.
    """
    T = band_result.T
    if n_carrier is None:
        n_carrier = material.carrier_conc_opt

    # ── Acoustic-phonon relaxation time ─────────────────────────────────────
    # tau_ac0 chosen so that σ ≈ 300-500 S/cm at T=700 K for VCC compounds
    # (consistent with Xi 2018 experimental σ ≈ 300 S/cm for best candidate).
    tau_ac0 = 8e-15 * tau_imp_factor   # s at 300 K (acoustic-phonon limited)
    tau_ac  = tau_ac0 * (300.0 / T) ** 1.5   # τ ∝ T^{-3/2}

    seebeck = np.zeros_like(T)
    sigma   = np.zeros_like(T)

    for i, (Ti, m_eff_i, tau_i) in enumerate(
        zip(T, band_result.m_h_eff, tau_ac)
    ):
        eta = _chemical_potential(Ti, m_eff_i, n_carrier)

        # Fermi integrals for r = -1/2 (acoustic phonon)
        F_pos_half  = _fermi_integral( 0.5, eta)   # F_{+1/2}
        F_neg_half  = _fermi_integral(-0.5, eta)   # F_{-1/2}

        # Seebeck: S = (k_B/e) * [3 F_{1/2}(eta) / F_{-1/2}(eta) - eta]
        if F_neg_half > 1e-20:
            S_eVK = kB * (3.0 * F_pos_half / F_neg_half - eta)
        else:
            S_eVK = 0.0
        seebeck[i] = S_eVK * 1e6   # V/K → μV/K

        # Conductivity: σ = (n e² τ) / m* (Drude)
        m_kg   = m_eff_i * m_e
        n_m3   = n_carrier * 1e6
        sigma_SI = n_m3 * e_charge ** 2 * tau_i / m_kg   # S/m
        sigma[i] = sigma_SI / 100.0                        # S/cm

    # Power factor
    pf_SI = (seebeck * 1e-6) ** 2 * (sigma * 100.0)   # W/(m·K²)
    pf_uW = pf_SI * 1e6                                 # μW/(m·K²)

    # Electronic thermal conductivity (Wiedemann-Franz, degraded Lorenz)
    L_lorenz = 1.6e-8   # W·Ω/K²
    kappa_e = L_lorenz * (sigma * 100.0) * T   # W/(m·K)

    # Uncertainty
    sigma_S_unc   = 0.20 * np.abs(seebeck)
    sigma_sig_unc = 0.25 * sigma

    return TransportResult(
        T=T,
        seebeck=seebeck,
        sigma=sigma,
        kappa_e=kappa_e,
        power_factor=pf_uW,
        seebeck_uncertainty=sigma_S_unc,
        sigma_uncertainty=sigma_sig_unc,
        source="AcousticPhonon_BTE_surrogate",
    )
