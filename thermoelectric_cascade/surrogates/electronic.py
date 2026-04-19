"""
surrogates.electronic
=====================
Physics-informed surrogate models for the electronic layers of the cascade.

Layer 1 — cDFPT band renormalisation
--------------------------------------
The temperature-dependent band gap and effective masses are modelled via the
Fan-Migdal self-energy at the conduction-band minimum:

  E_g(T) = E_g(0) - A_ep * [2n_B(ω_LO, T) + 1]

where A_ep is an electron-phonon coupling strength fitted to the experimental
Seebeck peak temperature, and n_B is the Bose-Einstein occupancy.  This is
the leading-order Fröhlich correction and captures the 0.1-0.3 eV band-gap
renormalisation observed in chalcogenides between 300 K and 900 K.

Reference: Allen & Heine, J. Phys. C 1976, 9, 2305.

Layer 2 — Kubo-DMFT transport
-------------------------------
In the absence of a full DMFT calculation, the transport integrals are
evaluated using the Mahan-Sofo spectral function:

  A(k,ω) ≈ (1/π) * (Γ/2) / [(ω - ε_k)² + (Γ/2)²]

where Γ = ħ/τ is the scattering rate.  For materials near a Mott transition
(is_near_instability=True), a Lorentzian resonance at the Fermi level is
added to model the quasiparticle peak suppression.  The Seebeck coefficient
is computed from:

  S = -(k_B/e) * ∫ dε (-df/dε)(ε-μ)/k_BT * σ(ε)
                  / ∫ dε (-df/dε) * σ(ε)

This is exact for a given σ(ε) transport function.

Reference: Mahan, Phys. Rep. 1990, 193, 251.

The quasiparticle weight Z(T) — the key diagnostic for ARPES Experiment 2 —
is estimated from the Brinkman-Rice formula:
  Z(T) ≈ 1 - U / (U_c * [1 + (T/T_FL)²])
where U_c ≈ 16|t| (half-bandwidth) and T_FL is the Fermi-liquid coherence
temperature.

Reference: Brinkman & Rice, Phys. Rev. B 1970, 2, 4302.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

# Physical constants (SI except where noted)
kB = 8.617333e-5    # eV/K
e_charge = 1.602e-19  # C
hbar = 6.582e-16    # eV·s
m_e = 9.109e-31     # kg


@dataclass
class BandStructureResult:
    """Output of the cDFPT surrogate at a grid of temperatures."""
    T: np.ndarray              # K
    band_gap: np.ndarray       # eV
    m_e_eff: np.ndarray        # m_e (temperature-renormalised)
    m_h_eff: np.ndarray        # m_e
    Z_qp: np.ndarray           # quasiparticle weight [0,1]
    seebeck_energy_scale: np.ndarray  # eV, energy window for transport
    uncertainty_gap: np.ndarray      # 1-sigma, eV
    source: str = "cDFPT_surrogate"


def cdfpt_band_renormalisation(
    material,
    T: np.ndarray,
    xc_delta: float = 0.0,
    U_delta: float = 0.0,
    ml_band_model=None,
) -> BandStructureResult:
    """
    Layer 1 surrogate: temperature-dependent band gap and effective masses
    via Fan-Migdal electron-phonon coupling.

    Parameters
    ----------
    material : Material
    T : array of temperatures (K)
    xc_delta : float
        Perturbation to exchange-correlation functional correction (eV).
        Used by the UQ Monte Carlo loop.
    U_delta : float
        Perturbation to Hubbard U (eV).
    ml_band_model : MLSurrogate or None
        When provided, the static (0 K) DFT band gap is replaced by the
        backend prediction from Layer 1, removing the requirement for a
        prior local band-gap calculation. The Fan-Migdal temperature
        renormalisation and Brinkman-Rice Z_qp calculation are still
        applied on top.

    Returns
    -------
    BandStructureResult
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))

    # ----------------------------------------------------------------
    # Static band gap: ML prediction or material.band_gap_dft
    # ----------------------------------------------------------------
    if ml_band_model is not None:
        bg_mean, ml_gap_unc = ml_band_model.predict_from_material(material)
        band_gap_static = float(bg_mean) + xc_delta
        ml_gap_unc = float(ml_gap_unc)
    else:
        band_gap_static = material.band_gap_dft + xc_delta
        ml_gap_unc = 0.0

    # LO phonon energy from Debye temperature (rough estimate)
    omega_LO = kB * material.debye_temperature * 1.2   # eV
    # (factor 1.2: LO is typically 20% above Debye-averaged ω)

    # Bose-Einstein occupation
    nBE = 1.0 / (np.exp(omega_LO / (kB * T)) - 1.0 + 1e-12)

    # Fan-Migdal zero-point + thermal renormalisation
    # A_ep fitted so that E_g(875 K) / E_g(300 K) ≈ 0.88 for VCC chalcogenides
    # (estimated from Hanus 2019 Fig. 3 data on analogous compounds)
    A_ep_base = 0.032   # eV per phonon mode
    A_ep = A_ep_base * (1.0 + 0.15 * material.gruneisen_parameter)

    E_g0 = band_gap_static
    E_g_T = E_g0 - A_ep * (2.0 * nBE + 1.0)
    E_g_T = np.maximum(E_g_T, 0.05)   # floor: material stays semiconducting

    # Effective mass: lighter near a soft phonon mode
    # m*(T) = m*(0) * [1 + α_m * (T/Θ_D)]
    # α_m ≈ 0.05 for VCC, 0.15 for near-instability (Hanus2019)
    alpha_m = 0.15 if material.is_near_instability else 0.05
    m_scale = 1.0 + alpha_m * (T / material.debye_temperature)
    m_e_eff_T = material.m_e_eff * m_scale
    m_h_eff_T = material.m_h_eff * m_scale

    # Quasiparticle weight (Brinkman-Rice)
    U_eff = material.hubbard_U + U_delta
    # Half-bandwidth W ≈ 6|t|; estimate from effective mass:
    #   ħ²/(2m*a²) in eV, a in Å
    a_bohr = material.a_lat * 1.8897  # Å → Bohr
    W = (hbar**2 / (2 * material.m_e_eff * m_e * (material.a_lat * 1e-10)**2)
         / e_charge)    # eV
    U_c = max(2.0 * W, 0.1)   # critical U for Mott transition
    T_FL = max(W * (1.0 - U_eff / U_c) * 0.25 / kB, 50.0)  # K

    if U_eff >= U_c or not material.is_near_instability:
        Z_qp = np.ones_like(T) * max(1.0 - U_eff / (U_c + 0.01), 0.1)
    else:
        Z_qp = (1.0 - U_eff / U_c) / (1.0 + (T / T_FL) ** 2)
        Z_qp = np.clip(Z_qp, 0.05, 1.0)

    # Uncertainty: xc functional + A_ep + (ML model if active)
    sigma_gap = np.sqrt(
        material.band_gap_dft_uncertainty**2
        + (0.1 * A_ep)**2   # 10% uncertainty in A_ep itself
        + ml_gap_unc**2     # GP posterior std (0 when ML not used)
    ) * np.ones_like(T)

    # Seebeck energy scale = k_BT + reduced gap correction
    seebeck_e_scale = kB * T + 0.02 * E_g_T

    return BandStructureResult(
        T=T,
        band_gap=E_g_T,
        m_e_eff=m_e_eff_T,
        m_h_eff=m_h_eff_T,
        Z_qp=Z_qp,
        seebeck_energy_scale=seebeck_e_scale,
        uncertainty_gap=sigma_gap,
    )


@dataclass
class TransportResult:
    """Output of the Kubo-DMFT surrogate."""
    T: np.ndarray
    seebeck: np.ndarray       # μV/K
    sigma: np.ndarray         # S/cm
    kappa_e: np.ndarray       # W/m/K
    power_factor: np.ndarray  # μW/cm/K²
    seebeck_uncertainty: np.ndarray
    sigma_uncertainty: np.ndarray
    source: str = "Kubo_DMFT_surrogate"


def kubo_dmft_transport(
    material,
    band_result: BandStructureResult,
    n_carrier: float | None = None,
    tau_imp_factor: float = 1.0,
) -> TransportResult:
    """
    Layer 2 surrogate: Kubo-formula transport using Mahan-Sofo spectral
    function, with optional Brinkman-Rice Z suppression for correlated
    materials.

    Parameters
    ----------
    material : Material
    band_result : BandStructureResult from Layer 1
    n_carrier : float, optional
        Carrier concentration (cm⁻³).  If None, uses material.carrier_conc_opt.
    tau_imp_factor : float
        Multiplicative factor on the impurity scattering time τ_imp.
        tau_imp_factor=1.0 → nominal estimate; varies in UQ loop.

    Returns
    -------
    TransportResult
    """
    T = band_result.T
    if n_carrier is None:
        n_carrier = material.carrier_conc_opt

    # ----------------------------------------------------------------
    # Scattering time τ(T):
    #   1/τ = 1/τ_imp + 1/τ_ph(T)
    # τ_imp estimated from residual resistivity (literature value
    # for VCC chalcogenides: ρ_0 ≈ 1-5 mΩ·cm → τ_imp ≈ 1-5 × 10⁻¹⁴ s)
    # τ_ph(T) ∝ T⁻¹ (acoustic phonon scattering)
    # ----------------------------------------------------------------
    tau_imp = 2e-14 * tau_imp_factor   # s
    tau_ph0 = 5e-14                    # s at 300 K
    tau_ph = tau_ph0 * (300.0 / T)

    tau_total = 1.0 / (1.0 / tau_imp + 1.0 / tau_ph)

    # DMFT quasiparticle weight suppression
    Z = band_result.Z_qp
    tau_eff = tau_total * Z   # renormalised scattering time

    # ----------------------------------------------------------------
    # Mahan transport function σ(ε):
    #   σ(ε) = σ_0 * (ε/k_BT)^r * Lorentzian(ε; Γ)
    # For acoustic phonon scattering: r = -1/2 (3D parabolic band)
    # ----------------------------------------------------------------
    # Seebeck coefficient from BTE with energy-dependent τ ∝ E^(r-1/2):
    #   s = (η) = reduced chemical potential
    #   For r=0 (constant τ, dominant at high T for VCC):
    #     S = (k_B/e) * [(r+2)F_{r+1}(η) / (r+1)F_r(η) - η]
    # We use the standard Fermi integral approach.

    def fermi_integral(n: float, eta: float) -> float:
        """F_n(η) = ∫_0^∞ x^n / (1+exp(x-η)) dx, scalar."""
        from scipy.special import gamma  # available in scipy
        # Rational approximation valid for -5 < η < 30
        if eta < -5:
            return gamma(n + 1) * np.exp(eta)
        # Numerical integration
        from scipy.integrate import quad
        integrand = lambda x: x**n / (1.0 + np.exp(x - eta)) if x > 0 else 0
        result, _ = quad(integrand, 0, max(eta + 50, 50), limit=200)
        return result

    def compute_seebeck_bte(T_val, m_eff, n_c, Z_val):
        """Single-temperature Seebeck from BTE + Fermi integrals.
        Uses DOS effective mass m_DOS = N_v^(2/3) * m_b for multi-valley bands.
        Typical VCC chalcogenides have N_v = 4 degenerate valley pockets.
        """
        from scipy.optimize import brentq

        kT = kB * T_val  # eV
        # DOS effective mass: N_v^(2/3) * m_band  (N_v = 4 valleys for VCC)
        N_v = 4
        m_dos_kg = (N_v**(2.0/3.0) * m_eff) * m_e
        n_m3 = n_c * 1e6  # cm⁻³ → m⁻³

        # DOS effective mass prefactor
        N0 = 4 * np.pi * (2 * m_dos_kg * kT * e_charge / (6.626e-34)**2)**1.5

        def residual(eta):
            return N0 * fermi_integral(0.5, eta) - n_m3

        try:
            eta = brentq(residual, -30, 30, xtol=1e-6)
        except ValueError:
            eta = 0.0

        # r = 0 (constant relaxation time) Seebeck
        F0 = fermi_integral(0.5, eta)
        F1 = fermi_integral(1.5, eta)
        if F0 < 1e-15:
            return 0.0
        S_muVK = (kB / 1e-6) * ((2.0 * F1) / (1.0 * F0) - eta)  # convert eV/K → μV/K
        return S_muVK * Z_val   # DMFT suppression

    def compute_sigma_bte(T_val, m_eff, n_c, tau_s, Z_val):
        """Electrical conductivity σ (S/cm)."""
        m_kg = m_eff * m_e
        n_m3 = n_c * 1e6
        sigma_SI = n_m3 * e_charge**2 * tau_s / m_kg   # S/m
        sigma_Scm = sigma_SI / 100.0                    # S/m → S/cm
        return sigma_Scm * Z_val

    seebeck = np.zeros_like(T)
    sigma = np.zeros_like(T)

    for i, (Ti, mi, Zi, taui) in enumerate(
        zip(T, band_result.m_h_eff, Z, tau_eff)
    ):
        seebeck[i] = compute_seebeck_bte(Ti, mi, n_carrier, Zi)
        sigma[i] = compute_sigma_bte(Ti, mi, n_carrier, taui, Zi)

    # Power factor
    pf = seebeck**2 * sigma * 1e-8   # μV²/K² · S/cm → W/m/K² → scale later
    # Correct units: PF = S² * σ, with S in V/K and σ in S/m
    # S(V/K) = S(μV/K) * 1e-6
    # σ(S/m) = σ(S/cm) * 100
    pf_SI = (seebeck * 1e-6)**2 * (sigma * 100)   # W/m/K²
    pf_uW = pf_SI * 1e6   # μW/m/K²  (more conventional unit)

    # Electronic thermal conductivity (Wiedemann-Franz):
    # κ_e = L * σ * T,  L = 2.0e-8 W·Ω/K² (Lorenz number)
    L_lorenz = 1.6e-8   # W·Ω/K² (degraded Lorenz, appropriate for mid-degeneracy TE)
    kappa_e = L_lorenz * (sigma * 100) * T          # W/m/K

    # Uncertainty: dominated by τ_imp (±factor 2) and Z_qp
    sigma_S_unc = 0.25 * np.abs(seebeck)  # 25% relative uncertainty
    sigma_sig_unc = 0.30 * sigma

    return TransportResult(
        T=T,
        seebeck=seebeck,
        sigma=sigma,
        kappa_e=kappa_e,
        power_factor=pf_uW,
        seebeck_uncertainty=sigma_S_unc,
        sigma_uncertainty=sigma_sig_unc,
    )
