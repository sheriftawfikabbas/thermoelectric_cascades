"""
surrogates.phonon
=================
Layer 3 — SCPH thermal conductivity surrogate
Layer 4 — SQS disorder correction

SCPH κ_L surrogate
------------------
The Slack model for lattice thermal conductivity provides a physically
motivated starting point:

  κ_L(T) = A * M_avg * θ_D³ * V^(1/3) / (γ² * n^(2/3) * T)

where M_avg is the average atomic mass, θ_D the Debye temperature, V the
volume per atom, γ the Grüneisen parameter, and n the number of atoms per
unit cell.  This is the Slack formula (Slack 1973, J. Phys. Chem. Solids).

The SCPH correction enters through the temperature-dependent Grüneisen
parameter:
  γ_eff(T) = γ_0 * [1 + α_γ * (T/θ_D - 1)]

for materials near a structural instability (is_near_instability=True),
γ increases sharply near T_c, softening κ_L more rapidly than the
harmonic 1/T law.

The Callaway model then distributes κ_L into contributions from
Normal (N) and Umklapp (U) processes, giving the frequency-dependent
mean free path spectrum needed for the grain-boundary correction in Layer 7.

Reference:
  Slack 1973: J. Phys. Chem. Solids 34, 321
  Callaway 1959: Phys. Rev. 113, 1046
  Cahill 1992: Phys. Rev. B 46, 6131 (minimum κ_L limit)

SQS disorder correction (Layer 4)
----------------------------------
In a disordered material, mass fluctuations on the cation sublattice
scatter phonons via Rayleigh scattering:

  1/τ_dis(ω) = (V_0/4π) * (ω⁴/v³) * Γ

where Γ = Σ_i f_i (Δm_i/m_avg)² is the Klemens disorder scattering
parameter, f_i the site fraction of species i, and Δm_i = m_i - m_avg.

Reference: Klemens 1955, Proc. Phys. Soc. A 68, 1113.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

kB = 8.617333e-5    # eV/K


# Atomic masses for computing Klemens parameter.
# Covers all elements present in the VCC screening library (Xi et al. 2018)
# and common thermoelectric chalcogenides.
ATOMIC_MASSES = {
    # Group IB
    "Cu": 63.55,  "Ag": 107.87, "Au": 196.97,
    # Group IIB
    "Zn": 65.38,  "Cd": 112.41, "Hg": 200.59,
    # Group IIIA
    "Al": 26.98,  "Ga": 69.72,  "In": 114.82, "Tl": 204.38,
    # Group IVA
    "Si": 28.09,  "Ge": 72.63,  "Sn": 118.71, "Pb": 207.20,
    # Group VA
    "As": 74.92,  "Sb": 121.76, "Bi": 208.98,
    # Group VIA (chalcogens)
    "S":  32.06,  "Se": 78.96,  "Te": 127.60,
    # Transition metals (for doped / alloyed compounds)
    "Cr": 52.00,  "Mn": 54.94,  "Fe": 55.85,  "Co": 58.93,
    "Ni": 58.69,  "Ti": 47.87,
}


@dataclass
class PhononResult:
    """Output of the SCPH + SQS surrogate."""
    T: np.ndarray
    kappa_L: np.ndarray         # W/m/K
    kappa_L_min: np.ndarray     # minimum (Cahill-Pohl) κ_L, W/m/K
    gruneisen_eff: np.ndarray   # effective γ(T)
    mfp_spectrum: np.ndarray    # array shape (len(T), N_omega) phonon MFPs (nm)
    omega_grid: np.ndarray      # angular frequencies for MFP spectrum (THz)
    klemens_gamma: float        # disorder scattering parameter Γ
    kappa_L_uncertainty: np.ndarray
    source: str = "SCPH_surrogate"


def scph_kappa_L(
    material,
    T: np.ndarray,
    grain_size_nm: float = 1e6,  # effectively infinite → bulk
    gruneisen_delta: float = 0.0,
    disorder_factor: float = 1.0,
    ml_kappa_model=None,
) -> PhononResult:
    """
    Layer 3+4 surrogate: κ_L(T) from Slack model + SCPH Grüneisen
    correction + Klemens disorder scattering from composition.

    Parameters
    ----------
    material : Material
    T : array of temperatures (K)
    grain_size_nm : float
        Grain size d (nm).  Activates grain-boundary scattering correction
        for Layer 7 device model.  Default 1e6 nm ≈ single crystal.
    gruneisen_delta : float
        Perturbation to γ for UQ loop.
    disorder_factor : float
        Multiplicative factor on Klemens Γ.  Default 1.0.
    ml_kappa_model : MLSurrogate or None
        When provided, replaces the Slack formula with an ML-predicted
        κ_L(T).  All physics-based corrections (grain-boundary, Cahill-Pohl
        limit, MFP spectrum) are still applied on top of the ML prediction.
        Uncertainty from the GP posterior propagates into kappa_L_uncertainty.

    Returns
    -------
    PhononResult
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))

    V_per_atom = material.volume / material.n_atoms   # Å³/atom
    V_m3 = V_per_atom * 1e-30                         # m³/atom
    V_cm3 = V_per_atom * 1e-24                        # cm³/atom

    gamma_0 = material.gruneisen_parameter + gruneisen_delta

    # ----------------------------------------------------------------
    # SCPH Grüneisen correction: γ_eff(T)
    #   Near instability: γ increases toward T_c as phonon softens
    #   α_γ fitted so that κ_L(T_c) / κ_L(300K) ≈ 0.25 for SnSe-like
    # ----------------------------------------------------------------
    if material.is_near_instability:
        # Near a ferroelectric instability gamma increases sharply toward T_c
        T_c = 1.5 * material.debye_temperature
        alpha_gamma = 0.5
        gamma_eff = gamma_0 * (1.0 + alpha_gamma * np.maximum(T / T_c - 0.5, 0))
    else:
        # For ordinary anharmonic materials gamma is nearly T-independent
        # Small increase (~2% per Debye unit) from higher-order anharmonicity
        alpha_gamma = 0.02
        gamma_eff = gamma_0 * (1.0 + alpha_gamma * (T / material.debye_temperature - 1.0))
        gamma_eff = np.maximum(gamma_eff, gamma_0 * 0.9)

    # ----------------------------------------------------------------
    # Klemens disorder scattering parameter Γ from composition
    # ----------------------------------------------------------------
    gamma_klemens = _klemens_parameter(material.composition, disorder_factor)

    # ----------------------------------------------------------------
    # Slack formula
    # ----------------------------------------------------------------
    theta_D = material.debye_temperature
    M_avg = material.avg_atomic_mass   # amu

    # Slack formula (Morelli & Slack 2006 review):
    # κ_L = A * M_avg * θ_D³ * δ / (γ² * n^(2/3) * T)
    # where δ = (V_per_atom)^(1/3) in Angstroms, M_avg in amu, θ_D in K
    # A = 3.1e-6 (empirical; gives κ_L in W/m/K)
    V_A3_per_atom = material.volume / material.n_atoms  # Å³/atom
    delta_A = V_A3_per_atom**(1.0/3.0)                 # Å
    # Slack formula evaluated at each T with temperature-dependent gamma_eff
    alpha_T = 1.05 if not material.is_near_instability else 1.35
    # Full Slack formula: kL = A * M * theta^3 * delta / (gamma^2 * n^(2/3) * T)
    kappa_L_slack = (
        3.1e-6 * M_avg * theta_D**3 * delta_A
        / (gamma_eff**2 * material.n_atoms**(2.0/3.0) * T)
    )
    # kappa_L_ref at first temperature point (for disorder scaling)
    kappa_L_ref = float(kappa_L_slack[0])

    # ----------------------------------------------------------------
    # Minimum κ_L (Cahill-Pohl amorphous limit)
    #   κ_min = (k_B/2) * n^(2/3) * (v_T + v_L)
    # Estimate sound velocities from Debye:
    #   v_D = k_B * θ_D / (hbar * (6π²n)^(1/3))
    # ----------------------------------------------------------------
    hbar_SI = 1.0546e-34
    kB_SI = 1.3806e-23
    n_m3 = 1.0 / V_m3
    v_D = kB_SI * theta_D / (hbar_SI * (6 * np.pi**2 * n_m3)**(1.0/3.0))
    # Transverse and longitudinal: v_L ≈ 2v_T ≈ 1.4v_D
    kappa_min = 0.5 * kB_SI * n_m3**(2.0/3.0) * (1.2 * v_D + 0.6 * v_D)
    kappa_L_min = np.ones_like(T) * kappa_min  # W/m/K (T-independent)

    # ----------------------------------------------------------------
    # κ_L: ML model (when provided) or Slack + Klemens analytical
    # ----------------------------------------------------------------
    if ml_kappa_model is not None:
        # Use GP surrogate trained on literature κ_L data.
        # Feature vector is built at each temperature point.
        from ..ml.features import phonon_features as _phonon_feat
        X_ml = np.stack(
            [_phonon_feat(material, float(Ti)) for Ti in T], axis=0
        )
        ml_pred = ml_kappa_model.predict(X_ml)
        kappa_L = np.maximum(ml_pred.mean, 0.04)
        # ML uncertainty used instead of the fixed 30% analytical estimate
        kappa_L_uncertainty_base = ml_pred.std
    else:
        # Disorder scattering (Klemens/Callaway):
        # Matthiessen rule on relaxation times:
        #   1/τ_total = 1/τ_U + 1/τ_dis
        # Equivalent for κ_L when expressed as scattering strengths:
        #   kappa_L = kappa_U * kappa_dis / (kappa_U + kappa_dis)
        # kappa_dis ∝ T^{-0.5} (boundary/alloy scattering in intermediate regime)
        # fitted so that at theta_D: kappa_dis / kappa_U ~ 1/(2*Gamma)
        if gamma_klemens > 1e-6:
            kappa_L_dis = (kappa_L_slack * (T / theta_D)**0.5
                           / (2.0 * gamma_klemens * theta_D / 300.0))
            kappa_L = kappa_L_slack * kappa_L_dis / (kappa_L_slack + kappa_L_dis)
        else:
            kappa_L = kappa_L_slack

        kappa_L = np.maximum(kappa_L, 0.04 * np.ones_like(T))  # 0.04 W/m/K floor (min MFP ~ interatomic spacing)
        kappa_L_uncertainty_base = None  # set after grain-boundary correction below

    # ----------------------------------------------------------------
    # Grain-boundary correction (for device model):
    # κ_L_gb = κ_L * d / (d + Λ_dom)
    # where Λ_dom is the dominant phonon MFP at each T
    # Λ_dom ≈ v_D * τ_U, τ_U from Umklapp rate
    # ----------------------------------------------------------------
    tau_U = hbar_SI / (kB_SI * T * gamma_eff**2) * (M_avg * 1.66e-27) * v_D**2 / (
        6 * np.pi**2 * kB_SI * theta_D
    )
    mfp_dom_nm = v_D * tau_U * 1e9   # m → nm
    gb_factor = grain_size_nm / (grain_size_nm + mfp_dom_nm)
    kappa_L_gb = kappa_L * gb_factor

    # ----------------------------------------------------------------
    # Phonon MFP spectrum at each T (for Layer 7 grain-boundary model)
    # Ω_grid: 0.1 to 1.0 × ω_D in THz
    # ----------------------------------------------------------------
    omega_D_THz = kB * theta_D / (4.136e-3)  # eV→THz: divide by h_eV
    omega_grid = np.linspace(0.05, 1.0, 30) * omega_D_THz  # THz
    # MFP(ω) ∝ ω^(-2) from Umklapp (normalised to peak at ω_D/3)
    mfp_shape = (omega_D_THz / 3.0 / omega_grid)**2
    mfp_spectrum = np.outer(mfp_dom_nm, mfp_shape / mfp_shape.max())

    # ----------------------------------------------------------------
    # Uncertainty
    # ML path: GP posterior std (already in original scale after back-transform)
    # Analytical path: γ uncertainty → σ_κL/κL ≈ 30%
    # ----------------------------------------------------------------
    if kappa_L_uncertainty_base is not None:
        # ML: propagate GP std through grain-boundary correction
        kappa_L_uncertainty = kappa_L_uncertainty_base * gb_factor
    else:
        kappa_L_uncertainty = 0.30 * kappa_L_gb

    return PhononResult(
        T=T,
        kappa_L=kappa_L_gb,
        kappa_L_min=kappa_L_min,
        gruneisen_eff=gamma_eff,
        mfp_spectrum=mfp_spectrum,
        omega_grid=omega_grid,
        klemens_gamma=gamma_klemens,
        kappa_L_uncertainty=kappa_L_uncertainty,
    )


def _klemens_parameter(composition: dict, factor: float = 1.0) -> float:
    """
    Compute Klemens mass-fluctuation disorder scattering parameter Γ.

    Γ = Σ_i f_i (Δm_i / m_avg)²

    where f_i = fractional site occupancy of element i, and
    Δm_i = m_i - m_avg.
    """
    total = sum(composition.values())
    if total == 0:
        return 0.0
    fractions = {el: v / total for el, v in composition.items()}
    m_avg = sum(fractions[el] * ATOMIC_MASSES.get(el, 100.0)
                for el in fractions)
    gamma = sum(
        f * ((ATOMIC_MASSES.get(el, 100.0) - m_avg) / m_avg) ** 2
        for el, f in fractions.items()
    )
    return gamma * factor
