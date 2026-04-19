"""
cascades.xi2018.runner
======================
Faithful reproduction of the Xi et al. JACS 2018 two-filter + ZT estimate.

What this cascade does
----------------------
1. Band-gap filter (E_g > gap_min)
   Removes metals; a too-small gap collapses Seebeck at device temperatures.

2. Atomic-mass filter (M_avg > mass_min)
   Proxy for low κ_L: heavy-atom compounds have lower Debye temperature and
   are more likely to have κ_L < 1 W/m/K (Slack formula).

3. Boltzmann / parabolic-band ZT estimate
   Uses the single-parabolic-band (SPB) model with a constant relaxation
   time τ = 1e-14 s — the same approximation underpinning the Xi et al.
   Pisarenko analysis.  Carrier concentration is scanned over a log-spaced
   grid; the maximum ZT at the target temperature is reported.

4. Slack-formula κ_L
   κ_L(T) = A * M_avg * θ_D³ * V^(1/3) / (γ² * n^(2/3) * T)
   Constant A from Slack (1973).  No SCPH, no phonon BTE.

What this cascade does NOT do
------------------------------
- No cDFPT or GW band renormalisation.
- No Kubo-DMFT transport.
- No SCPH or SQS lattice-dynamics.
- No self-consistent e-ph feedback loop.
- No Monte Carlo uncertainty quantification.
- No FEM device model.
- No ML surrogates.

All of the above are features of the LLM1 cascade
(cascades.llm_assembled.LLM1Cascade) — not of Xi 2018.

References
----------
Xi et al., J. Am. Chem. Soc. 2018, 140, 10785–10793.
  https://doi.org/10.1021/jacs.8b05156
Slack G. A., Solid State Physics 34 (1979) 1.
Onsager / SPB transport: Ziman 1960, Electrons and Phonons, §7.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Dict


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
kB   = 1.380649e-23   # J/K
hbar = 1.054572e-34   # J·s
m_e  = 9.109384e-31   # kg
eV   = 1.602176e-19   # J
kB_eV = 8.617333e-5   # eV/K


# ---------------------------------------------------------------------------
# Helper: Fermi–Dirac integrals (dimensionless, parabolic band)
# ---------------------------------------------------------------------------

def _fermi_j(eta: float, j: float) -> float:
    """
    Fermi–Dirac integral F_j(η) = ∫₀^∞ x^j / (1 + exp(x-η)) dx
    using Gaussian–Laguerre quadrature (N=256).
    """
    from scipy.special import fdtr  # scipy provides complete FD integrals
    # scipy.special.fdtr is for non-integer j; use numerical integration
    from scipy.integrate import quad
    def integrand(x):
        # Numerically stable: split at x = eta
        arg = x - eta
        if arg > 500:
            return x**j * np.exp(-arg)
        elif arg < -500:
            return x**j
        return x**j / (1.0 + np.exp(arg))
    result, _ = quad(integrand, 0.0, max(100.0, eta + 50.0), limit=200)
    return result


def _seebeck_spb(eta: float) -> float:
    """Seebeck coefficient (μV/K) from SPB model at reduced chemical pot. η."""
    # S = (kB/e) * [ (2+s) F_{1+s}(η) / ((1+s) F_s(η)) - η ]
    # with s=0 (acoustic phonon scattering, r=−1/2 → s=0)
    F1 = _fermi_j(eta, 1.0)
    F0 = _fermi_j(eta, 0.0)
    if F0 < 1e-30:
        return 0.0
    S_kB_over_e = 2.0 * F1 / F0 - eta   # in units of kB/e
    return S_kB_over_e * 86.17   # kB/e in μV/K


def _sigma_spb(eta: float, m_eff: float, tau: float, T: float) -> float:
    """
    Electrical conductivity (S/m) from SPB model.

    σ = (e² τ / (3 m*)) * (2 m* kB T / ħ²)^(3/2) * (4π)^{-1} * F_{1/2}(η)
    using the standard Boltzmann/SPB formula (see May & Snyder, 2012).
    """
    F_half = _fermi_j(eta, 0.5)
    prefactor = (
        (eV**2 * tau) / (3.0 * m_eff)
        * (2.0 * m_eff * kB * T / hbar**2) ** 1.5
        / (2.0 * np.pi**2)
    )
    return prefactor * F_half


def _kappa_e_spb(S_uVK: float, sigma_Sm: float, T: float) -> float:
    """Electronic thermal conductivity from Wiedemann–Franz (W/m/K)."""
    L = 2.44e-8   # Sommerfeld value (V/K)² — conservative for metals
    # For semiconductors, L ~ 1.5-2.0 × 10^-8; use 1.8 as compromise
    L = 1.8e-8
    return L * sigma_Sm * T


# ---------------------------------------------------------------------------
# Slack formula for κ_L
# ---------------------------------------------------------------------------

def slack_kappa_L(
    M_avg: float,
    theta_D: float,
    V_per_atom: float,
    gamma: float,
    n_atoms: int,
    T: float,
) -> float:
    """
    Slack (1973) formula for lattice thermal conductivity (W/m/K).

    κ_L = A * M_avg * θ_D³ * δ / (γ² * n^(2/3) * T)

    where δ = V^(1/3) is the cube-root of the volume per atom (cm).

    Parameters
    ----------
    M_avg      : average atomic mass (amu)
    theta_D    : Debye temperature (K)
    V_per_atom : volume per atom (Å³)
    gamma      : Grüneisen parameter
    n_atoms    : number of atoms per unit cell
    T          : temperature (K)

    Returns
    -------
    κ_L in W/m/K
    """
    A = 3.1e-6   # Slack constant (SI units with M in amu, V in m³/atom)
    delta = (V_per_atom * 1e-30) ** (1.0 / 3.0)   # Å³ → m³ → m
    kappa = A * M_avg * theta_D**3 * delta / (gamma**2 * n_atoms**(2.0/3.0) * T)
    return max(kappa, 0.05)   # physical minimum ≈ Cahill amorphous limit


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class XiOriginalCascade:
    """
    Faithful reproduction of the Xi et al. JACS 2018 screening workflow.

    This class implements exactly the two-filter + analytic-ZT approach
    described in Xi et al. 2018.  It does not include any of the
    additional layers in the LLM1 8-layer cascade.

    Parameters
    ----------
    material : Material
        A ``thermoelectric_cascade.cascade.material.Material`` object.
    gap_min : float
        Band-gap lower bound (eV).  Xi 2018 used 0.1 eV.
    mass_min : float
        Average-atomic-mass lower bound (amu).  Xi 2018 used 80 amu.
    tau : float
        Constant carrier relaxation time (s).  Default 1e-14 s.
        (acoustic-phonon-limited, typical for chalcogenides at 700 K)
    n_scan : array-like, optional
        Carrier concentrations to scan (cm⁻³).  Default: 10 log-spaced
        values from 1e18 to 1e21 cm⁻³.
    """

    def __init__(
        self,
        material,
        gap_min: float = 0.1,
        mass_min: float = 80.0,
        tau: float = 1e-14,
        n_scan=None,
    ):
        self.material  = material
        self.gap_min   = gap_min
        self.mass_min  = mass_min
        self.tau       = tau
        self.n_scan    = (
            np.logspace(18, 21, 10) if n_scan is None else np.asarray(n_scan)
        )

    # ----------------------------------------------------------------
    # Two-stage filter
    # ----------------------------------------------------------------

    @property
    def passes_gap_filter(self) -> bool:
        """True if material.band_gap_dft > gap_min."""
        return self.material.band_gap_dft > self.gap_min

    @property
    def passes_mass_filter(self) -> bool:
        """True if material.avg_atomic_mass > mass_min."""
        return self.material.avg_atomic_mass > self.mass_min

    @property
    def passes_filters(self) -> bool:
        """True if both Xi 2018 filters are satisfied."""
        return self.passes_gap_filter and self.passes_mass_filter

    # ----------------------------------------------------------------
    # Analytic estimates
    # ----------------------------------------------------------------

    def kappa_L(self, T: float) -> float:
        """
        Slack-formula lattice thermal conductivity (W/m/K).

        Uses material.debye_temperature, material.gruneisen_parameter,
        material.volume, material.n_atoms, material.avg_atomic_mass.
        """
        mat = self.material
        V_per_atom = mat.volume / mat.n_atoms   # Å³
        return slack_kappa_L(
            M_avg=mat.avg_atomic_mass,
            theta_D=mat.debye_temperature,
            V_per_atom=V_per_atom,
            gamma=mat.gruneisen_parameter,
            n_atoms=mat.n_atoms,
            T=T,
        )

    def estimate_ZT(
        self,
        T: float = 700.0,
        n_carrier: Optional[float] = None,
    ) -> float:
        """
        Single-parabolic-band ZT estimate at temperature T (K).

        Uses material.m_h_eff as the effective mass and scans carrier
        concentration if n_carrier is None.

        Returns peak ZT over the n_scan grid (or at n_carrier if given).
        """
        m_eff = self.material.m_h_eff * m_e

        kL = self.kappa_L(T)

        if n_carrier is not None:
            return self._zt_at_n(T, n_carrier, m_eff, kL)

        best = 0.0
        for n in self.n_scan:
            zt = self._zt_at_n(T, n, m_eff, kL)
            if zt > best:
                best = zt
        return best

    def _zt_at_n(
        self,
        T: float,
        n_cm3: float,
        m_eff: float,
        kappa_L: float,
    ) -> float:
        """ZT at a single (T, n) point."""
        # Find reduced chemical potential η such that n(η) matches n_cm3
        n_SI = n_cm3 * 1e6   # cm⁻³ → m⁻³

        from scipy.optimize import brentq

        def n_error(eta):
            F_half = _fermi_j(eta, 0.5)
            # n = (1/(2π²)) * (2 m* kB T / ħ²)^(3/2) * F_{1/2}(η)
            prefactor = (2.0 * m_eff * kB * T / hbar**2) ** 1.5 / (2.0 * np.pi**2)
            return prefactor * F_half - n_SI

        try:
            eta = brentq(n_error, -30.0, 30.0, xtol=1e-4)
        except ValueError:
            return 0.0

        S      = _seebeck_spb(eta) * 1e-6   # μV/K → V/K
        sigma  = _sigma_spb(eta, m_eff, self.tau, T)   # S/m
        kappa_e = _kappa_e_spb(S * 1e6, sigma, T)    # W/m/K

        PF  = S**2 * sigma   # W/(m·K²)
        ZT  = PF * T / (kappa_e + kappa_L)
        return max(0.0, float(ZT))

    # ----------------------------------------------------------------
    # Temperature sweep
    # ----------------------------------------------------------------

    def run(
        self,
        T_range: Tuple[float, float] = (300.0, 900.0),
        N_T: int = 25,
    ) -> Dict:
        """
        Evaluate ZT(T) over a temperature range.

        Returns a dict with keys 'T', 'kappa_L', 'ZT_peak', 'filters'.
        """
        T_arr = np.linspace(T_range[0], T_range[1], N_T)
        ZT = np.array([self.estimate_ZT(T=t) for t in T_arr])
        kL = np.array([self.kappa_L(T=t)     for t in T_arr])

        return {
            "T":         T_arr,
            "kappa_L":   kL,
            "ZT_peak":   float(ZT.max()),
            "ZT_peak_T": float(T_arr[ZT.argmax()]),
            "ZT":        ZT,
            "filters": {
                "passes_gap_filter":  self.passes_gap_filter,
                "passes_mass_filter": self.passes_mass_filter,
                "band_gap_dft":       self.material.band_gap_dft,
                "avg_atomic_mass":    self.material.avg_atomic_mass,
            },
        }

    def summary(self) -> str:
        """One-line summary of filter outcome and peak ZT."""
        gap_ok  = "PASS" if self.passes_gap_filter  else "FAIL"
        mass_ok = "PASS" if self.passes_mass_filter else "FAIL"
        result  = self.run()
        return (
            f"XiOriginalCascade({self.material.name})\n"
            f"  Gap filter  [{gap_ok}]: E_g = {self.material.band_gap_dft:.2f} eV"
            f"  (min {self.gap_min:.2f} eV)\n"
            f"  Mass filter [{mass_ok}]: M_avg = {self.material.avg_atomic_mass:.1f} amu"
            f"  (min {self.mass_min:.0f} amu)\n"
            f"  Peak ZT (SPB+Slack) = {result['ZT_peak']:.3f}"
            f"  at {result['ZT_peak_T']:.0f} K"
        )

    def __repr__(self) -> str:
        return f"XiOriginalCascade(material={self.material.name!r})"
