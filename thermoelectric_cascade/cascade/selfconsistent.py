"""
cascade.selfconsistent
======================
Layer 5 — self-consistent electron-phonon coupling loop.

The loop iterates until

  |ZT^(n) - ZT^(n-1)| / ZT^(n-1) < tol

converging the electronic self-energy (via the transport surrogates),
the phonon frequencies (via the SCPH surrogate), and their mutual coupling.

In the surrogate tier the coupling enters through two feedback channels:

Channel A — phonon → electron:
  The SCPH-renormalised phonon frequency shifts the Fan-Migdal self-energy
  in Layer 1, changing the band gap E_g(T).  The coupling is parameterised
  by the electron-phonon coupling constant λ:

    ΔE_g^{(n+1)} = ΔE_g^{(n)} + λ * (κ_L^{(n)} - κ_L^{(n-1)}) / κ_L_ref

  where λ = 0.03 eV for weakly anharmonic materials and 0.12 eV for
  near-instability materials (estimated from Hanus 2019 Fig. 5 data).

Channel B — electron → phonon:
  The carrier-density-dependent electronic screening reduces the
  effective Grüneisen parameter and hence raises κ_L:

    γ_screen^{(n+1)} = γ_0 * [1 - β * (n_e / n_ref)]

  where β = 0.08 and n_ref = 1e20 cm⁻³.  This is the acoustic-plasmon
  screening of phonon anharmonicity observed in heavily doped PbTe
  (Delaire et al., Nat. Mater. 2011, 10, 614).
"""

from __future__ import annotations

import numpy as np
from typing import Callable
import logging

logger = logging.getLogger(__name__)


def self_consistent_loop(
    material,
    T: np.ndarray,
    layer1_fn: Callable,
    layer2_fn: Callable,
    layer3_fn: Callable,
    n_carrier: float,
    tol: float = 0.01,
    max_iter: int = 30,
    verbose: bool = False,
    # UQ perturbation parameters
    xc_delta: float = 0.0,
    U_delta: float = 0.0,
    gruneisen_delta: float = 0.0,
    tau_imp_factor: float = 1.0,
    grain_size_nm: float = 1e6,
    disorder_factor: float = 1.0,
) -> dict:
    """
    Self-consistent loop over electronic and phonon self-energies.

    Parameters
    ----------
    material : Material
    T : temperature array (K)
    layer1_fn : callable(material, T, xc_delta, U_delta) → BandStructureResult
    layer2_fn : callable(material, band_result, n_carrier, tau_imp_factor) → TransportResult
    layer3_fn : callable(material, T, grain_size_nm, gruneisen_delta, disorder_factor) → PhononResult
    n_carrier : float, cm⁻³
    tol : float, convergence threshold on ZT
    max_iter : int
    verbose : bool
    xc_delta, U_delta, gruneisen_delta, tau_imp_factor, grain_size_nm,
    disorder_factor : UQ perturbation parameters passed to layer functions

    Returns
    -------
    dict with keys:
        'band'      : final BandStructureResult
        'transport' : final TransportResult
        'phonon'    : final PhononResult
        'ZT'        : np.ndarray, ZT(T)
        'n_iter'    : int, number of iterations to converge
        'converged' : bool
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))

    # Electron-phonon coupling constants (material-dependent)
    lambda_ep = 0.12 if material.is_near_instability else 0.03
    beta_screen = 0.08
    n_ref = 1e20  # cm⁻³

    # Initialise
    band = layer1_fn(material, T, xc_delta=xc_delta, U_delta=U_delta)
    phonon = layer3_fn(material, T,
                       grain_size_nm=grain_size_nm,
                       gruneisen_delta=gruneisen_delta,
                       disorder_factor=disorder_factor)
    transport = layer2_fn(material, band, n_carrier=n_carrier,
                          tau_imp_factor=tau_imp_factor)

    ZT_prev = _compute_ZT(transport, phonon, T)
    kappa_L_prev = phonon.kappa_L.copy()
    gamma_base = material.gruneisen_parameter + gruneisen_delta

    converged = False
    n_iter = 0

    for iteration in range(max_iter):
        n_iter = iteration + 1

        # ----- Channel A: phonon → electron -----
        # κ_L changed → adjust E_g through Fan-Migdal coupling
        kappa_L_ref = max(kappa_L_prev.mean(), 0.1)
        delta_kappa = (phonon.kappa_L - kappa_L_prev) / kappa_L_ref
        xc_delta_eff = xc_delta + lambda_ep * delta_kappa.mean()

        # ----- Channel B: electron → phonon -----
        # Carrier screening reduces γ
        screen = beta_screen * (n_carrier / n_ref)
        gamma_delta_eff = gruneisen_delta - gamma_base * screen * 0.1

        # Update all three layers
        band = layer1_fn(material, T,
                         xc_delta=xc_delta_eff, U_delta=U_delta)
        phonon_new = layer3_fn(material, T,
                               grain_size_nm=grain_size_nm,
                               gruneisen_delta=gamma_delta_eff,
                               disorder_factor=disorder_factor)
        transport = layer2_fn(material, band,
                              n_carrier=n_carrier,
                              tau_imp_factor=tau_imp_factor)

        ZT_new = _compute_ZT(transport, phonon_new, T)

        # Convergence check (mean over temperature grid)
        ZT_nonzero = np.where(np.abs(ZT_prev) > 1e-9, ZT_prev, 1e-9)
        delta_ZT = np.mean(np.abs(ZT_new - ZT_prev) / np.abs(ZT_nonzero))

        if verbose:
            logger.info(f"  iter {n_iter:3d}  ΔZT={delta_ZT:.4f}  "
                        f"ZT_peak={ZT_new.max():.3f}")

        kappa_L_prev = phonon_new.kappa_L.copy()
        ZT_prev = ZT_new.copy()
        phonon = phonon_new

        if delta_ZT < tol:
            converged = True
            break

    if not converged:
        logger.warning(
            f"Self-consistent loop did not converge in {max_iter} iterations "
            f"(final ΔZT={delta_ZT:.4f}).  Using last iterate."
        )

    return {
        "band": band,
        "transport": transport,
        "phonon": phonon,
        "ZT": ZT_prev,
        "n_iter": n_iter,
        "converged": converged,
    }


def _compute_ZT(transport, phonon, T: np.ndarray) -> np.ndarray:
    """ZT = S² σ T / (κ_e + κ_L)."""
    S_VK = transport.seebeck * 1e-6        # μV/K → V/K
    sigma_SI = transport.sigma * 100.0     # S/cm → S/m
    kappa_total = transport.kappa_e + phonon.kappa_L
    kappa_total = np.where(kappa_total > 1e-6, kappa_total, 1e-6)
    ZT = S_VK**2 * sigma_SI * T / kappa_total
    return np.maximum(ZT, 0.0)
