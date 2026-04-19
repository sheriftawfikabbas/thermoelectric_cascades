"""
cascades.llm2_alternative.runner
==================================
LLM2 — alternative eight-layer thermoelectric screening cascade.

Design philosophy
-----------------
LLM2 was invented as a second LLM-generated cascade variant that uses the
*same* input materials and data provenance as LLM1 (Materials Project band
gaps for Layer 1 when ``use_ml=True``; the Xi 2018 VCC library otherwise)
but replaces every physics surrogate with an independent model:

  Layer 1 — O'Donnell–Chen Bose-Einstein band-gap renormalisation
             (replaces Fan-Migdal / cDFPT)
             E_g(T) = E_g(0) - S_BE <ħω> [coth(<ħω>/2kT) - 1]
             Key difference: no zero-point renormalisation; E_g → E_g(0)
             exactly at T = 0.

  Layer 2 — Acoustic-phonon Boltzmann transport (deformation-potential)
             (replaces Kubo-DMFT with Mahan-Sofo spectral function)
             τ(E, T) ∝ E^{-1/2} T^{-3/2}, scattering exponent r = -1/2
             Seebeck: S = (k_B/e) * [3 F_{1/2}(η)/F_{-1/2}(η) − η]
             No DMFT quasiparticle weight (Z_qp = 1 throughout).

  Layer 3 — Debye-Callaway κ_L integral
             (replaces GP surrogate trained on 28 literature points)
             Full Callaway BTE with Umklapp + Klemens disorder + grain-boundary.
             Parameter-free beyond θ_D, γ, composition.

  Layers 4–8 — identical to LLM1 (Klemens disorder, self-consistent e-ph
             loop, Monte Carlo UQ, 1-D FEM device, gap diagnostics).

Comparison with LLM1
---------------------
  Quantity           LLM1                      LLM2
  ────────────────── ─────────────────────────── ────────────────────────────
  Band-gap input     Materials Project (MP)       Materials Project (MP)
  Layer 1 model      Fan-Migdal (cDFPT)           O'Donnell-Chen (Bose-Einstein)
  Zero-point renorm  Yes (A_ep*(2n_B+1))          No (E_g → E_g(0) at T=0)
  Layer 2 model      Kubo-DMFT (Mahan-Sofo)       Acoustic-phonon BTE
  Scattering exp r   0 (const τ)                  -1/2 (acoustic phonon)
  DMFT Z_qp          Yes (Brinkman-Rice)          No (Z_qp = 1)
  Layer 3 model      GP surrogate (28 pts)        Debye-Callaway integral
  Layer 3 data       Fitted to literature         Parameter-free

Usage
-----
>>> from thermoelectric_cascade.cascades import LLM2Cascade
>>> from thermoelectric_cascade.data.vcc_library import build_vcc_library
>>> cascade = LLM2Cascade(build_vcc_library(), use_ml=False)
>>> result = cascade.run()
>>> print(result.summary())
>>> result.top(5)
"""

from __future__ import annotations

import logging
import numpy as np
from typing import Optional, Tuple

from ...screening.screener import VCCScreener

logger = logging.getLogger(__name__)


class LLM2Screener(VCCScreener):
    """
    Internal screening engine for the LLM2 cascade.

    Subclasses ``VCCScreener`` and overrides three methods:

    * ``_layer1``  — swaps Fan-Migdal for Bose-Einstein renormalisation.
    * ``_layer3``  — swaps Slack/GP surrogate for Callaway integral.
    * ``_quick_pf`` — uses acoustic-phonon BTE transport for Stage 3.
    * ``_full_cascade`` — passes ``layer2`` (acoustic-phonon BTE) to
                           ``Cascade`` (the base class only passes layer1/layer3).
    """

    # ----------------------------------------------------------------
    # Layer overrides
    # ----------------------------------------------------------------

    def _layer1(self, mat, T, **kwargs):
        """O'Donnell–Chen Bose-Einstein band-gap renormalisation."""
        from ...surrogates.electronic_bose_einstein import (
            bose_einstein_band_renormalisation,
        )
        if self.use_ml:
            return bose_einstein_band_renormalisation(
                mat, T, ml_band_model=self._ensure_ml_band_model(), **kwargs
            )
        return bose_einstein_band_renormalisation(mat, T, **kwargs)

    def _layer3(self, mat, T, **kwargs):
        """Debye-Callaway κ_L (no ML involved for LLM2)."""
        from ...surrogates.phonon_callaway import callaway_kappa_L
        return callaway_kappa_L(mat, T, **kwargs)

    def _quick_pf(self, mat, T_arr):
        """
        Stage 3 fast power-factor estimate using acoustic-phonon BTE transport.

        Runs Layers 1–2 (Bose-Einstein + acoustic-phonon BTE) at each
        carrier concentration and returns the maximum PF in μW/m·K².
        """
        from ...surrogates.electronic_bose_einstein import acoustic_phonon_transport

        best_pf = 0.0
        for n_c in self.n_scan_values:
            band      = self._layer1(mat, T_arr)
            transport = acoustic_phonon_transport(mat, band, n_carrier=n_c)
            pf = float(transport.power_factor[0])
            if pf > best_pf:
                best_pf = pf
        return best_pf

    def _full_cascade(self, mat) -> dict:
        """
        Stage 4: full Cascade run with layer2 override.

        Passes ``layer2=acoustic_phonon_transport`` to ``Cascade`` — the
        base-class ``_full_cascade`` only passes layer1 and layer3, so we
        must override here to wire up the LLM2 transport layer.
        """
        from ...cascade.runner import Cascade
        from ...surrogates.electronic_bose_einstein import acoustic_phonon_transport

        layer2_fn = acoustic_phonon_transport

        cascade_kwargs = {
            "sc_tol":  self.sc_tol,
            "layer1":  self._layer1,
            "layer2":  layer2_fn,
            "layer3":  self._layer3,
        }
        fast_cascade_kwargs = {
            "sc_tol":  0.05,
            "layer1":  self._layer1,
            "layer2":  layer2_fn,
            "layer3":  self._layer3,
        }

        if self.scan_n:
            cas_fast = Cascade(mat, **fast_cascade_kwargs)
            scan = cas_fast.scan_carrier_concentration(
                T_range=self.T_range,
                n_values=self.n_scan_values,
                N_T=self.N_T,
            )
            n_opt = float(scan["n_opt"])
        else:
            n_opt = mat.carrier_conc_opt

        cas    = Cascade(mat, n_carrier=n_opt, **cascade_kwargs)
        result = cas.run(
            T_range=self.T_range,
            N_T=self.N_T,
            run_uq=self.run_uq,
            N_mc=self.N_mc,
            run_device=False,
        )

        idx  = int(np.argmax(result.ZT_mean))
        i700 = int(np.argmin(np.abs(result.T - self.T_screen)))

        return {
            "ZT_peak":      float(result.ZT_mean[idx]),
            "ZT_peak_T":    float(result.T[idx]),
            "ZT_ci_low":    float(result.ZT_ci_low[idx])
                            if result.ZT_ci_low is not None else float("nan"),
            "ZT_ci_high":   float(result.ZT_ci_high[idx])
                            if result.ZT_ci_high is not None else float("nan"),
            "n_opt":        n_opt,
            "ZT_kmin_peak": float(result.ZT_kmin.max()),
            "ZT_eng":       float(result.ZT_eng),
            "mu_w_700K":    float(result.mu_w[i700]),
            "B_peak":       float(result.B.max()),
        }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

class LLM2Cascade:
    """
    LLM2 downstream multi-candidate thermoelectric screening workflow.

    Identical interface to ``LLM1Cascade``; uses the Bose-Einstein (Layer 1),
    acoustic-phonon BTE (Layer 2), and Callaway integral (Layer 3) surrogates
    throughout all screening stages.

    Parameters
    ----------
    materials : Material or sequence of Material, optional
    material_factory : callable, optional
    gap_min, mass_min, pf_top_n, T_screen, T_range, N_T, run_uq, N_mc,
    scan_n, n_scan_values, sc_tol :
        Forwarded to the internal ``LLM2Screener``.
    use_ml : bool
        If True (default), the Materials Project Layer 1 backend is active
        (same input data source as LLM1).  Set False for the fully
        analytical downstream path.

    Methods
    -------
    run(**kwargs) → ScreeningReport
    screen(**kwargs) → ScreeningReport  (alias)
    """

    def __init__(
        self,
        materials=None,
        material_factory=None,
        gap_min: float = 0.1,
        mass_min: float = 80.0,
        pf_top_n: int = 10,
        T_screen: float = 700.0,
        T_range: Tuple[float, float] = (300, 900),
        N_T: int = 25,
        run_uq: bool = True,
        N_mc: int = 64,
        scan_n: bool = True,
        n_scan_values=None,
        sc_tol: float = 0.03,
        use_ml: bool = True,
    ):
        if materials is not None and not isinstance(materials, (list, tuple)):
            materials = [materials]

        self.materials = materials
        self._screener = LLM2Screener(
            materials=materials,
            gap_min=gap_min,
            mass_min=mass_min,
            pf_top_n=pf_top_n,
            T_screen=T_screen,
            T_range=T_range,
            N_T=N_T,
            run_uq=run_uq,
            N_mc=N_mc,
            scan_n=scan_n,
            n_scan_values=n_scan_values,
            sc_tol=sc_tol,
            use_ml=use_ml,
            material_factory=material_factory,
        )

        if use_ml:
            logger.info(
                "LLM2Cascade: Bose-Einstein Layer 1 uses the Materials Project "
                "band-gap backend (same input source as LLM1)."
            )
        else:
            logger.info(
                "LLM2Cascade: fully analytical path — "
                "Bose-Einstein + acoustic-phonon BTE + Callaway integral."
            )

    def run(
        self,
        gap_min: Optional[float] = None,
        mass_min: Optional[float] = None,
        pf_top_n: Optional[int] = None,
        T_screen: Optional[float] = None,
        T_range: Optional[Tuple[float, float]] = None,
        N_T: Optional[int] = None,
        run_uq: Optional[bool] = None,
        N_mc: Optional[int] = None,
        scan_n: Optional[bool] = None,
        n_scan_values=None,
        sc_tol: Optional[float] = None,
        verbose: bool = False,
    ):
        """
        Execute the downstream screening workflow across all candidates.

        Returns
        -------
        ScreeningReport
        """
        overrides = {
            "gap_min":  gap_min,
            "mass_min": mass_min,
            "pf_top_n": pf_top_n,
            "T_screen": T_screen,
            "T_range":  T_range,
            "N_T":      N_T,
            "run_uq":   run_uq,
            "N_mc":     N_mc,
            "scan_n":   scan_n,
            "sc_tol":   sc_tol,
        }
        for key, value in overrides.items():
            if value is not None:
                setattr(self._screener, key, value)
        if n_scan_values is not None:
            self._screener.n_scan_values = np.asarray(n_scan_values, dtype=float)
        return self._screener.screen(verbose=verbose)

    def screen(self, **kwargs):
        """Alias for run()."""
        return self.run(**kwargs)

    def __repr__(self) -> str:
        n_materials = (
            len(self.materials)
            if isinstance(self.materials, list)
            else ("factory" if self.materials is None else 1)
        )
        return (
            f"LLM2Cascade(materials={n_materials!r}, "
            f"use_ml={self._screener.use_ml})"
        )
