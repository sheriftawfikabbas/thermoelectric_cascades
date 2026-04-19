"""
cascade.runner
==============
The top-level Cascade orchestrator.

Usage
-----
>>> from thermoelectric_cascade import Cascade, Material
>>> mat = Material.from_paper()
>>> cas = Cascade(mat)
>>> result = cas.run(T_range=(300, 900), N_T=25)
>>> print(result.summary())
>>> result.plot()

The Cascade class wires together all eight layers:

  Layer 1  cDFPT band renormalisation       surrogates.electronic.cdfpt_band_renormalisation
  Layer 2  Kubo-DMFT transport              surrogates.electronic.kubo_dmft_transport
  Layer 3  SCPH + SQS lattice dynamics      surrogates.phonon.scph_kappa_L
  Layer 4  (handled inside Layer 3)
  Layer 5  Self-consistent e-ph loop        cascade.selfconsistent.self_consistent_loop
  Layer 6  Monte Carlo UQ + Sobol           uq.montecarlo.monte_carlo_uq
  Layer 7  FEM device model                 device.fem.fem_device
  Layer 8  Gap-signal diagnostics           diagnostics.gap_signal.diagnose

Any layer can be replaced with a real-data interface:

>>> from thermoelectric_cascade.interfaces import DFPTBandInterface
>>> cas = Cascade(mat, layer1=DFPTBandInterface.from_vasprun("vasprun.xml"))
"""

from __future__ import annotations

import numpy as np
import logging
from typing import Optional, Callable, Dict, Tuple

from .material import Material
from .result import CascadeResult
from .selfconsistent import self_consistent_loop
from ..surrogates.electronic import cdfpt_band_renormalisation, kubo_dmft_transport
from ..surrogates.phonon import scph_kappa_L

logger = logging.getLogger(__name__)


class Cascade:
    """
    Orchestrator for the eight-layer advanced thermoelectric cascade.

    Parameters
    ----------
    material : Material
    layer1 : callable, optional
        Replacement for the cDFPT surrogate.  Must have signature:
          fn(material, T, xc_delta=0., U_delta=0.) → BandStructureResult
    layer2 : callable, optional
        Replacement for the Kubo-DMFT surrogate.
          fn(material, band_result, n_carrier, tau_imp_factor=1.) → TransportResult
    layer3 : callable, optional
        Replacement for the SCPH surrogate.
          fn(material, T, grain_size_nm, gruneisen_delta, disorder_factor) → PhononResult
    n_carrier : float, optional
        Carrier concentration (cm⁻³).  If None, uses material.carrier_conc_opt.
    grain_size_nm : float
        Grain size for device model (nm).  Default 1e6 ≈ single crystal.
    sc_tol : float
        Self-consistency convergence threshold on ZT.  Default 0.01 (1%).
    sc_max_iter : int
        Maximum outer iterations.  Default 30.
    use_ml : bool
        When True, wrap Layers 1 and 3 with GP-based ML surrogates trained
        on built-in literature datasets.  Layer 1 (band gap) and Layer 3
        (κ_L) are the two layers that would otherwise require an ab-initio
        calculation (cDFPT/GW and SCPH+phonon-BTE respectively).  Custom
        layer1 / layer3 callables take precedence over ML wrapping.
        Requires scikit-learn.  Default False.
    """

    def __init__(
        self,
        material: Material,
        layer1: Optional[Callable] = None,
        layer2: Optional[Callable] = None,
        layer3: Optional[Callable] = None,
        n_carrier: Optional[float] = None,
        grain_size_nm: float = 1e6,
        sc_tol: float = 0.01,
        sc_max_iter: int = 30,
        use_ml: bool = False,
    ):
        self.material = material
        self.layer2 = layer2 or kubo_dmft_transport
        self.n_carrier = n_carrier or material.carrier_conc_opt
        self.grain_size_nm = grain_size_nm
        self.sc_tol = sc_tol
        self.sc_max_iter = sc_max_iter

        # ── ML surrogate wrapping ──────────────────────────────────────────
        # Only Layers 1 and 3 need ML: they replace ab-initio cDFPT/GW
        # (band gap) and SCPH+phonon-BTE (κ_L).
        # A user-supplied layer1/layer3 always takes priority over ML.
        if use_ml and layer1 is None:
            from ..ml.layer_models import build_bandgap_model as _bgm
            _ml_band = _bgm()
            logger.info(
                f"Layer 1 Materials Project band-gap backend active ({_ml_band})"
            )
            def _ml_layer1(mat, T, **kw):
                return cdfpt_band_renormalisation(mat, T, ml_band_model=_ml_band, **kw)
            self.layer1 = _ml_layer1
        else:
            self.layer1 = layer1 or cdfpt_band_renormalisation

        if use_ml and layer3 is None:
            from ..ml.layer_models import build_kappa_L_model as _klm
            _ml_kappa = _klm()
            logger.info(
                f"Layer 3 ML κ_L model active ({_ml_kappa})"
            )
            def _ml_layer3(mat, T, **kw):
                return scph_kappa_L(mat, T, ml_kappa_model=_ml_kappa, **kw)
            self.layer3 = _ml_layer3
        else:
            self.layer3 = layer3 or scph_kappa_L

    # ----------------------------------------------------------------
    # Single-point evaluation (used by both run() and UQ MC loop)
    # ----------------------------------------------------------------

    def _single_run(
        self,
        T: np.ndarray,
        xc_delta: float = 0.0,
        U_delta: float = 0.0,
        gruneisen_delta: float = 0.0,
        tau_imp_factor: float = 1.0,
        disorder_factor: float = 1.0,
        grain_size_nm: Optional[float] = None,
        verbose: bool = False,
    ) -> dict:
        """Run the full cascade for one parameter realisation."""
        gs = grain_size_nm or self.grain_size_nm
        loop_result = self_consistent_loop(
            material=self.material,
            T=T,
            layer1_fn=self.layer1,
            layer2_fn=self.layer2,
            layer3_fn=self.layer3,
            n_carrier=self.n_carrier,
            tol=self.sc_tol,
            max_iter=self.sc_max_iter,
            verbose=verbose,
            xc_delta=xc_delta,
            U_delta=U_delta,
            gruneisen_delta=gruneisen_delta,
            tau_imp_factor=tau_imp_factor,
            grain_size_nm=gs,
            disorder_factor=disorder_factor,
        )
        return loop_result

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------

    def run(
        self,
        T_range: Tuple[float, float] = (300, 900),
        N_T: int = 25,
        run_uq: bool = True,
        N_mc: int = 64,
        mc_seed: int = 42,
        run_device: bool = True,
        T_hot: Optional[float] = None,
        T_cold: float = 300.0,
        verbose: bool = False,
    ) -> CascadeResult:
        """
        Execute the full cascade.

        Parameters
        ----------
        T_range : (T_min, T_max) in K
        N_T : number of temperature points
        run_uq : bool, whether to run Monte Carlo UQ (Layer 6)
        N_mc : number of MC samples
        mc_seed : int, random seed
        run_device : bool, whether to run FEM device model (Layer 7)
        T_hot : float, hot-side temperature for device model (K).
                Defaults to T_range[1].
        T_cold : float, cold-side temperature for device model (K).
        verbose : bool

        Returns
        -------
        CascadeResult
        """
        T = np.linspace(T_range[0], T_range[1], N_T)
        logger.info(f"Starting cascade for {self.material.name}")
        logger.info(f"T grid: {T[0]:.0f}–{T[-1]:.0f} K, {N_T} points")

        # ── Layers 1–5: nominal run ──
        if verbose:
            print(f"\nRunning layers 1–5 (self-consistent loop)...")
        loop = self._single_run(T, verbose=verbose)

        band = loop["band"]
        transport = loop["transport"]
        phonon = loop["phonon"]
        ZT_mean = loop["ZT"]
        kappa_total = transport.kappa_e + phonon.kappa_L

        # ── Layer 6: UQ ──
        ZT_ci_low = ZT_ci_high = ZT_samples = sobol = None
        if run_uq:
            if verbose:
                print(f"\nRunning Layer 6: Monte Carlo UQ ({N_mc} samples)...")
            from ..uq.montecarlo import monte_carlo_uq

            def _cascade_fn(mat, T_arr, **kw):
                r = self._single_run(T_arr, **kw)
                return r["ZT"]

            uq_result = monte_carlo_uq(
                cascade_fn=_cascade_fn,
                material=self.material,
                T=T,
                N_samples=N_mc,
                seed=mc_seed,
                verbose=verbose,
            )
            ZT_mean_uq = uq_result["ZT_mean"]
            # Use MC mean as the best estimate if it differs (it shouldn't much)
            ZT_mean = ZT_mean_uq
            ZT_ci_low = uq_result["ZT_ci_low"]
            ZT_ci_high = uq_result["ZT_ci_high"]
            ZT_samples = uq_result["ZT_samples"]
            sobol = uq_result["sobol"]

        # ── Assemble CascadeResult ──
        result = CascadeResult(
            material=self.material,
            T=T,
            band_gap=band.band_gap,
            Z_qp=band.Z_qp,
            seebeck_mean=transport.seebeck,
            sigma_mean=transport.sigma,
            kappa_e_mean=transport.kappa_e,
            power_factor=transport.power_factor,
            kappa_L_mean=phonon.kappa_L,
            kappa_total_mean=kappa_total,
            ZT_mean=ZT_mean,
            # Alternative FoM fields
            kappa_L_min=phonon.kappa_L_min,
            m_h_eff_mean=band.m_h_eff,
            n_carrier=self.n_carrier,
            ZT_ci_low=ZT_ci_low,
            ZT_ci_high=ZT_ci_high,
            ZT_samples=ZT_samples,
            sobol=sobol,
            n_sc_iter=loop["n_iter"],
            sc_converged=loop["converged"],
            run_params={
                "T_range": T_range, "N_T": N_T,
                "n_carrier": self.n_carrier,
                "grain_size_nm": self.grain_size_nm,
            },
        )

        # ── Layer 7: FEM device model ──
        if run_device:
            T_h = T_hot or float(T[-1])
            if verbose:
                print(f"\nRunning Layer 7: FEM device model "
                      f"(T_hot={T_h:.0f} K, T_cold={T_cold:.0f} K)...")
            try:
                from ..device.fem import fem_device
                device_r = fem_device(result, T_hot=T_h, T_cold=T_cold)
                result.run_params["device_result"] = device_r
                if verbose:
                    print(f"  η = {device_r.efficiency*100:.2f}%  "
                          f"ZT_device = {device_r.ZT_device:.3f}  "
                          f"ZT_bulk_avg = {device_r.ZT_bulk_avg:.3f}")
            except Exception as e:
                logger.warning(f"FEM device model failed: {e}")

        if verbose:
            print(result.summary())

        return result

    def scan_carrier_concentration(
        self,
        T_range: Tuple[float, float] = (300, 900),
        n_values: Optional[np.ndarray] = None,
        N_T: int = 20,
    ) -> Dict:
        """
        Optimise carrier concentration by scanning n over a log-spaced grid.

        Returns dict with 'n_values', 'ZT_peak', 'T_peak', 'n_opt'.
        """
        if n_values is None:
            n_values = np.logspace(18, 21, 12)

        T = np.linspace(T_range[0], T_range[1], N_T)
        ZT_peaks = np.zeros(len(n_values))
        T_peaks = np.zeros(len(n_values))

        original_n = self.n_carrier
        for i, n in enumerate(n_values):
            self.n_carrier = n
            loop = self._single_run(T)
            ZT_peaks[i] = loop["ZT"].max()
            T_peaks[i] = T[np.argmax(loop["ZT"])]

        self.n_carrier = original_n

        n_opt_idx = np.argmax(ZT_peaks)
        return {
            "n_values": n_values,
            "ZT_peak": ZT_peaks,
            "T_peak": T_peaks,
            "n_opt": n_values[n_opt_idx],
            "ZT_max": ZT_peaks[n_opt_idx],
        }
