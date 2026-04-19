"""
screening.screener
==================
Four-stage HTP screening pipeline for vacancy-containing chalcogenides.

Mirrors the workflow in Xi et al., J. Am. Chem. Soc. 2018, 140, 10785:

  Stage 1 — Band gap filter
              Keep compounds with E_g(DFT) > gap_min (default 0.1 eV).
              Removes metals and topological semimetals, which cannot sustain
              a Seebeck coefficient at device temperatures.

  Stage 2 — Average atomic mass filter
              Keep compounds with M_avg > mass_min (default 80 amu).
              Heavy atoms lower the Debye temperature and suppress κ_L
              via the Slack formula — a fast proxy for thermal conductivity.

  Stage 3 — Power-factor pre-screening (Layers 1–2 only)
              Run the cDFPT band surrogate + Kubo-DMFT transport at the
              screening temperature for each candidate.  Scan carrier
              concentration to find the optimum PF at that temperature.
              Keep the top-N compounds for the expensive Stage 4.

  Stage 4 — Full cascade (Layers 1–7 + Monte Carlo UQ)
              Run the complete self-consistent cascade with carrier scan,
              rank by peak ZT.

Usage
-----
>>> from thermoelectric_cascade import VCCScreener
>>> from thermoelectric_cascade.data.vcc_library import build_vcc_library
>>> screener = VCCScreener(build_vcc_library())
>>> report = screener.screen()
>>> print(report.summary())
>>> top5 = report.top(5)
"""

from __future__ import annotations

import copy
import csv
import os
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from ..cascade.material import Material
from ..cascade.runner import Cascade
from ..surrogates.electronic import cdfpt_band_renormalisation, kubo_dmft_transport
from ..surrogates.phonon import scph_kappa_L
from ..data.vcc_library import build_vcc_library
from ..data.materials_project_candidates import build_mp_diamondlike_library


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class MaterialScreenResult:
    """Screening outcome for a single material."""
    material: Material

    # Filter flags
    passed_gap_filter: bool = False
    passed_mass_filter: bool = False

    # Stage 3 result
    pf_700K: float = float("nan")        # μW/m·K² at screening T; NaN if filtered

    # Stage 4 standard FoM
    ZT_peak: float = float("nan")        # peak ZT from full cascade
    ZT_peak_T: float = float("nan")      # temperature at ZT peak (K)
    ZT_ci_low: float = float("nan")      # 90 % credible interval lower bound
    ZT_ci_high: float = float("nan")     # 90 % credible interval upper bound
    n_carrier_opt: float = float("nan")  # optimal carrier concentration (cm⁻³)

    # Stage 4 alternative FoMs
    ZT_kmin_peak: float = float("nan")   # ZT upper bound using κ_L_min
    ZT_eng: float = float("nan")         # engineering ZT (integrated, scalar)
    mu_w_700K: float = float("nan")      # weighted mobility at 700 K (cm²/V/s)
    B_peak: float = float("nan")         # peak quality factor PF·T/κ_L

    # Highest pipeline stage reached (1–4)
    stage_reached: int = 1

    def __repr__(self) -> str:  # pragma: no cover
        zt = f"{self.ZT_peak:.3f}" if not np.isnan(self.ZT_peak) else "n/a"
        return f"MaterialScreenResult({self.material.name}, ZT_peak={zt})"


@dataclass
class ScreeningReport:
    """Full screening report for a material library."""
    results: List[MaterialScreenResult]
    gap_min: float
    mass_min: float
    pf_top_n: int
    T_screen: float

    # ----------------------------------------------------------------
    # Convenience accessors
    # ----------------------------------------------------------------

    def all_passed(self) -> List[MaterialScreenResult]:
        """Materials that completed Stage 4."""
        return [r for r in self.results if r.stage_reached == 4]

    def top(self, n: int = 5) -> List[MaterialScreenResult]:
        """Top-n materials ranked by peak ZT (highest first)."""
        ranked = sorted(
            [r for r in self.all_passed() if not np.isnan(r.ZT_peak)],
            key=lambda r: r.ZT_peak,
            reverse=True,
        )
        return ranked[:n]

    # ----------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------

    def summary(self) -> str:
        """Human-readable screening summary table."""
        n_total = len(self.results)
        n_gap   = sum(1 for r in self.results if r.passed_gap_filter)
        n_mass  = sum(1 for r in self.results
                      if r.passed_gap_filter and r.passed_mass_filter)
        n_full  = len(self.all_passed())

        lines = [
            "=" * 92,
            "  VCC Screening Report  (Xi et al. JACS 2018 workflow)",
            "=" * 92,
            f"  Candidates           : {n_total}",
            f"  Stage 1  E_g > {self.gap_min:.2f} eV : {n_gap} passed",
            f"  Stage 2  M_avg > {self.mass_min:.0f} amu : {n_mass} passed",
            f"  Stage 3  PF top-{self.pf_top_n:<2}        : {self.pf_top_n} → full cascade",
            f"  Stage 4  Full cascade   : {n_full} completed",
            "",
            f"  {'Rank':<5} {'Material':<24} {'ZT_peak':<9} {'ZT_eng':<9}"
            f" {'ZT_kmin':<9} {'B_peak':<8} {'μ_w(700K)':<11}"
            f" {'PF@{:.0f}K'.format(self.T_screen):<9}",
            "  " + "-" * 88,
        ]

        for rank, r in enumerate(self.top(min(len(self.all_passed()), 15)), 1):
            def _f(v, fmt=".3f"):
                return format(v, fmt) if not np.isnan(v) else "  n/a  "
            lines.append(
                f"  {rank:<5} {r.material.name:<24} "
                f"{_f(r.ZT_peak):<9} {_f(r.ZT_eng):<9}"
                f" {_f(r.ZT_kmin_peak):<9} {_f(r.B_peak):<8}"
                f" {_f(r.mu_w_700K, '.2f'):<11} {_f(r.pf_700K, '.2f'):<9}"
            )

        lines += [
            "  " + "-" * 88,
            "  ZT_peak : standard peak ZT at optimal carrier concentration",
            "  ZT_eng  : engineering ZT (∫S dT)²/(∫ρ dT·∫κ dT)  — closer to device output",
            "  ZT_kmin : upper bound on ZT using Cahill-Pohl κ_L_min",
            "  B       : quality factor PF·T/κ_L  (ZT_lattice)",
            "  μ_w     : weighted carrier mobility (cm²/V/s)  — κ-independent",
            "  CI = 90% credible interval from Monte Carlo UQ.",
            "=" * 92,
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Return results as a plain dict of lists (pandas-compatible)."""
        keys = [
            "name", "formula", "band_gap_dft", "avg_atomic_mass",
            "passed_gap", "passed_mass", "pf_700K",
            "ZT_peak", "ZT_peak_T", "ZT_ci_low", "ZT_ci_high",
            "ZT_kmin_peak", "ZT_eng", "mu_w_700K", "B_peak",
            "n_carrier_opt", "stage_reached",
        ]
        rows = {k: [] for k in keys}
        for r in self.results:
            m = r.material
            rows["name"].append(m.name)
            rows["formula"].append(m.formula)
            rows["band_gap_dft"].append(m.band_gap_dft)
            rows["avg_atomic_mass"].append(m.avg_atomic_mass)
            rows["passed_gap"].append(r.passed_gap_filter)
            rows["passed_mass"].append(r.passed_mass_filter)
            rows["pf_700K"].append(r.pf_700K)
            rows["ZT_peak"].append(r.ZT_peak)
            rows["ZT_peak_T"].append(r.ZT_peak_T)
            rows["ZT_ci_low"].append(r.ZT_ci_low)
            rows["ZT_ci_high"].append(r.ZT_ci_high)
            rows["ZT_kmin_peak"].append(r.ZT_kmin_peak)
            rows["ZT_eng"].append(r.ZT_eng)
            rows["mu_w_700K"].append(r.mu_w_700K)
            rows["B_peak"].append(r.B_peak)
            rows["n_carrier_opt"].append(r.n_carrier_opt)
            rows["stage_reached"].append(r.stage_reached)
        return rows

    def to_csv(self, path) -> Path:
        """Write the report to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.to_dict()
        fieldnames = list(rows.keys())
        n_rows = len(rows[fieldnames[0]]) if fieldnames else 0

        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for i in range(n_rows):
                writer.writerow({k: rows[k][i] for k in fieldnames})

        return path


# ---------------------------------------------------------------------------
# Main screener class
# ---------------------------------------------------------------------------

class VCCScreener:
    """
    High-throughput screening pipeline for VCC thermoelectrics following
    the Xi et al. JACS 2018 workflow.

    Parameters
    ----------
    materials : list of Material, optional
        Candidate library. If omitted, the built-in Xi et al. VCC library
        is used unless ``MP_API_KEY`` is set, in which case the default
        source becomes a fresh Materials Project-derived diamond-like
        chalcogenide pool. A fresh copy of the original library is rebuilt
        at the start of every ``screen()`` call so the pipeline always
        restarts from Stage 1 rather than continuing from a narrowed
        in-memory set.
    material_factory : callable, optional
        Zero-argument callable returning a candidate library. When provided,
        ``screen()`` will call it on every run and start from that fresh
        library, mirroring a full restart of the filtering pipeline.
    gap_min : float
        Band gap lower bound (eV).  Default 0.1 eV (paper criterion).
    mass_min : float
        Average atomic mass lower bound (amu).  Default 80 amu.
    pf_top_n : int
        Number of top-PF compounds forwarded to Stage 4.  Default 10.
    T_screen : float
        Temperature for Stage 3 PF ranking (K).  Default 700 K.
    T_range : (float, float)
        Temperature range for full cascade (K).  Default (300, 900).
    N_T : int
        Temperature grid points in full cascade.  Default 20.
    run_uq : bool
        Whether to run Monte Carlo UQ in Stage 4.  Default True.
    N_mc : int
        MC samples per material in Stage 4.  Default 32.
    scan_n : bool
        Scan carrier concentration in Stages 3 and 4.  Default True.
    n_scan_values : array-like, optional
        Carrier concentrations to scan (cm⁻³).
        Default: 10 log-spaced values from 1e18 to 1e21.
    sc_tol : float
        Self-consistency tolerance passed to Cascade.  Default 0.03.
    use_ml : bool
        If True, use the Layer 1 Materials Project backend and Layer 3
        κ_L GP surrogate in the downstream cascade. Default False.
    """

    def __init__(
        self,
        materials: Optional[List[Material]] = None,
        gap_min: float = 0.1,
        mass_min: float = 80.0,
        pf_top_n: int = 10,
        T_screen: float = 700.0,
        T_range: tuple = (300.0, 900.0),
        N_T: int = 20,
        run_uq: bool = True,
        N_mc: int = 32,
        scan_n: bool = True,
        n_scan_values=None,
        sc_tol: float = 0.03,
        use_ml: bool = False,
        material_factory: Optional[Callable[[], List[Material]]] = None,
    ):
        if materials is None and material_factory is None:
            material_factory = (
                build_mp_diamondlike_library
                if os.getenv("MP_API_KEY")
                else build_vcc_library
            )

        self._material_factory = material_factory
        self._material_seed = (
            None if material_factory is not None else copy.deepcopy(list(materials))
        )
        self.materials = self._fresh_materials()
        self.gap_min      = gap_min
        self.mass_min     = mass_min
        self.pf_top_n     = pf_top_n
        self.T_screen     = T_screen
        self.T_range      = T_range
        self.N_T          = N_T
        self.run_uq       = run_uq
        self.N_mc         = N_mc
        self.scan_n       = scan_n
        self.n_scan_values = (
            np.logspace(18, 21, 10)
            if n_scan_values is None
            else np.asarray(n_scan_values, dtype=float)
        )
        self.sc_tol = sc_tol
        self.use_ml = use_ml
        self._ml_band_model = None
        self._ml_kappa_model = None

    def _fresh_materials(self) -> List[Material]:
        """
        Rebuild the candidate library for a new screening run.

        This prevents later-stage subsets or mutated Material objects from
        becoming the implicit starting point of the next run.
        """
        if self._material_factory is not None:
            return list(self._material_factory())
        return copy.deepcopy(self._material_seed)

    # ----------------------------------------------------------------
    # Public entry point
    # ----------------------------------------------------------------

    def screen(self, verbose: bool = True) -> ScreeningReport:
        """
        Execute the full four-stage screening pipeline.

        Parameters
        ----------
        verbose : bool
            Print per-stage progress and per-material ZT results.

        Returns
        -------
        ScreeningReport
        """
        # Always restart from a fresh candidate library, mirroring the
        # paper's top-down filtering workflow.
        self.materials = self._fresh_materials()
        results: List[MaterialScreenResult] = []

        # ── Stage 1: Band gap filter ──────────────────────────────────────
        if verbose:
            print(f"\n{'='*60}")
            print(f"  Stage 1 — Band gap filter  (E_g > {self.gap_min} eV)")
            print(f"{'='*60}")

        stage1_pass = []
        for mat in self.materials:
            passed = mat.band_gap_dft > self.gap_min
            r = MaterialScreenResult(
                material=mat,
                passed_gap_filter=passed,
                stage_reached=1,
            )
            results.append(r)
            if passed:
                stage1_pass.append((mat, r))
            elif verbose:
                print(f"  FILTERED  {mat.name:<22}  E_g={mat.band_gap_dft:.2f} eV")

        if verbose:
            print(f"  → {len(stage1_pass)}/{len(self.materials)} passed\n")

        # ── Stage 2: Average atomic mass filter ──────────────────────────
        if verbose:
            print(f"{'='*60}")
            print(f"  Stage 2 — Mass filter  (M_avg > {self.mass_min} amu)")
            print(f"{'='*60}")

        stage2_pass = []
        for mat, r in stage1_pass:
            passed = mat.avg_atomic_mass > self.mass_min
            r.passed_mass_filter = passed
            if passed:
                stage2_pass.append((mat, r))
            elif verbose:
                print(f"  FILTERED  {mat.name:<22}  M_avg={mat.avg_atomic_mass:.1f} amu")

        if verbose:
            print(f"  → {len(stage2_pass)}/{len(stage1_pass)} passed\n")

        # ── Stage 3: Power-factor pre-screening ──────────────────────────
        if verbose:
            print(f"{'='*60}")
            print(f"  Stage 3 — PF pre-screen at {self.T_screen:.0f} K"
                  f"  (top {self.pf_top_n} → Stage 4)")
            print(f"{'='*60}")

        T_arr = np.array([self.T_screen])
        pf_scored = []
        for mat, r in stage2_pass:
            try:
                pf = self._quick_pf(mat, T_arr)
            except Exception as exc:
                pf = 0.0
                if verbose:
                    print(f"  WARNING  {mat.name}: PF failed ({exc})")
            r.pf_700K = float(pf)
            pf_scored.append((mat, r, pf))

        # Rank by PF, take top-N
        pf_scored.sort(key=lambda x: x[2], reverse=True)
        stage3_pass = pf_scored[: self.pf_top_n]

        if verbose:
            for rank, (mat, r, pf) in enumerate(pf_scored, 1):
                sel = "→ Stage 4" if rank <= self.pf_top_n else "  dropped"
                print(f"  {rank:>2}. {mat.name:<24}  PF={pf:.2f} μW/cm·K²  {sel}")
            print(f"  → {len(stage3_pass)} compounds sent to full cascade\n")

        # ── Stage 4: Full cascade + UQ ────────────────────────────────────
        if verbose:
            print(f"{'='*60}")
            print(f"  Stage 4 — Full cascade  "
                  f"(T={self.T_range[0]:.0f}–{self.T_range[1]:.0f} K,"
                  f" UQ={self.run_uq})")
            print(f"{'='*60}")

        for mat, r, _ in stage3_pass:
            r.stage_reached = 4
            try:
                foms = self._full_cascade(mat)
                r.ZT_peak       = float(foms["ZT_peak"])
                r.ZT_peak_T     = float(foms["ZT_peak_T"])
                r.ZT_ci_low     = float(foms["ZT_ci_low"])
                r.ZT_ci_high    = float(foms["ZT_ci_high"])
                r.n_carrier_opt = float(foms["n_opt"])
                r.ZT_kmin_peak  = float(foms["ZT_kmin_peak"])
                r.ZT_eng        = float(foms["ZT_eng"])
                r.mu_w_700K     = float(foms["mu_w_700K"])
                r.B_peak        = float(foms["B_peak"])
            except Exception as exc:
                r.ZT_peak = float("nan")
                if verbose:
                    print(f"  ERROR  {mat.name}: {exc}")

            if verbose:
                zt_s = f"{r.ZT_peak:.3f}" if not np.isnan(r.ZT_peak) else "FAILED"
                eng_s = (f"  ZT_eng={r.ZT_eng:.3f}"
                         if not np.isnan(r.ZT_eng) else "")
                print(f"  {mat.name:<24}  ZT_peak={zt_s}{eng_s}")

        report = ScreeningReport(
            results=results,
            gap_min=self.gap_min,
            mass_min=self.mass_min,
            pf_top_n=self.pf_top_n,
            T_screen=self.T_screen,
        )

        if verbose:
            print()
            print(report.summary())

        return report

    # ----------------------------------------------------------------
    # Internal helpers
    # ----------------------------------------------------------------

    def _ensure_ml_band_model(self):
        if self._ml_band_model is None:
            from ..ml.layer_models import build_bandgap_model
            self._ml_band_model = build_bandgap_model()
        return self._ml_band_model

    def _ensure_ml_kappa_model(self):
        if self._ml_kappa_model is None:
            from ..ml.layer_models import build_kappa_L_model
            self._ml_kappa_model = build_kappa_L_model()
        return self._ml_kappa_model

    def _layer1(self, mat: Material, T: np.ndarray, **kwargs):
        if not self.use_ml:
            return cdfpt_band_renormalisation(mat, T, **kwargs)
        return cdfpt_band_renormalisation(
            mat,
            T,
            ml_band_model=self._ensure_ml_band_model(),
            **kwargs,
        )

    def _layer3(self, mat: Material, T: np.ndarray, **kwargs):
        if not self.use_ml:
            return scph_kappa_L(mat, T, **kwargs)
        return scph_kappa_L(
            mat,
            T,
            ml_kappa_model=self._ensure_ml_kappa_model(),
            **kwargs,
        )

    def _quick_pf(self, mat: Material, T_arr: np.ndarray) -> float:
        """
        Stage 3 fast power-factor estimate.

        Runs Layers 1–2 only (no self-consistency) at a range of carrier
        concentrations and returns the maximum PF in μW/cm·K².
        """
        best_pf = 0.0
        for n_c in self.n_scan_values:
            band      = self._layer1(mat, T_arr)
            transport = kubo_dmft_transport(mat, band, n_carrier=n_c)
            pf = float(transport.power_factor[0])
            if pf > best_pf:
                best_pf = pf
        return best_pf

    def _full_cascade(self, mat: Material) -> dict:
        """
        Stage 4: full cascade with optional carrier-concentration scan.

        Returns a dict with standard and alternative FoM values.
        """
        cascade_kwargs = {"sc_tol": self.sc_tol}
        fast_cascade_kwargs = {"sc_tol": 0.05}
        if self.use_ml:
            cascade_kwargs.update(layer1=self._layer1, layer3=self._layer3)
            fast_cascade_kwargs.update(layer1=self._layer1, layer3=self._layer3)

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

        # Full run with UQ at optimal carrier concentration
        cas = Cascade(mat, n_carrier=n_opt, **cascade_kwargs)
        result = cas.run(
            T_range=self.T_range,
            N_T=self.N_T,
            run_uq=self.run_uq,
            N_mc=self.N_mc,
            run_device=False,
        )

        idx     = int(np.argmax(result.ZT_mean))
        i700    = int(np.argmin(np.abs(result.T - self.T_screen)))

        return {
            "ZT_peak":      float(result.ZT_mean[idx]),
            "ZT_peak_T":    float(result.T[idx]),
            "ZT_ci_low":    float(result.ZT_ci_low[idx])
                            if result.ZT_ci_low is not None else float("nan"),
            "ZT_ci_high":   float(result.ZT_ci_high[idx])
                            if result.ZT_ci_high is not None else float("nan"),
            "n_opt":        n_opt,
            # Alternative FoMs
            "ZT_kmin_peak": float(result.ZT_kmin.max()),
            "ZT_eng":       float(result.ZT_eng),
            "mu_w_700K":    float(result.mu_w[i700]),
            "B_peak":       float(result.B.max()),
        }
