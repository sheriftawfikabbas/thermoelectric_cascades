"""
diagnostics.gap_signal
======================
Layer 8 — gap signal interpreter and discriminating experiment recommender.

See module docstring in diagnostics/__init__.py for full documentation.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass, field


@dataclass
class DiagnosticReport:
    ZT_pred_peak: float
    ZT_exp_peak: Optional[float]
    ZT_relative_error: Optional[float]
    seebeck_relative_error: Optional[float]
    sigma_relative_error: Optional[float]
    kappa_relative_error: Optional[float]
    primary_diagnosis: str
    primary_recommendation: str
    secondary_diagnoses: list = field(default_factory=list)
    sobol_dominant: Optional[str] = None
    experiment_priority: list = field(default_factory=list)
    action_items: list = field(default_factory=list)


_LARGE = 0.25
_HUGE  = 0.60


def diagnose(cascade_result, device_result=None, sobol_result=None,
             verbose=True) -> DiagnosticReport:
    """Apply gap-signal diagnostic table to cascade output."""
    mat = cascade_result.material

    ZT_pred = float(np.max(cascade_result.ZT_mean))
    ZT_exp  = mat.ZT_exp
    ZT_rerr = ((ZT_pred - ZT_exp) / ZT_exp) if ZT_exp else None

    T_ref = 700.0
    idx = int(np.argmin(np.abs(cascade_result.T - T_ref)))
    S_pred     = float(cascade_result.seebeck_mean[idx])
    sigma_pred = float(cascade_result.sigma_mean[idx])
    kappa_pred = float(cascade_result.kappa_total_mean[idx])

    S_rerr     = ((S_pred - mat.seebeck_exp) / mat.seebeck_exp
                  if mat.seebeck_exp else None)
    sigma_rerr = ((sigma_pred - mat.sigma_exp) / mat.sigma_exp
                  if mat.sigma_exp else None)
    kappa_rerr = ((kappa_pred - mat.kappa_total_exp) / mat.kappa_total_exp
                  if mat.kappa_total_exp else None)

    diagnoses, experiments, actions = [], [], []
    primary = "No experimental data available for validation."
    recommendation = "Run discriminating experiments (see Layer 8 of cascade)."

    if ZT_rerr is not None:
        if ZT_rerr > _LARGE:
            primary = (f"ZT_pred ({ZT_pred:.2f}) >> ZT_exp ({ZT_exp:.2f}); "
                       f"error +{ZT_rerr*100:.0f}%.")
            recommendation = (
                "Grain-boundary thermal resistance R_bd is the likely dominant term. "
                "Measure R_bd by TDTR on the sintered pellet and set G_bd in the "
                "FEM device model (Layer 7).")
            experiments.append("TDTR measurement of grain-boundary conductance G_bd")
            actions.append("Measure G_bd by TDTR; device.fem(G_bd=<value>)")
        elif ZT_rerr < -_LARGE:
            primary = (f"ZT_pred ({ZT_pred:.2f}) << ZT_exp ({ZT_exp:.2f}); "
                       f"error {ZT_rerr*100:.0f}%.")
            recommendation = (
                "Polaronic transport enhancement not captured. "
                "Add Holstein coupling to DMFT (Layer 2).")
            experiments.append("ARPES: check for polaronic satellite bands")
            actions.append("Introduce Holstein-Hubbard coupling term in DMFT")

    if sigma_rerr is not None and S_rerr is not None:
        if abs(sigma_rerr) > _LARGE and abs(S_rerr) < 0.15:
            diagnoses.append(
                f"σ error {sigma_rerr*100:+.0f}% but S error {S_rerr*100:+.0f}% "
                f"→ τ_imp {'under' if sigma_rerr < 0 else 'over'}estimated.")
            experiments.append("Residual resistivity at 4 K (PPMS)")
            actions.append("Fit tau_imp_factor from ρ₀ measurement")

    if S_rerr is not None and sigma_rerr is not None:
        if abs(S_rerr) > _LARGE and abs(sigma_rerr) < 0.20:
            diagnoses.append(
                f"S error {S_rerr*100:+.0f}% but σ correct → Fermi surface wrong. "
                "Check ARPES; revise Hubbard U.")
            experiments.append("ARPES: measure Z(k,T) and Lifshitz transition T*")
            actions.append("Adjust U_delta to match ARPES quasiparticle weight")

    if kappa_rerr is not None and abs(kappa_rerr) > _LARGE:
        diagnoses.append(
            f"κ_total error {kappa_rerr*100:+.0f}% → possible phonon-liquid regime. "
            "Extend MLFF MD to 1 ns; check ionic diffusivity D_ion.")
        experiments.append("INS: check phonon softening / diffuse scattering above T_c")
        actions.append("Compute D_ion from NequIP MD; add phonon-liquid correction if active")

    if not experiments:
        experiments = [
            "Hall effect vs T (PPMS, ~2 days): test for Lifshitz transition",
            "Inelastic neutron scattering (SNS/ISIS, ~2 days): phonon softening",
            "ARPES (synchrotron, ~3 days): Z(k,T) and Fermi surface topology",
        ]
        actions = [
            "Compare Hall T* to cascade Lifshitz prediction",
            "Compare INS dispersion to SCPH Ω_qν(T)",
            "Adjust U_delta to match ARPES Z(k,T)",
        ]

    sobol_dom = None
    if sobol_result is not None:
        from ..uq.montecarlo import dominant_uncertainty_source
        sobol_dom = dominant_uncertainty_source(sobol_result, cascade_result.T)

    if verbose:
        _print_report(mat, ZT_pred, ZT_exp, ZT_rerr, primary, recommendation,
                      diagnoses, experiments, actions, sobol_dom)

    return DiagnosticReport(
        ZT_pred_peak=ZT_pred, ZT_exp_peak=ZT_exp,
        ZT_relative_error=ZT_rerr,
        seebeck_relative_error=S_rerr, sigma_relative_error=sigma_rerr,
        kappa_relative_error=kappa_rerr,
        primary_diagnosis=primary, primary_recommendation=recommendation,
        secondary_diagnoses=diagnoses, sobol_dominant=sobol_dom,
        experiment_priority=experiments, action_items=actions,
    )


def _print_report(mat, ZT_pred, ZT_exp, ZT_rerr, primary, recommendation,
                  diagnoses, experiments, actions, sobol_dom):
    sep = "=" * 70
    print(sep)
    print("DIAGNOSTIC REPORT")
    print(sep)
    print(f"Material     : {mat.name}")
    print(f"ZT_pred peak : {ZT_pred:.3f}")
    if ZT_exp:
        print(f"ZT_exp  peak : {ZT_exp:.3f} at {mat.ZT_exp_T:.0f} K")
        print(f"Relative err : {ZT_rerr*100:+.1f}%")
    print(f"\nPRIMARY DIAGNOSIS:\n  {primary}")
    print(f"\nRECOMMENDATION:\n  {recommendation}")
    if diagnoses:
        print("\nSECONDARY DIAGNOSES:")
        for d in diagnoses:
            print(f"  • {d}")
    print("\nRECOMMENDED EXPERIMENTS:")
    for e in experiments:
        print(f"  • {e}")
    print("\nCOMPUTATIONAL ACTIONS:")
    for a in actions:
        print(f"  • {a}")
    if sobol_dom:
        print(f"\nUNCERTAINTY: {sobol_dom}")
    print(sep)
