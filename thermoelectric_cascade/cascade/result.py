"""
cascade.result
==============
CascadeResult: the output object from a completed cascade run.

Holds all layer outputs and provides:
  - .plot()         : 2×3 summary figure (S, σ, κ/κ_min, ZT/ZT_kmin, E_g, Z_qp)
  - .plot_fom()     : 2×3 alternative FoM figure (ZT_kmin, PF, B, μ_w, s, κ_L/κ_min)
  - .plot_uq()      : ZT(T) with credible interval
  - .plot_sobol()   : bar chart of Sobol sensitivity indices
  - .to_csv()       : export all T-dependent quantities to CSV
  - .summary()      : printed summary table
  - .diagnose()     : run the gap-signal diagnostic (Layer 8)

Alternative figures of merit (computed properties)
---------------------------------------------------
All available as T-dependent arrays or scalars after construction.

  power_factor   : S²σ (μW/m/K²) — electronic quality, κ-independent
  ZT_kmin        : ZT using κ_L_min (Cahill-Pohl amorphous limit)
                   Upper bound on ZT achievable by phonon engineering.
                   If ZT_kmin < 0.5 the material cannot be a good TE.
  ZT_eng         : Engineering ZT (scalar) — Kim et al., Adv. Energy Mater.
                   2015.  Integrates S, ρ, κ over the full T range instead
                   of taking the single-point peak.  Directly proportional
                   to Carnot-relative device efficiency.
  mu_w           : Weighted carrier mobility μ_w = μ₀ (m*/mₑ)^(3/2)
                   (cm²/V/s) — pure electronic quality descriptor,
                   κ-independent.  High μ_w ↔ high power factor at
                   optimal doping.  Snyder et al., Nature Mater. 2020.
  B              : Thermoelectric quality factor (dimensionless).
                   B(T) = PF(T)·T / κ_L(T) = ZT_lattice (ZT ignoring κ_e).
                   Separates electronic (PF) from phonon (κ_L) contributions.
                   Good TE materials have B > 1 over their operating range.
  s_factor       : Compatibility factor s(T) = (√(1+ZT)−1)/(S·T) (V⁻¹).
                   Segments in a cascaded device should have similar s for
                   maximum efficiency.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import csv
import io

# Physical constants
_kB   = 1.380649e-23   # J/K
_e    = 1.602176634e-19 # C
_m_e  = 9.1093837015e-31 # kg


@dataclass
class CascadeResult:
    """
    All outputs from a completed thermoelectric cascade run.

    Attributes — T-dependent arrays (all shape (N_T,))
    ---------------------------------------------------
    T               : temperature grid (K)
    band_gap        : renormalised band gap (eV)
    Z_qp            : quasiparticle weight [0,1]
    seebeck_mean    : Seebeck coefficient (μV/K)
    sigma_mean      : electrical conductivity (S/cm)
    kappa_e_mean    : electronic thermal conductivity (W/m/K)
    kappa_L_mean    : lattice thermal conductivity from Slack surrogate (W/m/K)
    kappa_L_min     : Cahill-Pohl amorphous-limit κ_L (W/m/K), T-independent
    kappa_total_mean: total thermal conductivity (W/m/K)
    m_h_eff_mean    : temperature-renormalised hole effective mass (units of mₑ)
    ZT_mean         : figure of merit ZT (dimensionless)
    power_factor    : S²σ (μW/m/K²)
    n_carrier       : carrier concentration used in the run (cm⁻³)

    UQ outputs (present if run_uq=True)
    ------------------------------------
    ZT_ci_low, ZT_ci_high : 90 % credible interval bounds
    sobol               : Sobol index dict

    Metadata
    --------
    material        : Material instance
    n_sc_iter       : number of self-consistency iterations
    sc_converged    : bool
    run_params      : dict of all run parameters

    Computed alternative FoMs (properties)
    ----------------------------------------
    ZT_kmin         : T-array — ZT using κ_L_min (upper bound on ZT)
    ZT_eng          : scalar  — engineering ZT integrated over T range
    mu_w            : T-array — weighted carrier mobility (cm²/V/s)
    B               : T-array — quality factor = PF·T/κ_L (dimensionless)
    s_factor        : T-array — compatibility factor (V⁻¹)
    """

    material: Any
    T: np.ndarray

    # Layer 1
    band_gap: np.ndarray
    Z_qp: np.ndarray

    # Layer 2
    seebeck_mean: np.ndarray
    sigma_mean: np.ndarray
    kappa_e_mean: np.ndarray
    power_factor: np.ndarray

    # Layer 3
    kappa_L_mean: np.ndarray
    kappa_total_mean: np.ndarray

    # ZT
    ZT_mean: np.ndarray

    # New fields populated by runner
    kappa_L_min: Optional[np.ndarray] = None    # Cahill-Pohl limit
    m_h_eff_mean: Optional[np.ndarray] = None   # T-dependent hole mass
    n_carrier: float = 0.0                       # cm⁻³

    # UQ (optional)
    ZT_ci_low: Optional[np.ndarray] = None
    ZT_ci_high: Optional[np.ndarray] = None
    ZT_samples: Optional[np.ndarray] = None
    sobol: Optional[Dict] = None

    # Metadata
    n_sc_iter: int = 0
    sc_converged: bool = True
    run_params: Dict = field(default_factory=dict)

    # ----------------------------------------------------------------
    # Alternative figures of merit (computed properties)
    # ----------------------------------------------------------------

    @property
    def ZT_kmin(self) -> np.ndarray:
        """
        ZT computed with κ_L = κ_L_min (Cahill-Pohl amorphous limit).

        This is the upper bound on ZT achievable through phonon engineering:
        you cannot reduce κ_L below the Cahill-Pohl limit, so if ZT_kmin < 0.5
        no amount of nanostructuring can save the material.
        ZT_kmin >= ZT_mean (lower κ_L → higher ZT).
        """
        if self.kappa_L_min is None:
            return self.ZT_mean.copy()
        S_VK = self.seebeck_mean * 1e-6
        sigma_SI = self.sigma_mean * 100.0
        kappa_total_kmin = self.kappa_e_mean + self.kappa_L_min
        kappa_total_kmin = np.where(kappa_total_kmin > 1e-9,
                                    kappa_total_kmin, 1e-9)
        return np.maximum(S_VK**2 * sigma_SI * self.T / kappa_total_kmin, 0.0)

    @property
    def ZT_eng(self) -> float:
        """
        Engineering ZT — Kim et al., Adv. Energy Mater. 2015, 5, 1401641.

        ZT_eng = (∫ S dT)² / (∫ ρ dT · ∫ κ dT)

        Integrates over the full temperature grid instead of taking the
        single-point peak.  Directly proportional to Carnot-relative device
        efficiency under the constant-properties model (CPM).
        Always ≤ peak ZT; closer to what laboratories measure on a module.
        """
        S_VK    = self.seebeck_mean * 1e-6          # V/K
        rho_Ohm = 1.0 / np.maximum(self.sigma_mean * 100.0, 1e-12)  # Ω·m
        kappa   = self.kappa_total_mean              # W/(m·K)

        int_S   = np.trapezoid(S_VK,    self.T)         # V
        int_rho = np.trapezoid(rho_Ohm, self.T)         # Ω·m·K
        int_kap = np.trapezoid(kappa,   self.T)         # W·K/m

        denom = int_rho * int_kap
        if denom < 1e-30:
            return 0.0
        return float(int_S**2 / denom)

    @property
    def mu_w(self) -> np.ndarray:
        """
        Weighted carrier mobility μ_w = μ₀ (m_d*/mₑ)^(3/2)  (cm²/V/s).

        Snyder et al., Nature Mater. 2020, 19, 727.

        μ₀ is the drift mobility at the carrier concentration used in the
        run.  μ_w is purely electronic and independent of κ_L uncertainty,
        making it a robust screening metric when κ_L models are unreliable.
        High μ_w ↔ high power factor at optimal doping.
        """
        if self.n_carrier <= 0.0:
            return np.zeros_like(self.T)

        n_m3     = self.n_carrier * 1e6                # cm⁻³ → m⁻³
        sigma_SI = self.sigma_mean * 100.0             # S/cm → S/m
        mu0_SI   = sigma_SI / (n_m3 * _e)             # m²/(V·s)
        mu0_cm2  = mu0_SI * 1e4                        # cm²/(V·s)

        # Use temperature-dependent effective mass if available,
        # otherwise fall back to the DFT static value.
        if self.m_h_eff_mean is not None:
            m_eff = self.m_h_eff_mean
        else:
            m_eff = np.full_like(self.T, self.material.m_h_eff)

        return mu0_cm2 * m_eff**1.5

    @property
    def B(self) -> np.ndarray:
        """
        Thermoelectric quality factor B(T) = PF(T)·T / κ_L(T).

        Dimensionless; also called ZT_lattice because it equals ZT when
        κ_e ≪ κ_L.  Separates the electronic contribution (PF = S²σ) from
        the phonon contribution (κ_L), making it useful for diagnosing
        whether a material's limitation is electronic or thermal.

        B > 1 is a practical threshold for a promising TE material.
        """
        # power_factor in μW/m/K² → convert to W/m/K²
        PF_SI    = self.power_factor * 1e-6             # W/(m·K²)
        kL       = np.where(self.kappa_L_mean > 1e-9,
                            self.kappa_L_mean, 1e-9)
        return PF_SI * self.T / kL

    @property
    def s_factor(self) -> np.ndarray:
        """
        Compatibility factor s(T) = (√(1+ZT) − 1) / (S·T)  (V⁻¹ = A/W).

        Snyder & Toberer, Nature Mater. 2008, 7, 105.

        For a segmented or cascaded thermoelectric generator, adjacent
        segments should have similar s(T) over their operating range to
        avoid efficiency losses at segment junctions.  Useful once a
        material has passed the screening stages.
        """
        S_VK = np.where(np.abs(self.seebeck_mean) > 1e-6,
                        self.seebeck_mean * 1e-6,
                        1e-6 * np.sign(self.seebeck_mean + 1e-30))
        ZT   = np.maximum(self.ZT_mean, 0.0)
        return (np.sqrt(1.0 + ZT) - 1.0) / (S_VK * self.T)

    # ----------------------------------------------------------------
    # Diagnostics
    # ----------------------------------------------------------------

    def diagnose(self, device_result=None, verbose=True):
        """Run Layer 8 gap-signal diagnostic."""
        from ..diagnostics.gap_signal import diagnose
        return diagnose(self, device_result=device_result,
                        sobol_result=self.sobol, verbose=verbose)

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------

    def summary(self) -> str:
        idx_peak = int(np.argmax(self.ZT_mean))
        T_peak   = self.T[idx_peak]
        ZT_peak  = self.ZT_mean[idx_peak]
        i700     = int(np.argmin(np.abs(self.T - 700)))
        lines = [
            "",
            "=" * 62,
            "  CASCADE RESULT SUMMARY",
            "=" * 62,
            f"  Material        : {self.material.name}",
            f"  T range         : {self.T[0]:.0f} – {self.T[-1]:.0f} K",
            f"  SC iterations   : {self.n_sc_iter} "
            f"({'converged' if self.sc_converged else 'NOT CONVERGED'})",
            "",
            "  ── Standard figure of merit ──────────────────────────",
            f"  Peak ZT         : {ZT_peak:.3f} at {T_peak:.0f} K",
            f"  S(700 K)        : {self.seebeck_mean[i700]:.1f} μV/K",
            f"  σ(700 K)        : {self.sigma_mean[i700]:.1f} S/cm",
            f"  PF(700 K)       : {self.power_factor[i700]:.2f} μW/m/K²",
            f"  κ_L(700 K)      : {self.kappa_L_mean[i700]:.3f} W/m/K",
            f"  κ_tot(700 K)    : {self.kappa_total_mean[i700]:.3f} W/m/K",
            "",
            "  ── Alternative figures of merit ──────────────────────",
            f"  ZT_eng          : {self.ZT_eng:.3f}  (integrated over T range)",
            f"  ZT_kmin peak    : {self.ZT_kmin.max():.3f}  (upper bound, κ_L=κ_min)",
            f"  B peak          : {self.B.max():.3f}  (quality factor PF·T/κ_L)",
            f"  μ_w(700 K)      : {self.mu_w[i700]:.2f} cm²/V/s",
            f"  s(700 K)        : {self.s_factor[i700]:.4f} V⁻¹",
        ]
        if self.material.ZT_exp is not None:
            err = (ZT_peak - self.material.ZT_exp) / self.material.ZT_exp * 100
            lines.append(f"  ZT_exp          : {self.material.ZT_exp:.2f} at "
                         f"{self.material.ZT_exp_T:.0f} K  (error {err:+.1f}%)")
        if self.ZT_ci_low is not None:
            ci_l = float(self.ZT_ci_low[idx_peak])
            ci_h = float(self.ZT_ci_high[idx_peak])
            lines.append(f"  90% CI (ZT)     : [{ci_l:.3f}, {ci_h:.3f}]")
        lines.append("=" * 62)
        return "\n".join(lines)

    # ----------------------------------------------------------------
    # Plotting
    # ----------------------------------------------------------------

    def plot(self, figsize=(12, 8), show=True):
        """2×3 summary figure: S, σ, κ (with κ_min), ZT (with ZT_kmin), E_g, Z_qp."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
        except ImportError:
            print("matplotlib not available; skipping plot.")
            return None

        fig = plt.figure(figsize=figsize)
        fig.suptitle(f"Thermoelectric Cascade: {self.material.name}",
                     fontsize=12, fontweight="bold")
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

        T = self.T
        has_exp = self.material.seebeck_exp is not None
        T_exp = self.material.ZT_exp_T or 700.0

        # ── Seebeck ──
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(T, self.seebeck_mean, "b-", lw=2, label="Cascade")
        if has_exp:
            ax1.axhline(self.material.seebeck_exp, color="r",
                        ls="--", lw=1.2, label=f"Exp ({T_exp:.0f} K)")
        ax1.set_xlabel("T (K)"); ax1.set_ylabel("S (μV/K)")
        ax1.set_title("Seebeck coefficient"); ax1.legend(fontsize=8)

        # ── Conductivity ──
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(T, self.sigma_mean, "g-", lw=2, label="Cascade")
        if self.material.sigma_exp is not None:
            ax2.axhline(self.material.sigma_exp, color="r",
                        ls="--", lw=1.2, label=f"Exp ({T_exp:.0f} K)")
        ax2.set_xlabel("T (K)"); ax2.set_ylabel("σ (S/cm)")
        ax2.set_title("Electrical conductivity"); ax2.legend(fontsize=8)

        # ── Thermal conductivity (now includes κ_L_min) ──
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(T, self.kappa_total_mean, "k-",  lw=2,   label="κ_total")
        ax3.plot(T, self.kappa_L_mean,     "b--", lw=1.5, label="κ_L")
        ax3.plot(T, self.kappa_e_mean,     "g--", lw=1.5, label="κ_e")
        if self.kappa_L_min is not None:
            ax3.plot(T, self.kappa_L_min,  "b:",  lw=1.2, label="κ_L_min (Cahill)")
        if self.material.kappa_total_exp is not None:
            ax3.axhline(self.material.kappa_total_exp, color="r",
                        ls="--", lw=1.2, label=f"Exp ({T_exp:.0f} K)")
        ax3.set_xlabel("T (K)"); ax3.set_ylabel("κ (W/m/K)")
        ax3.set_title("Thermal conductivity"); ax3.legend(fontsize=7)

        # ── ZT (now includes ZT_kmin and ZT_eng annotation) ──
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(T, self.ZT_mean, "r-",  lw=2.5, label="ZT (cascade)")
        ax4.plot(T, self.ZT_kmin, "r:",  lw=1.5, label="ZT_kmin (κ=κ_min)")
        if self.ZT_ci_low is not None:
            ax4.fill_between(T, self.ZT_ci_low, self.ZT_ci_high,
                             alpha=0.25, color="r", label="90% CI")
        if self.material.ZT_exp is not None:
            ax4.axhline(self.material.ZT_exp, color="k",
                        ls="--", lw=1.5,
                        label=f"ZT_exp={self.material.ZT_exp:.2f}")
        # Annotate engineering ZT
        zt_eng = self.ZT_eng
        ax4.axhline(zt_eng, color="darkorange", ls="-.", lw=1.2,
                    label=f"ZT_eng={zt_eng:.3f}")
        ax4.set_xlabel("T (K)"); ax4.set_ylabel("ZT")
        ax4.set_title("Figure of merit ZT"); ax4.legend(fontsize=7)

        # ── Band gap ──
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.plot(T, self.band_gap, "m-", lw=2)
        ax5.axhline(self.material.band_gap_dft, color="m",
                    ls=":", lw=1.2, label="DFT (0 K)")
        ax5.set_xlabel("T (K)"); ax5.set_ylabel("E_g (eV)")
        ax5.set_title("Band gap renormalisation")
        ax5.legend(fontsize=8)

        # ── Quasiparticle weight ──
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.plot(T, self.Z_qp, "c-", lw=2)
        ax6.axhline(1.0, color="gray", ls=":", lw=1)
        ax6.set_xlabel("T (K)"); ax6.set_ylabel("Z (quasiparticle weight)")
        ax6.set_title("QP weight Z(T) [DMFT diagnostic]")
        ax6.set_ylim(0, 1.05)

        plt.tight_layout()
        if show:
            plt.show()
        return fig

    def plot_fom(self, figsize=(13, 8), show=True):
        """
        2×3 figure showing all alternative figures of merit.

        Panels
        ------
        [0,0]  ZT comparison: ZT (cascade), ZT_kmin, ZT_eng line, ZT_exp point
        [0,1]  Power factor S²σ(T) in μW/(m·K²)
        [0,2]  Quality factor B(T) = PF·T/κ_L, with B=1 threshold
        [1,0]  Weighted carrier mobility μ_w(T) in cm²/V/s
        [1,1]  Compatibility factor s(T) in V⁻¹
        [1,2]  Lattice thermal conductivity: κ_L vs κ_L_min (Cahill-Pohl)
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
        except ImportError:
            print("matplotlib not available; skipping plot.")
            return None

        fig = plt.figure(figsize=figsize)
        fig.suptitle(f"Alternative Figures of Merit — {self.material.name}",
                     fontsize=12, fontweight="bold")
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.40)

        T = self.T
        i700 = int(np.argmin(np.abs(T - 700.0)))

        # ── [0,0] ZT comparison ──
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(T, self.ZT_mean,  "r-",  lw=2.5, label="ZT (cascade)")
        ax1.plot(T, self.ZT_kmin,  "r:",  lw=1.8, label="ZT_kmin (κ=κ_min)")
        if self.ZT_ci_low is not None:
            ax1.fill_between(T, self.ZT_ci_low, self.ZT_ci_high,
                             alpha=0.20, color="r", label="90% CI")
        zt_eng = self.ZT_eng
        ax1.axhline(zt_eng, color="darkorange", ls="-.", lw=1.5,
                    label=f"ZT_eng = {zt_eng:.3f}")
        if self.material.ZT_exp is not None:
            ax1.plot(self.material.ZT_exp_T, self.material.ZT_exp,
                     "k*", ms=10, zorder=5,
                     label=f"ZT_exp = {self.material.ZT_exp:.2f}")
        ax1.set_xlabel("T (K)"); ax1.set_ylabel("ZT")
        ax1.set_title("ZT comparison"); ax1.legend(fontsize=7)
        ax1.set_ylim(bottom=0)

        # ── [0,1] Power factor ──
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(T, self.power_factor, "b-", lw=2)
        ax2.set_xlabel("T (K)"); ax2.set_ylabel("PF (μW/m/K²)")
        ax2.set_title("Power factor S²σ")
        # Mark peak
        idx_pf = int(np.argmax(self.power_factor))
        ax2.annotate(f"peak\n{self.power_factor[idx_pf]:.0f} μW/m/K²",
                     xy=(T[idx_pf], self.power_factor[idx_pf]),
                     xytext=(T[idx_pf] + 30, self.power_factor[idx_pf] * 0.85),
                     arrowprops=dict(arrowstyle="->", lw=0.8),
                     fontsize=7)

        # ── [0,2] Quality factor B ──
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(T, self.B, "purple", lw=2)
        ax3.axhline(1.0, color="gray", ls="--", lw=1.0, label="B = 1 threshold")
        ax3.set_xlabel("T (K)"); ax3.set_ylabel("B = PF·T/κ_L")
        ax3.set_title("Quality factor B(T)")
        ax3.legend(fontsize=8)
        ax3.set_ylim(bottom=0)
        ax3.annotate(f"B_peak = {self.B.max():.1f}",
                     xy=(T[int(np.argmax(self.B))], self.B.max()),
                     xytext=(0.55, 0.88), textcoords="axes fraction",
                     fontsize=8, color="purple")

        # ── [1,0] Weighted mobility μ_w ──
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(T, self.mu_w, "teal", lw=2)
        ax4.set_xlabel("T (K)"); ax4.set_ylabel("μ_w (cm²/V/s)")
        ax4.set_title("Weighted carrier mobility μ_w(T)")
        ax4.annotate(f"μ_w(700K) = {self.mu_w[i700]:.1f}",
                     xy=(T[i700], self.mu_w[i700]),
                     xytext=(0.10, 0.15), textcoords="axes fraction",
                     fontsize=8, color="teal",
                     arrowprops=dict(arrowstyle="->", lw=0.8, color="teal"))

        # ── [1,1] Compatibility factor s ──
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.plot(T, self.s_factor, "darkorange", lw=2)
        ax5.set_xlabel("T (K)"); ax5.set_ylabel("s (V⁻¹)")
        ax5.set_title("Compatibility factor s(T)")
        ax5.annotate(f"s(700K) = {self.s_factor[i700]:.3f} V⁻¹",
                     xy=(T[i700], self.s_factor[i700]),
                     xytext=(0.10, 0.15), textcoords="axes fraction",
                     fontsize=8, color="darkorange",
                     arrowprops=dict(arrowstyle="->", lw=0.8, color="darkorange"))

        # ── [1,2] κ_L vs κ_L_min ──
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.plot(T, self.kappa_L_mean,  "b-",  lw=2,   label="κ_L (Klemens/SCPH)")
        if self.kappa_L_min is not None:
            ax6.plot(T, self.kappa_L_min, "b:", lw=1.8, label="κ_L_min (Cahill-Pohl)")
            # Shade the gap (or overlap) between them
            ax6.fill_between(T,
                             np.minimum(self.kappa_L_mean, self.kappa_L_min),
                             np.maximum(self.kappa_L_mean, self.kappa_L_min),
                             alpha=0.15, color="blue")
        if self.material.kappa_total_exp is not None:
            T_exp = self.material.ZT_exp_T or 700.0
            ax6.axhline(self.material.kappa_total_exp, color="r",
                        ls="--", lw=1.2, label=f"κ_exp ({T_exp:.0f} K)")
        ax6.set_xlabel("T (K)"); ax6.set_ylabel("κ_L (W/m/K)")
        ax6.set_title("Lattice κ vs amorphous limit")
        ax6.legend(fontsize=7)
        ax6.set_ylim(bottom=0)

        plt.tight_layout()
        if show:
            plt.show()
        return fig

    def plot_uq(self, show=True):
        """ZT(T) with MC credible interval and individual realisations."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available.")
            return None

        fig, ax = plt.subplots(figsize=(7, 4.5))
        T = self.T

        if self.ZT_samples is not None:
            valid = ~np.any(np.isnan(self.ZT_samples), axis=1)
            for j in np.where(valid)[0][:40]:
                ax.plot(T, self.ZT_samples[j], "b-", alpha=0.06, lw=0.8)

        if self.ZT_ci_low is not None:
            ax.fill_between(T, self.ZT_ci_low, self.ZT_ci_high,
                            alpha=0.3, color="steelblue", label="90% CI")

        ax.plot(T, self.ZT_mean, "b-", lw=2.5, label="ZT mean")

        if self.material.ZT_exp is not None:
            ax.plot(self.material.ZT_exp_T, self.material.ZT_exp,
                    "r*", ms=12, zorder=5, label=f"ZT_exp = {self.material.ZT_exp:.2f}")

        ax.set_xlabel("T (K)", fontsize=12)
        ax.set_ylabel("ZT", fontsize=12)
        ax.set_title(f"ZT(T) with uncertainty — {self.material.name}", fontsize=11)
        ax.legend(fontsize=9)
        ax.set_ylim(bottom=0)
        plt.tight_layout()
        if show:
            plt.show()
        return fig

    def plot_sobol(self, T_target: float = 700.0, show=True):
        """Bar chart of Sobol first-order sensitivity indices at T_target."""
        if self.sobol is None:
            print("No Sobol data — run with run_uq=True.")
            return None
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return None

        idx = int(np.argmin(np.abs(self.T - T_target)))
        keys = [k for k in self.sobol if k != "total_variance"]
        values = [float(self.sobol[k][idx]) for k in keys]
        labels = {
            "xc_delta": "XC functional",
            "U_delta": "Hubbard U",
            "gruneisen_delta": "Grüneisen γ",
            "tau_imp_factor": "τ_imp",
            "disorder_factor": "Disorder Γ",
        }
        names = [labels.get(k, k) for k in keys]

        colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.barh(names, values, color=colors[:len(keys)])
        ax.set_xlabel("First-order Sobol index S_i", fontsize=11)
        ax.set_title(f"Sensitivity analysis — ZT at {T_target:.0f} K", fontsize=11)
        ax.set_xlim(0, 1)
        for bar, v in zip(bars, values):
            ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f}", va="center", fontsize=9)
        plt.tight_layout()
        if show:
            plt.show()
        return fig

    # ----------------------------------------------------------------
    # Export
    # ----------------------------------------------------------------

    def to_csv(self, path: str = None) -> str:
        """
        Export all T-dependent quantities (standard + alternative FoMs) to CSV.
        Returns the CSV as a string; also writes to `path` if supplied.
        """
        out    = io.StringIO()
        writer = csv.writer(out)

        # Pre-compute alternative FoM arrays
        ZT_kmin  = self.ZT_kmin
        mu_w_arr = self.mu_w
        B_arr    = self.B
        s_arr    = self.s_factor

        header = [
            "T_K", "band_gap_eV", "Z_qp",
            "seebeck_uVK", "sigma_Scm", "kappa_e_WmK",
            "kappa_L_WmK", "kappa_total_WmK",
            "ZT", "ZT_kmin",
            "power_factor_uWmK2",
            "B_quality_factor", "mu_w_cm2Vs", "s_factor_V-1",
        ]
        if self.ZT_ci_low is not None:
            header += ["ZT_ci_low_90pct", "ZT_ci_high_90pct"]
        writer.writerow(header)

        for i in range(len(self.T)):
            row = [
                f"{self.T[i]:.1f}",
                f"{self.band_gap[i]:.4f}",
                f"{self.Z_qp[i]:.4f}",
                f"{self.seebeck_mean[i]:.2f}",
                f"{self.sigma_mean[i]:.2f}",
                f"{self.kappa_e_mean[i]:.4f}",
                f"{self.kappa_L_mean[i]:.4f}",
                f"{self.kappa_total_mean[i]:.4f}",
                f"{self.ZT_mean[i]:.4f}",
                f"{ZT_kmin[i]:.4f}",
                f"{self.power_factor[i]:.4f}",
                f"{B_arr[i]:.4f}",
                f"{mu_w_arr[i]:.4f}",
                f"{s_arr[i]:.6f}",
            ]
            if self.ZT_ci_low is not None:
                row += [f"{self.ZT_ci_low[i]:.4f}",
                        f"{self.ZT_ci_high[i]:.4f}"]
            writer.writerow(row)

        result = out.getvalue()
        if path:
            with open(path, "w") as f:
                f.write(result)
        return result
