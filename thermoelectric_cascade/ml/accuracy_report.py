"""
ml.accuracy_report
==================
Generate a test-accuracy plot and a JSON summary for the κ_L ML surrogate.

Produces one figure (saved to the package plots/ directory):
  ml_kappa_L_accuracy.png   — four-panel LOO-CV report for the κ_L model

And one JSON:
  ml_accuracy_metrics.json  — all numeric accuracy and calibration metrics

Usage
-----
  python -m thermoelectric_cascade.ml.accuracy_report          # saves to plots/
  python -m thermoelectric_cascade.ml.accuracy_report --show   # also opens windows

Or from Python:

  from thermoelectric_cascade.ml.accuracy_report import run_accuracy_report
  run_accuracy_report(save_dir="plots/", show=False)

Four-panel layout
-----------------
[0,0]  Parity plot  — predicted vs actual, coloured by compound; 1-σ error bars;
                      perfect-prediction diagonal; ±20 % bands.
[0,1]  Calibration  — ordered absolute z-score |z_i| = |y_i−ŷ_i|/σ_i
                      vs expected order statistics from |N(0,1)|;
                      a perfectly calibrated GP gives points on the diagonal.
[1,0]  Coverage bar — actual vs ideal coverage at 50 %, 68 %, 90 %, 95 %
                      confidence levels.
[1,1]  Residuals    — normalised residual z_i per compound/temperature point;
                      annotated with compound names; dashed ±1 σ reference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D

from .evaluation import LOOResult, compute_metrics

# ---------------------------------------------------------------------------
# Colour palette (one colour per unique compound)
# ---------------------------------------------------------------------------
_PALETTE = [
    "#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
    "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
    "#9c755f", "#bab0ac",
]


def _compound_colours(labels):
    unique = list(dict.fromkeys(labels))
    cmap = {c: _PALETTE[i % len(_PALETTE)] for i, c in enumerate(unique)}
    return [cmap[l] for l in labels], cmap


# ---------------------------------------------------------------------------
# Individual panel builders
# ---------------------------------------------------------------------------

def _panel_parity(ax, r: LOOResult, colours, cmap: dict, is_log: bool):
    """Parity plot: predicted vs actual with 1-σ error bars."""
    y_t, y_p, y_s = r.y_true, r.y_pred, r.y_std

    lo = min(y_t.min(), y_p.min()) * 0.85
    hi = max(y_t.max(), y_p.max()) * 1.15

    # ±20 % band
    xs = np.linspace(lo, hi, 200)
    ax.fill_between(xs, 0.8 * xs, 1.2 * xs, color="gray", alpha=0.10, zorder=0)
    ax.plot(xs, xs, "k--", lw=1.2, label="perfect", zorder=1)

    # Data points
    for i, (yt, yp, ys, col) in enumerate(zip(y_t, y_p, y_s, colours)):
        ax.errorbar(yt, yp, yerr=ys, fmt="o", color=col,
                    markersize=6, elinewidth=1.2, capsize=3, zorder=2)

    # Legend (one entry per compound)
    handles = [Line2D([0], [0], marker="o", color="w",
                      markerfacecolor=c, markersize=7, label=n)
               for n, c in cmap.items()]
    ax.legend(handles=handles, fontsize=6.5, loc="upper left",
              framealpha=0.8, ncol=2)

    if is_log:
        ax.set_xscale("log"); ax.set_yscale("log")

    ax.set_xlabel(f"Actual ({r.target_units})", fontsize=9)
    ax.set_ylabel(f"Predicted ({r.target_units})", fontsize=9)
    ax.set_title("LOO-CV parity", fontsize=9, fontweight="bold")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)


def _panel_calibration(ax, r: LOOResult, metrics: dict):
    """
    Calibration Q-Q plot: sorted |z_i| vs theoretical order statistics
    from the half-normal |N(0,1)|.
    """
    from scipy.stats import halfnorm
    z_abs = np.sort(np.abs(metrics["z_scores"]))
    n = len(z_abs)
    # Theoretical quantiles of |N(0,1)| at probabilities (i+0.5)/n
    probs = (np.arange(n) + 0.5) / n
    theoretical = halfnorm.ppf(probs)

    ax.plot(theoretical, z_abs, "o", color="#4e79a7",
            markersize=6, zorder=2, label="LOO samples")
    diag = np.linspace(0, max(theoretical.max(), z_abs.max()) * 1.05, 100)
    ax.plot(diag, diag, "k--", lw=1.2, label="ideal (calibrated)", zorder=1)

    # Shade under-dispersed / over-dispersed regions
    ax.fill_between(diag, 0, diag, color="#e15759", alpha=0.06,
                    label="over-confident (z > expected)")
    ax.fill_between(diag, diag, diag * 2,
                    color="#59a14f", alpha=0.06,
                    label="conservative (z < expected)")

    ax.set_xlabel("Theoretical |z| order statistics", fontsize=9)
    ax.set_ylabel("Observed |z| = |y − ŷ| / σ", fontsize=9)
    ax.set_title("Uncertainty calibration (Q-Q)", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)


def _panel_coverage(ax, metrics: dict):
    """Coverage bar chart: actual vs ideal at four confidence levels."""
    levels = [50, 68, 90, 95]
    ideal  = [0.50, 0.683, 0.954, 0.997]   # N(0,1) values
    actual = [
        metrics["picp_50"],
        metrics["coverage_68"],
        metrics["picp_90"],
        metrics["coverage_95"],
    ]
    x = np.arange(len(levels))
    w = 0.35
    b1 = ax.bar(x - w/2, actual, w, color="#4e79a7", label="Actual")
    b2 = ax.bar(x + w/2, ideal,  w, color="#f28e2b", alpha=0.6, label="Ideal")

    for bar, v in zip(b1, actual):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for bar, v in zip(b2, ideal):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#555")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}%" for l in levels], fontsize=8)
    ax.set_ylabel("Coverage fraction", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_title("Prediction interval coverage", fontsize=9, fontweight="bold")
    ax.legend(fontsize=8)
    ax.axhline(1.0, color="k", lw=0.6, ls=":")


def _panel_residuals(ax, r: LOOResult, metrics: dict, colours):
    """Per-sample normalised residuals z_i, annotated by compound/T."""
    z = np.array(metrics["z_scores"])
    x = np.arange(len(z))

    ax.axhline(0,  color="k",   lw=0.8)
    ax.axhline(+1, color="gray", lw=0.8, ls="--", label="±1σ")
    ax.axhline(-1, color="gray", lw=0.8, ls="--")
    ax.axhline(+2, color="gray", lw=0.6, ls=":", label="±2σ")
    ax.axhline(-2, color="gray", lw=0.6, ls=":")

    ax.scatter(x, z, c=colours, s=50, zorder=3)

    # Annotate each point with compound name (+ T if κ_L model)
    for i, (xi, zi) in enumerate(zip(x, z)):
        lbl = r.labels[i]
        if r.T_values is not None:
            lbl = f"{lbl}\n{r.T_values[i]:.0f}K"
        ax.annotate(
            lbl,
            xy=(xi, zi),
            xytext=(0, 8 if zi >= 0 else -14),
            textcoords="offset points",
            ha="center", fontsize=4.5,
            rotation=45,
        )

    ax.set_xlabel("Sample index", fontsize=9)
    ax.set_ylabel("Normalised residual z = (y − ŷ) / σ", fontsize=9)
    ax.set_title("Per-sample residuals", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(-0.8, len(z) - 0.2)


# ---------------------------------------------------------------------------
# Main figure builder
# ---------------------------------------------------------------------------

def _build_figure(r: LOOResult, metrics: dict, is_log: bool) -> plt.Figure:
    """Assemble the four-panel accuracy figure for one model."""
    colours, cmap = _compound_colours(r.labels)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(
        f"{r.model_name}\n"
        f"LOO-CV  |  N={metrics['n']}  |  "
        f"RMSE={metrics['rmse']:.3f} {r.target_units}  |  "
        f"MAE={metrics['mae']:.3f}  |  MAPE={metrics['mape_pct']:.1f}%  |  "
        f"R²={metrics['r2']:.3f}  |  "
        f"Cov₆₈={metrics['coverage_68']:.2f}  Cov₉₅={metrics['coverage_95']:.2f}",
        fontsize=9, y=1.00,
    )

    _panel_parity    (axes[0, 0], r, colours, cmap, is_log)
    _panel_calibration(axes[0, 1], r, metrics)
    _panel_coverage   (axes[1, 0], metrics)
    _panel_residuals  (axes[1, 1], r, metrics, colours)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_accuracy_report(
    save_dir: str = None,
    show: bool = False,
) -> dict:
    """
    Run LOO-CV for both ML models, generate accuracy plots, and save JSON.

    Parameters
    ----------
    save_dir : str or None
        Directory for output files.  Defaults to the package's plots/ directory.
    show : bool
        If True, display figures interactively (requires a GUI backend).

    Returns
    -------
    dict
        Metrics keyed by 'kappa_L'.
    """
    from .evaluation import loo_cv_kappa_L

    if save_dir is None:
        # Resolve relative to the package root (two levels up from this file)
        pkg_root = Path(__file__).parent.parent.parent.parent
        save_dir = pkg_root / "plots"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {}

    # ── κ_L model ──────────────────────────────────────────────────────────
    print("Running LOO-CV for κ_L model …", flush=True)
    r_kl = loo_cv_kappa_L()
    m_kl = compute_metrics(r_kl)
    all_metrics["kappa_L"] = {
        "model": r_kl.model_name,
        "units": r_kl.target_units,
        "n_training": m_kl["n"],
        "rmse":       round(m_kl["rmse"], 4),
        "mae":        round(m_kl["mae"],  4),
        "mape_pct":   round(m_kl["mape_pct"], 2),
        "r2":         round(m_kl["r2"], 4),
        "max_error":  round(m_kl["max_error"], 4),
        "mean_abs_z": round(m_kl["mean_abs_z"], 4),
        "coverage_68": round(m_kl["coverage_68"], 4),
        "coverage_95": round(m_kl["coverage_95"], 4),
        "picp_50":    round(m_kl["picp_50"], 4),
        "picp_90":    round(m_kl["picp_90"], 4),
        "mean_nll":   round(m_kl["mean_nll"], 4),
        "mean_crps":  round(m_kl["mean_crps"], 4),
        "per_sample": [
            {
                "label":   r_kl.labels[i],
                "T_K":     float(r_kl.T_values[i]),
                "y_true":  round(float(r_kl.y_true[i]), 4),
                "y_pred":  round(float(r_kl.y_pred[i]), 4),
                "y_std":   round(float(r_kl.y_std[i]),  4),
                "z_score": round(float(m_kl["z_scores"][i]), 4),
            }
            for i in range(m_kl["n"])
        ],
    }

    fig_kl = _build_figure(r_kl, m_kl, is_log=True)
    kl_path = save_dir / "ml_kappa_L_accuracy.png"
    fig_kl.savefig(kl_path, dpi=150, bbox_inches="tight")
    print(f"  saved → {kl_path}")
    if show:
        plt.show()
    plt.close(fig_kl)

    # ── JSON ────────────────────────────────────────────────────────────────
    json_path = save_dir / "ml_accuracy_metrics.json"
    with open(json_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  saved → {json_path}")

    _print_summary(all_metrics)
    return all_metrics


def _print_summary(metrics: dict):
    sep = "=" * 62
    print(f"\n{sep}")
    print("  ML SURROGATE ACCURACY SUMMARY (LOO-CV)")
    print(sep)
    for key, m in metrics.items():
        print(f"\n  {m['model']}")
        print(f"  {'─'*55}")
        print(f"  N training          : {m['n_training']}")
        print(f"  RMSE                : {m['rmse']:.4f} {m['units']}")
        print(f"  MAE                 : {m['mae']:.4f} {m['units']}")
        print(f"  MAPE                : {m['mape_pct']:.1f} %")
        print(f"  R²                  : {m['r2']:.4f}")
        print(f"  Max |error|         : {m['max_error']:.4f} {m['units']}")
        print(f"  Coverage 68 %       : {m['coverage_68']:.3f}  (ideal 0.683)")
        print(f"  Coverage 95 %       : {m['coverage_95']:.3f}  (ideal 0.954)")
        print(f"  Mean NLL            : {m['mean_nll']:.4f}")
        print(f"  Mean CRPS           : {m['mean_crps']:.4f}")
    print(sep)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate ML accuracy report")
    parser.add_argument("--save-dir", default=None,
                        help="Output directory (default: package plots/)")
    parser.add_argument("--show", action="store_true",
                        help="Display figures interactively")
    args = parser.parse_args()
    run_accuracy_report(save_dir=args.save_dir, show=args.show)
