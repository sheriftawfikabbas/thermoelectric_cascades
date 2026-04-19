"""
ml.evaluation
=============
Leave-one-out cross-validation (LOO-CV) and accuracy metrics for the
ML surrogate models.

Public API
----------
loo_cv_kappa_L()   → LOOResult for the Layer-3 κ_L model
compute_metrics(loo_result) → dict of RMSE / MAE / MAPE / R² / coverage

LOO-CV is the natural choice here because the datasets are small (N ≤ 33).
Each fold retrains a fresh GP on N-1 points and predicts the held-out point
with both a mean and a posterior standard deviation, giving a calibration
curve in addition to the standard point-accuracy metrics.

Calibration
-----------
For a well-calibrated Gaussian predictive distribution the standardised
residuals z_i = (y_i - ŷ_i) / σ_i should be drawn from N(0, 1).
We report:
  coverage_68  fraction of |z_i| < 1  (ideal: 0.68)
  coverage_95  fraction of |z_i| < 2  (ideal: 0.95)
  mean_nll     mean negative log-likelihood under N(ŷ_i, σ_i²)
  picp_50/90   prediction interval coverage probability at 50 % / 90 %
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class LOOResult:
    """Container for LOO-CV output of a single ML model."""
    model_name:   str
    target_units: str
    y_true:   np.ndarray          # true values (original scale)
    y_pred:   np.ndarray          # LOO mean predictions
    y_std:    np.ndarray          # LOO posterior std (1-σ)
    labels:   List[str]           # per-point compound labels
    T_values: Optional[np.ndarray] = None  # K, only for κ_L model
    log_transform: bool = False


# ---------------------------------------------------------------------------
# LOO-CV runners
# ---------------------------------------------------------------------------

def loo_cv_kappa_L() -> LOOResult:
    """
    Leave-one-out CV for the Layer-3 κ_L model.

    Retrains on N-1 points for each held-out sample; returns mean
    and std predictions in W/m/K.
    """
    from .datasets import kappa_L_dataset_with_meta
    from .models import MLSurrogate

    X, y, labels, T_arr = kappa_L_dataset_with_meta()
    N = len(y)
    y_pred = np.zeros(N)
    y_std  = np.zeros(N)

    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        model = MLSurrogate(target_name="kappa_L", log_transform=True)
        model.fit(X[mask], y[mask])
        mu, sigma = model.predict_scalar(X[i])
        y_pred[i] = mu
        y_std[i]  = sigma

    return LOOResult(
        model_name="Layer 3 — κ_L (GP, log-transform)",
        target_units="W m⁻¹ K⁻¹",
        y_true=y,
        y_pred=y_pred,
        y_std=y_std,
        labels=labels,
        T_values=T_arr,
        log_transform=True,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(r: LOOResult) -> dict:
    """
    Compute point-accuracy and probabilistic calibration metrics from
    a LOOResult.

    Returns
    -------
    dict with keys:
      n                 number of LOO samples
      rmse              root-mean-square error (original units)
      mae               mean absolute error
      mape_pct          mean absolute percentage error (%)
      r2                coefficient of determination
      max_error         largest absolute error
      z_scores          standardised residuals (y_true - y_pred) / y_std
      mean_abs_z        mean |z|  (ideal: √(2/π) ≈ 0.798 for N(0,1))
      coverage_68       fraction with |z| < 1  (ideal: 0.683)
      coverage_95       fraction with |z| < 2  (ideal: 0.954)
      picp_50           prediction interval coverage at 50 %
      picp_90           prediction interval coverage at 90 %
      mean_nll          mean negative log-likelihood under N(ŷ, σ²)
      mean_crps         mean continuous ranked probability score
    """
    y_t = r.y_true
    y_p = r.y_pred
    y_s = np.maximum(r.y_std, 1e-12)

    residuals = y_t - y_p
    z = residuals / y_s

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae  = float(np.mean(np.abs(residuals)))
    mape = float(np.mean(np.abs(residuals / np.where(np.abs(y_t) > 1e-9, y_t, 1e-9))) * 100.0)

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    cov68 = float(np.mean(np.abs(z) < 1.0))
    cov95 = float(np.mean(np.abs(z) < 2.0))

    # Prediction interval coverage probability (PICP)
    z50 = 0.6745          # 50% two-tailed z
    z90 = 1.6449          # 90% two-tailed z
    picp50 = float(np.mean(np.abs(z) < z50))
    picp90 = float(np.mean(np.abs(z) < z90))

    # Mean negative log-likelihood under N(ŷ_i, σ_i²)
    nll = 0.5 * (np.log(2 * np.pi * y_s ** 2) + (residuals / y_s) ** 2)
    mean_nll = float(np.mean(nll))

    # CRPS for Gaussian predictive distributions
    # CRPS(N(μ,σ²), y) = σ [ (z)(2Φ(z)-1) + 2φ(z) - 1/√π ]
    from scipy.stats import norm as _norm
    phi_z = _norm.pdf(z)
    Phi_z = _norm.cdf(z)
    crps = y_s * (z * (2 * Phi_z - 1) + 2 * phi_z - 1.0 / np.sqrt(np.pi))
    mean_crps = float(np.mean(crps))

    return {
        "n":          int(len(y_t)),
        "rmse":       rmse,
        "mae":        mae,
        "mape_pct":   mape,
        "r2":         r2,
        "max_error":  float(np.max(np.abs(residuals))),
        "z_scores":   z.tolist(),
        "mean_abs_z": float(np.mean(np.abs(z))),
        "coverage_68": cov68,
        "coverage_95": cov95,
        "picp_50":    picp50,
        "picp_90":    picp90,
        "mean_nll":   mean_nll,
        "mean_crps":  mean_crps,
    }
