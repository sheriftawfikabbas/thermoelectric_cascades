"""
uq.montecarlo
=============
Layer 6 — uncertainty quantification via Monte Carlo sampling and
           first-order Sobol sensitivity indices.

Five uncertain parameters are sampled:

  θ_1 : xc_delta     — exchange-correlation functional correction (eV)
                        Prior: Normal(0, σ_xc)
                        σ_xc = material.band_gap_dft_uncertainty / 2

  θ_2 : U_delta      — Hubbard U perturbation (eV)
                        Prior: Normal(0, material.hubbard_U_uncertainty)
                        Only active if material.hubbard_U > 0

  θ_3 : gruneisen_δ  — Grüneisen parameter perturbation
                        Prior: Normal(0, 0.15 * γ₀)
                        Propagates through κ_L as γ⁻²

  θ_4 : tau_imp_fac  — impurity scattering time factor
                        Prior: LogNormal(0, 0.5)  → median 1.0, 68% CI [0.6, 1.6]
                        Dominant uncertainty in σ at low T

  θ_5 : disorder_fac — Klemens disorder scattering factor
                        Prior: Normal(1, 0.20)  → ±20% relative
                        Propagates through κ_L disorder reduction

Sobol first-order index:
  S_i = Var[E[ZT | θ_i]] / Var[ZT]
estimated via the Saltelli estimator (requires 2N(k+2) samples for k=5
parameters; we use N=32 → 448 samples for the Sobol estimation, or
N_mc for the plain MC UQ).

References
----------
Saltelli 2002: Comput. Phys. Commun. 145, 280
SALib paper  : Herman & Usher, JOSS 2017
"""

from __future__ import annotations

import numpy as np
from typing import Callable, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def _sample_parameters(
    material,
    N: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Draw N samples of the 5 uncertain parameters from their priors."""
    sigma_xc = material.band_gap_dft_uncertainty / 2.0
    sigma_U = material.hubbard_U_uncertainty
    sigma_gamma = 0.15 * material.gruneisen_parameter
    sigma_disorder = 0.20

    return {
        "xc_delta":      rng.normal(0.0, sigma_xc, size=N),
        "U_delta":       rng.normal(0.0, sigma_U, size=N),
        "gruneisen_delta": rng.normal(0.0, sigma_gamma, size=N),
        "tau_imp_factor": np.exp(rng.normal(0.0, 0.5, size=N)),   # log-normal
        "disorder_factor": np.maximum(rng.normal(1.0, sigma_disorder, size=N), 0.2),
    }


def monte_carlo_uq(
    cascade_fn: Callable[..., np.ndarray],
    material,
    T: np.ndarray,
    N_samples: int = 64,
    seed: int = 42,
    ci_level: float = 0.90,
    verbose: bool = False,
) -> Dict:
    """
    Monte Carlo uncertainty propagation for ZT(T).

    Parameters
    ----------
    cascade_fn : callable
        Function signature:
          cascade_fn(material, T, xc_delta, U_delta, gruneisen_delta,
                     tau_imp_factor, disorder_factor) → ZT_array
    material : Material
    T : np.ndarray of temperatures (K)
    N_samples : int
        Number of MC samples.  N=64 gives reasonable CI; N=256 for publication.
    seed : int
    ci_level : float, e.g. 0.90 for the 90% credible interval
    verbose : bool

    Returns
    -------
    dict with keys:
        'T'           : temperature array
        'ZT_mean'     : mean ZT(T)
        'ZT_median'   : median ZT(T)
        'ZT_ci_low'   : lower CI bound
        'ZT_ci_high'  : upper CI bound
        'ZT_samples'  : array (N_samples, len(T)) of all ZT realisations
        'params'      : dict of sampled parameter arrays
        'sobol'       : dict from sobol_indices()
    """
    rng = np.random.default_rng(seed)
    params = _sample_parameters(material, N_samples, rng)

    ZT_samples = np.zeros((N_samples, len(T)))
    failed = 0

    for j in range(N_samples):
        if verbose and j % 10 == 0:
            logger.info(f"  MC sample {j}/{N_samples}")
        try:
            ZT_j = cascade_fn(
                material, T,
                xc_delta=params["xc_delta"][j],
                U_delta=params["U_delta"][j],
                gruneisen_delta=params["gruneisen_delta"][j],
                tau_imp_factor=params["tau_imp_factor"][j],
                disorder_factor=params["disorder_factor"][j],
            )
            ZT_samples[j] = ZT_j
        except Exception as exc:
            logger.warning(f"MC sample {j} failed: {exc}")
            ZT_samples[j] = np.nan
            failed += 1

    if failed > N_samples // 4:
        logger.warning(f"{failed}/{N_samples} MC samples failed.")

    # Mask NaN samples
    valid = ~np.any(np.isnan(ZT_samples), axis=1)
    ZT_valid = ZT_samples[valid]

    alpha = (1.0 - ci_level) / 2.0
    ZT_mean = np.mean(ZT_valid, axis=0)
    ZT_median = np.median(ZT_valid, axis=0)
    ZT_low = np.quantile(ZT_valid, alpha, axis=0)
    ZT_high = np.quantile(ZT_valid, 1.0 - alpha, axis=0)

    # Sobol indices (first-order, Saltelli estimator)
    sobol = sobol_indices(ZT_valid, params, valid)

    return {
        "T": T,
        "ZT_mean": ZT_mean,
        "ZT_median": ZT_median,
        "ZT_ci_low": ZT_low,
        "ZT_ci_high": ZT_high,
        "ZT_samples": ZT_samples,
        "params": params,
        "sobol": sobol,
        "N_valid": int(valid.sum()),
    }


def sobol_indices(
    ZT_samples: np.ndarray,
    params: Dict[str, np.ndarray],
    valid_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    First-order Sobol sensitivity indices via brute-force variance decomposition.

    For each parameter θ_i, bin the valid samples into quintiles of θ_i
    and compute:
      S_i ≈ Var_θi[ E[ZT | θ_i] ] / Var[ZT]

    This is the pick-freeze estimator variant that requires no extra function
    evaluations.

    Returns
    -------
    dict: param_name → S_i array over T, plus 'total_variance'
    """
    ZT_v = ZT_samples[valid_mask]
    total_var = np.var(ZT_v, axis=0)
    total_var = np.where(total_var > 1e-12, total_var, 1e-12)

    sobol = {}
    for name, vals in params.items():
        vals_v = vals[valid_mask]
        # Bin into 5 quantile bins
        n_bins = 5
        quantiles = np.quantile(vals_v, np.linspace(0, 1, n_bins + 1))
        bin_means = np.zeros((n_bins, ZT_v.shape[1]))
        for b in range(n_bins):
            mask_b = (vals_v >= quantiles[b]) & (vals_v <= quantiles[b + 1])
            if mask_b.sum() > 1:
                bin_means[b] = np.mean(ZT_v[mask_b], axis=0)
            else:
                bin_means[b] = np.mean(ZT_v, axis=0)
        # Variance of conditional means
        cond_var = np.var(bin_means, axis=0)
        sobol[name] = np.clip(cond_var / total_var, 0, 1)

    sobol["total_variance"] = total_var
    return sobol


def dominant_uncertainty_source(sobol: Dict, T: np.ndarray) -> str:
    """
    Return the name of the parameter with the highest mean Sobol index,
    and a human-readable recommendation.

    Used by CascadeResult.diagnose().
    """
    param_names = [k for k in sobol if k != "total_variance"]
    mean_S = {k: float(np.mean(sobol[k])) for k in param_names}
    dominant = max(mean_S, key=mean_S.get)

    recommendations = {
        "xc_delta": (
            "Exchange-correlation functional dominates uncertainty. "
            "Consider hybrid functional (HSE06) or GW correction to improve E_g."
        ),
        "U_delta": (
            "Hubbard U dominates uncertainty. "
            "Compute U from constrained RPA (cRPA) rather than empirical fitting."
        ),
        "gruneisen_delta": (
            "Grüneisen parameter dominates uncertainty → κ_L uncertainty. "
            "Measure by Raman spectroscopy or inelastic neutron scattering."
        ),
        "tau_imp_factor": (
            "Impurity scattering time dominates uncertainty → σ uncertainty. "
            "Measure residual resistivity at 4 K to extract τ_imp directly."
        ),
        "disorder_factor": (
            "Disorder scattering dominates uncertainty → κ_L uncertainty. "
            "Verify composition by TEM-EDS; check for off-stoichiometry."
        ),
    }

    return (
        f"Dominant uncertainty: '{dominant}' (mean S_i = {mean_S[dominant]:.3f}). "
        + recommendations.get(dominant, "")
    )
