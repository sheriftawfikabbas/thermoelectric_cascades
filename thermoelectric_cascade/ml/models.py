"""
ml.models
=========
MLSurrogate — a scikit-learn wrapper for thermoelectric property prediction.

Fitting strategy
----------------
* N ≤ 200 samples → GaussianProcessRegressor with Matérn-1.5 kernel.
  Returns calibrated posterior mean and std; appropriate for the small
  curated datasets used here (N ~ 15–30).
* N > 200 samples → RandomForestRegressor with 200 trees; uncertainty
  estimated from inter-tree prediction spread.

Features are always z-score normalised before fitting/predicting.

Log-transform
-------------
Set log_transform=True for positive-definite targets (e.g. κ_L).
fit() applies log to y; predict() back-transforms via exp() and
propagates uncertainty through the delta method:
  std(exp(z)) ≈ exp(z) · std(z).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class MLPrediction:
    """Output of a single MLSurrogate.predict() call."""
    mean: np.ndarray          # shape (N_query,)
    std:  np.ndarray          # 1-σ, same shape
    model_type: str           # 'GaussianProcess' or 'RandomForest'
    n_training: int           # number of training points
    feature_dim: int = 0      # dimension of the feature vector


class MLSurrogate:
    """
    Gaussian Process (or RF fallback) surrogate for a single scalar property.

    Parameters
    ----------
    target_name : str
        Human-readable label for diagnostics.
    log_transform : bool
        If True, fit on log(y) and back-transform predictions to the
        original scale.  Use for κ_L (spans orders of magnitude).
    kernel : str
        'matern' (default, Matérn-1.5) or 'rbf'.
    """

    def __init__(
        self,
        target_name: str = "property",
        log_transform: bool = False,
        kernel: str = "matern",
        ard: bool = True,
    ):
        self.target_name  = target_name
        self.log_transform = log_transform
        self.kernel_type  = kernel
        self.ard          = ard

        self._model      = None
        self._scaler     = None
        self._X_train    = None
        self._y_train    = None          # stored in transformed space
        self._model_type = "not_fitted"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLSurrogate":
        """
        Fit the surrogate.

        Parameters
        ----------
        X : array-like, shape (N, d)
        y : array-like, shape (N,)  — raw (not log-transformed) target values.
        """
        from sklearn.preprocessing import StandardScaler

        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)

        if self.log_transform:
            if np.any(y <= 0):
                raise ValueError(
                    f"log_transform=True but y contains non-positive values "
                    f"for target '{self.target_name}'."
                )
            y_fit = np.log(y)
        else:
            y_fit = y.copy()

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        self._X_train = X_scaled
        self._y_train = y_fit

        if len(y) <= 200:
            self._fit_gp(X_scaled, y_fit)
        else:
            self._fit_rf(X_scaled, y_fit)

        return self

    def predict(self, X: np.ndarray) -> MLPrediction:
        """
        Predict mean and 1-σ uncertainty for new inputs.

        Parameters
        ----------
        X : array-like, shape (N_query, d)

        Returns
        -------
        MLPrediction with .mean and .std in the original (non-log) scale.
        """
        if self._model is None:
            raise RuntimeError(
                f"MLSurrogate '{self.target_name}' is not fitted. "
                "Call fit() first."
            )

        X = np.atleast_2d(np.asarray(X, dtype=float))
        X_scaled = self._scaler.transform(X)

        if self._model_type == "GaussianProcess":
            mean_t, std_t = self._model.predict(X_scaled, return_std=True)
        else:
            tree_preds = np.stack(
                [t.predict(X_scaled) for t in self._model.estimators_], axis=0
            )
            mean_t = tree_preds.mean(axis=0)
            std_t  = tree_preds.std(axis=0)

        if self.log_transform:
            mean = np.exp(mean_t)
            std  = mean * std_t          # delta method
        else:
            mean = mean_t
            std  = std_t

        return MLPrediction(
            mean=mean,
            std=std,
            model_type=self._model_type,
            n_training=len(self._y_train),
            feature_dim=X.shape[1],
        )

    def predict_scalar(self, x: np.ndarray) -> Tuple[float, float]:
        """Predict a single sample. Returns (mean, std)."""
        result = self.predict(x.reshape(1, -1))
        return float(result.mean[0]), float(result.std[0])

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def loo_rmse(self) -> float:
        """
        Leave-one-out cross-validation RMSE in the original (non-log) scale.
        Uses the full training set.
        """
        if not self.is_fitted:
            raise RuntimeError("Fit the model before computing LOO RMSE.")
        N = len(self._y_train)
        errors = []
        for i in range(N):
            mask = np.ones(N, dtype=bool)
            mask[i] = False
            sur = MLSurrogate(
                target_name=self.target_name,
                log_transform=False,  # y_train already in transformed space
                kernel=self.kernel_type,
                ard=self.ard,
            )
            # Build a minimal surrogate in transformed space
            sur._scaler     = self._scaler
            sur._model_type = "not_fitted"  # force refit
            X_loo = self._X_train[mask]
            y_loo = self._y_train[mask]
            if self._model_type == "GaussianProcess":
                sur._fit_gp(X_loo, y_loo)
            else:
                sur._fit_rf(X_loo, y_loo)
            pred_t, _ = sur._model.predict(
                self._X_train[i:i+1], return_std=True
            ) if self._model_type == "GaussianProcess" else (
                np.array([sur._model.predict(self._X_train[i:i+1])[0]]),
                np.array([0.0])
            )
            true_t = self._y_train[i]
            if self.log_transform:
                err = np.exp(float(pred_t[0])) - np.exp(true_t)
            else:
                err = float(pred_t[0]) - true_t
            errors.append(err)
        return float(np.sqrt(np.mean(np.array(errors) ** 2)))

    def __repr__(self) -> str:
        n = len(self._y_train) if self._y_train is not None else 0
        return (
            f"MLSurrogate(target='{self.target_name}', "
            f"model={self._model_type}, n_train={n}, "
            f"log_transform={self.log_transform})"
        )

    # ------------------------------------------------------------------
    # Private fitting helpers
    # ------------------------------------------------------------------

    def _fit_gp(self, X_scaled: np.ndarray, y_fit: np.ndarray):
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import (
                Matern, RBF, WhiteKernel, ConstantKernel,
            )

            # ARD uses per-feature length scales (good for N >> d).
            # Isotropic uses a single shared length scale (better for N ~ d).
            ls_init   = np.ones(X_scaled.shape[1]) if self.ard else 1.0
            ls_bounds = (1e-2, 1e2)

            if self.kernel_type == "matern":
                kernel = (
                    ConstantKernel(1.0, (1e-3, 1e3))
                    * Matern(length_scale=ls_init,
                             length_scale_bounds=ls_bounds, nu=1.5)
                    + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-6, 0.5))
                )
            else:
                kernel = (
                    ConstantKernel(1.0, (1e-3, 1e3))
                    * RBF(length_scale=ls_init,
                          length_scale_bounds=ls_bounds)
                    + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-6, 0.5))
                )

            gp = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=8,
                normalize_y=True,
                random_state=42,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp.fit(X_scaled, y_fit)

            self._model      = gp
            self._model_type = "GaussianProcess"

        except Exception as exc:
            warnings.warn(
                f"GP fitting failed ({exc}); falling back to RandomForest.",
                RuntimeWarning,
            )
            self._fit_rf(X_scaled, y_fit)

    def _fit_rf(self, X_scaled: np.ndarray, y_fit: np.ndarray):
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
        )
        rf.fit(X_scaled, y_fit)
        self._model      = rf
        self._model_type = "RandomForest"
