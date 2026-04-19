"""
thermoelectric_cascade.ml
=========================
ML surrogate sub-package.

When a cascade layer requires an ab-initio calculation, this sub-package
provides the local ML backends used by the package.

Two layers are covered:

  Layer 1 — band gap
    build_bandgap_model() → Materials Project lookup backend.

  Layer 3 — lattice thermal conductivity (SCPH + phonon BTE)
    build_kappa_L_model() → MLSurrogate trained on 28 experimental κ_L
    values across 10 chalcogenide/related compounds; predicts κ_L(T) from
    composition + structure + Debye–Grüneisen features.

The Gaussian Process models return both a mean prediction and a 1-σ
uncertainty estimate, which flows into the Layer-6 Monte Carlo UQ.

Usage
-----
>>> from thermoelectric_cascade import Cascade, Material
>>> mat = Material.from_paper()
>>> cas = Cascade(mat, use_ml=True)    # activates the local ML-backed layers
>>> result = cas.run()

Or build models manually:

>>> from thermoelectric_cascade.ml import build_kappa_L_model
>>> model = build_kappa_L_model()
>>> from thermoelectric_cascade.ml.features import phonon_features
>>> import numpy as np
>>> feat = phonon_features(mat, T=700.0)
>>> mean, std = model.predict_scalar(feat)
>>> print(f"κ_L(700 K) = {mean:.3f} ± {std:.3f} W/m/K")
"""

from .models import MLSurrogate, MLPrediction
from .features import phonon_features
from .layer_models import build_kappa_L_model, build_bandgap_model

__all__ = [
    "MLSurrogate",
    "MLPrediction",
    "phonon_features",
    "build_kappa_L_model",
    "build_bandgap_model",
]
