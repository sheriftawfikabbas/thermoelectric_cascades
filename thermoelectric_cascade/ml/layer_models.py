"""
ml.layer_models
===============
Factory functions that build the local Layer 1 and Layer 3 backends.

build_kappa_L_model()   → Layer 3 κ_L(T) surrogate  (GP, always available)
build_bandgap_model()   → Layer 1 band_gap_dft lookup via Materials Project

band-gap backend
----------------
  Layer 1 now uses Materials Project summary data only.
  No local band-gap ML, GNN inference, or GP fallback remains.

κ_L surrogate
-------------
  Always uses the GP trained on 33 (material, T) pairs.
  log-transform applied; LOO-CV RMSE = 0.37 W/m/K, R² = 0.989.
"""

from __future__ import annotations

import logging
import os

from .models import MLSurrogate
from .datasets import kappa_L_dataset


logger = logging.getLogger(__name__)


def build_kappa_L_model() -> MLSurrogate:
    """
    Build and return the Layer-3 κ_L(T) ML surrogate.

    Replaces the Slack formula for materials where a SCPH + phonon-BTE
    (ShengBTE / ALAMODE) calculation would otherwise be required.

    Training data: 28 (material, T) pairs from 10 chalcogenide and
    related compounds spanning κ_L = 0.23–18 W/m/K over 300–1000 K.

    Feature vector (9-d, from phonon_features):
      avg_mass, std_mass, n_atoms, vol/atom, θ_D, γ, Γ_K, T/θ_D, near_inst.

    Returns
    -------
    MLSurrogate (GaussianProcess, log_transform=True)
      .predict(X) → MLPrediction with .mean and .std in W/m/K
    """
    X, y = kappa_L_dataset()
    model = MLSurrogate(target_name="kappa_L", log_transform=True)
    model.fit(X, y)
    return model


def build_bandgap_model():
    """
    Build and return the Layer-1 band-gap backend.

    Layer 1 now relies on Materials Project summary data only. The
    returned backend exposes ``predict_from_material(material)`` and
    supplies the static gap passed into Fan-Migdal renormalisation.

    Returns
    -------
    MaterialsProjectBandgap
    """
    if not os.getenv("MP_API_KEY"):
        raise RuntimeError(
            "Layer 1 requires Materials Project access. Set MP_API_KEY to "
            "build the band-gap backend."
        )

    from ..interfaces.materials_project import MaterialsProjectBandgap

    model = MaterialsProjectBandgap()
    logger.info("Layer 1 Materials Project band-gap lookup active (%s)", model)
    return model
