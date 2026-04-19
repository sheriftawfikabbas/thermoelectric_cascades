"""
ml.features
===========
Feature extraction from Material objects (or Material-like namespaces)
for the κ_L ML surrogate model.

phonon_features(material, T)  → 9-d array  for the κ_L model      (Layer 3)

Both functions accept any object with the required attributes
(duck typing), so they work with real Material instances and with
the SimpleNamespace wrappers used internally by the dataset builder.
"""

from __future__ import annotations

import numpy as np

ATOMIC_MASSES: dict[str, float] = {
    "Cu": 63.55,  "Ag": 107.87, "Au": 196.97,
    "Zn": 65.38,  "Cd": 112.41, "Hg": 200.59,
    "Al": 26.98,  "Ga": 69.72,  "In": 114.82, "Tl": 204.38,
    "Si": 28.09,  "Ge": 72.63,  "Sn": 118.71, "Pb": 207.20,
    "As": 74.92,  "Sb": 121.76, "Bi": 208.98,
    "S":  32.06,  "Se": 78.96,  "Te": 127.60,
    "Cr": 52.00,  "Mn": 54.94,  "Fe": 55.85,  "Co": 58.93,
    "Ni": 58.69,  "Ti": 47.87,
}


def _weighted_stats(
    composition: dict,
    lookup: dict,
    default: float,
) -> tuple[float, float]:
    """Weighted mean and weighted std of a property over site fractions."""
    total = sum(composition.values())
    if total == 0.0:
        return default, 0.0
    fracs = {el: v / total for el, v in composition.items()}
    vals = [lookup.get(el, default) for el in fracs]
    mean = sum(f * v for f, v in zip(fracs.values(), vals))
    var  = sum(f * (v - mean) ** 2 for f, v in zip(fracs.values(), vals))
    return mean, float(np.sqrt(var))


def _klemens_gamma(composition: dict) -> float:
    """
    Klemens mass-fluctuation disorder scattering parameter Γ.

    Γ = Σ_i  f_i (Δm_i / m_avg)²

    Inlined here to avoid a circular import with surrogates.phonon.
    """
    total = sum(composition.values())
    if total == 0.0:
        return 0.0
    fracs = {el: v / total for el, v in composition.items()}
    m_avg = sum(fracs[el] * ATOMIC_MASSES.get(el, 100.0) for el in fracs)
    return sum(
        f * ((ATOMIC_MASSES.get(el, 100.0) - m_avg) / m_avg) ** 2
        for el, f in fracs.items()
    )


# ---------------------------------------------------------------------------
# Public feature functions
# ---------------------------------------------------------------------------

def phonon_features(material, T: float) -> np.ndarray:
    """
    9-dimensional feature vector for the κ_L ML model (Layer 3).

    The temperature dependence is encoded via the reduced temperature
    T / θ_D, so a single model covers the full operating range.

    Components
    ----------
    0  avg_atomic_mass          (amu, from composition)
    1  std_atomic_mass
    2  n_atoms                  (per primitive cell)
    3  volume_per_atom          (Å³)
    4  debye_temperature        (K)
    5  gruneisen_parameter      γ
    6  klemens_gamma            Γ (mass-fluctuation disorder parameter)
    7  T / debye_temperature    reduced temperature
    8  is_near_instability      (0 or 1)
    """
    mas_mean, mas_std = _weighted_stats(material.composition, ATOMIC_MASSES, 100.0)
    gamma_k = _klemens_gamma(material.composition)

    return np.array([
        mas_mean,
        mas_std,
        float(material.n_atoms),
        material.volume / material.n_atoms,
        float(material.debye_temperature),
        float(material.gruneisen_parameter),
        gamma_k,
        float(T) / float(material.debye_temperature),
        float(material.is_near_instability),
    ], dtype=float)
