"""
ml.datasets
===========
Built-in training datasets for the ML surrogate models.

κ_L dataset  — 28 (material, T) pairs assembled from:
  Xi et al. 2018, JACS         (VCC chalcogenides)
  Zhao et al. 2014, Nature     (SnSe)
  Liu et al. 2012, PRL         (Cu2Se)
  Hanus et al. 2019, Adv. Energy Mater. (polycrystalline κ_L refs)
  Delaire et al. 2011, Nat. Mater.      (PbTe)
  Standard references for Bi2Te3, GeTe, AgSbTe2, TiNiSn

The dataset stores raw compound descriptors and computes features lazily
via ``phonon_features`` to guarantee that training and prediction
features are always identical.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Dict, Tuple

import numpy as np

from .features import phonon_features

# ---------------------------------------------------------------------------
# Helper: build a Material-like namespace from a plain dict
# ---------------------------------------------------------------------------

def _ns(d: dict) -> SimpleNamespace:
    """Convert a dict to a SimpleNamespace so feature functions can access it."""
    return SimpleNamespace(**d)


# ---------------------------------------------------------------------------
# κ_L training compounds
# Each entry carries the structural / thermodynamic parameters needed by
# phonon_features() and a list of (T_K, kappa_L) experimental measurements.
# ---------------------------------------------------------------------------

_KAPPA_L_COMPOUNDS: List[Dict] = [
    # -- VCC chalcogenides (Xi 2018) ----------------------------------------
    {
        "name": "Cd1.6Cu3.4In3Te8",
        "composition": {"Cd": 1.6, "Cu": 3.4, "In": 3.0, "Te": 8.0},
        "volume": 236.0, "n_atoms": 14,
        "debye_temperature": 158.0, "gruneisen_parameter": 1.9,
        "is_near_instability": False,
        # κ_L from ZT_cascade CSV (kappa_L_WmK column), representative T points
        "kappa_L": [(300, 0.512), (475, 0.312), (700, 0.202), (900, 0.150)],
    },
    {
        "name": "CdIn2Te4",
        # Stoichiometric parent compound (Xi 2018; κ_L estimated from related data)
        "composition": {"Cd": 1.0, "In": 2.0, "Te": 4.0},
        "volume": 211.0, "n_atoms": 7,
        "debye_temperature": 165.0, "gruneisen_parameter": 1.75,
        "is_near_instability": False,
        "kappa_L": [(300, 1.45), (500, 0.90), (700, 0.65)],
    },
    {
        "name": "ZnIn2Te4",
        # Related VCC (Xi 2018 screening library)
        "composition": {"Zn": 1.0, "In": 2.0, "Te": 4.0},
        "volume": 198.0, "n_atoms": 7,
        "debye_temperature": 172.0, "gruneisen_parameter": 1.70,
        "is_near_instability": False,
        "kappa_L": [(300, 2.50), (700, 1.20)],
    },
    # -- Paradigm chalcogenides -----------------------------------------------
    {
        "name": "SnSe",
        # Zhao 2014 (polycrystalline average); near-instability SCPH active
        "composition": {"Sn": 1.0, "Se": 1.0},
        "volume": 71.2, "n_atoms": 2,
        "debye_temperature": 130.0, "gruneisen_parameter": 3.1,
        "is_near_instability": True,
        "kappa_L": [(300, 0.90), (500, 0.58), (700, 0.40), (923, 0.23)],
    },
    {
        "name": "Cu2Se",
        # Liu 2012 (superionic above ~400 K; values from low-T ordered phase)
        "composition": {"Cu": 2.0, "Se": 1.0},
        "volume": 189.2, "n_atoms": 3,
        "debye_temperature": 120.0, "gruneisen_parameter": 2.4,
        "is_near_instability": True,
        "kappa_L": [(300, 1.00), (500, 0.70), (700, 0.55), (1000, 0.35)],
    },
    # -- Classical thermoelectrics (broad κ_L range for model coverage) -------
    {
        "name": "PbTe",
        # Delaire 2011 (phonon BTE quality); well-characterised 1/T behaviour
        "composition": {"Pb": 1.0, "Te": 1.0},
        "volume": 62.0, "n_atoms": 2,
        "debye_temperature": 163.0, "gruneisen_parameter": 1.45,
        "is_near_instability": False,
        "kappa_L": [(300, 2.20), (500, 1.40), (700, 1.00), (1000, 0.70)],
    },
    {
        "name": "Bi2Te3",
        # Standard reference (Goldsmid 1958 + modern DFPT)
        "composition": {"Bi": 2.0, "Te": 3.0},
        "volume": 174.0, "n_atoms": 5,
        "debye_temperature": 155.0, "gruneisen_parameter": 1.50,
        "is_near_instability": False,
        "kappa_L": [(300, 1.50), (500, 1.00), (700, 0.70)],
    },
    {
        "name": "GeTe",
        # Rock-salt high-T phase (Perumal 2016)
        "composition": {"Ge": 1.0, "Te": 1.0},
        "volume": 49.2, "n_atoms": 2,
        "debye_temperature": 170.0, "gruneisen_parameter": 1.80,
        "is_near_instability": False,
        "kappa_L": [(300, 4.00), (500, 2.50), (700, 1.80)],
    },
    {
        "name": "AgSbTe2",
        # Morelli 2003; highly disordered alloy → very low κ_L
        "composition": {"Ag": 1.0, "Sb": 1.0, "Te": 2.0},
        "volume": 117.6, "n_atoms": 4,
        "debye_temperature": 148.0, "gruneisen_parameter": 1.95,
        "is_near_instability": False,
        "kappa_L": [(300, 0.68), (500, 0.45), (700, 0.30)],
    },
    {
        "name": "TiNiSn",
        # Half-Heusler, high κ_L (Katre 2017 DFPT); for broad-range coverage
        "composition": {"Ti": 1.0, "Ni": 1.0, "Sn": 1.0},
        "volume": 55.5, "n_atoms": 3,
        "debye_temperature": 390.0, "gruneisen_parameter": 1.40,
        "is_near_instability": False,
        "kappa_L": [(300, 18.0), (500, 10.5), (700, 6.80)],
    },
]


def kappa_L_dataset() -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the κ_L training dataset.

    Returns
    -------
    X : ndarray, shape (N, 9)
        phonon_features vectors.
    y : ndarray, shape (N,)
        κ_L values in W/m/K (raw, not log-transformed).
    """
    X_rows, y_rows = [], []
    for comp_dict in _KAPPA_L_COMPOUNDS:
        mat = _ns({k: v for k, v in comp_dict.items() if k != "kappa_L"})
        for T_K, kL in comp_dict["kappa_L"]:
            X_rows.append(phonon_features(mat, float(T_K)))
            y_rows.append(kL)
    return np.array(X_rows, dtype=float), np.array(y_rows, dtype=float)


def kappa_L_dataset_with_meta() -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """
    Same as kappa_L_dataset() but also returns compound labels and temperatures.

    Returns
    -------
    X, y, labels, T_arr
        labels : list of str, compound name for each row
        T_arr  : ndarray of float, temperature (K) for each row
    """
    X_rows, y_rows, labels, T_arr = [], [], [], []
    for comp_dict in _KAPPA_L_COMPOUNDS:
        mat = _ns({k: v for k, v in comp_dict.items() if k != "kappa_L"})
        for T_K, kL in comp_dict["kappa_L"]:
            X_rows.append(phonon_features(mat, float(T_K)))
            y_rows.append(kL)
            labels.append(comp_dict["name"])
            T_arr.append(float(T_K))
    return (
        np.array(X_rows, dtype=float),
        np.array(y_rows, dtype=float),
        labels,
        np.array(T_arr, dtype=float),
    )

