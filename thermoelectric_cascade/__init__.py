"""
thermoelectric_cascade
======================
Multi-fidelity ZT prediction and high-throughput screening for
vacancy-containing chalcogenides, following the workflow of
Xi et al., J. Am. Chem. Soc. 2018, 140, 10785–10793.

The package has two modes of operation:

  Single-material evaluation
  --------------------------
  Supply any Material descriptor and run the full 8-layer cascade to
  obtain ZT(T) with Monte Carlo uncertainty quantification.

  >>> from thermoelectric_cascade import Cascade, Material
  >>> mat = Material.from_paper()          # Cd1.6Cu3.4In3Te8 (Xi 2018 best)
  >>> cas = Cascade(mat)
  >>> result = cas.run(T_range=(300, 900))
  >>> result.plot()

  High-throughput screening
  -------------------------
  Feed the full VCC library from the paper and let the four-stage
  pipeline (band gap → mass → power factor → full cascade) rank
  compounds by ZT, mirroring the structure of the Xi et al. discovery
  workflow.

  >>> from thermoelectric_cascade import VCCScreener
  >>> from thermoelectric_cascade.data.vcc_library import build_vcc_library
  >>> screener = VCCScreener(build_vcc_library())
  >>> report = screener.screen()
  >>> print(report.summary())
  >>> report.top(5)          # returns list of MaterialScreenResult

Architecture
------------
  Tier 1 — Surrogate models
    Physics-informed analytical models covering all VCC compounds in the
    Xi et al. 2018 screening set plus ternary chalcopyrite references.

  Tier 2 — ML surrogates (thermoelectric_cascade.ml)
    GP regression models trained on built-in literature datasets that
    replace the expensive local layers:
      Layer 1 band gap → build_bandgap_model()
      Layer 3 (SCPH + phonon BTE κ_L) → build_kappa_L_model()
    Activated via Cascade(mat, use_ml=True).

  Tier 3 — Real-data interfaces
    Drop-in replacements for surrogates that accept actual DFT / DMFT /
    SCPH outputs (see thermoelectric_cascade.interfaces).

  Tier 4 — Cascade orchestration + UQ + device model
    Self-consistent e-ph loop, Monte Carlo UQ with Sobol indices,
    1-D FEM device model.

  Tier 4 — HTP screening
    VCCScreener implements the four-stage Xi et al. 2018 workflow and
    accepts any list of Material objects.
"""

from .cascade.runner import Cascade
from .cascade.material import Material
from .cascade.result import CascadeResult
from .screening.screener import VCCScreener, ScreeningReport, MaterialScreenResult
from .ml import MLSurrogate, build_kappa_L_model, build_bandgap_model

__version__ = "0.3.0"
__all__ = [
    "Cascade",
    "Material",
    "CascadeResult",
    "VCCScreener",
    "ScreeningReport",
    "MaterialScreenResult",
    "MLSurrogate",
    "build_kappa_L_model",
    "build_bandgap_model",
]
