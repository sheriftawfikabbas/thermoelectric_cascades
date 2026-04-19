"""
thermoelectric_cascade.cascades
================================
Two clearly distinct cascade implementations:

  xi2018
  ------
  ``cascades.xi2018.XiOriginalCascade``

  A faithful, self-contained reproduction of the Xi et al. JACS 2018
  two-filter screening workflow.  It uses only quantities that were
  available in that paper — the DFT-GGA band gap and the Slack-formula
  thermal conductivity — and requires no ML or ab-initio calculations
  beyond those already encoded in the Material descriptor.

  Inputs required: material.band_gap_dft, material.avg_atomic_mass,
  material.debye_temperature, material.gruneisen_parameter,
  material.m_h_eff, material.carrier_conc_opt.

  llm_assembled
  -------------
  ``cascades.llm_assembled.LLM1Cascade``

  The LLM1 eight-layer ab-initio-free cascade whose architecture was generated
  by a large language model (LLM).  It replaces the two computationally
  expensive ab-initio steps (cDFPT band-gap, SCPH phonon-BTE) with
  a Materials Project lookup for Layer 1 and an ML surrogate for Layer 3:

    Layer 1 (band gap) → Materials Project summary lookup
    Layer 3 (κ_L)     → Gaussian-process regressor (Matérn-1.5,
                         log-transform, trained on 28 lit. data points).

  The remaining six layers are physics-based analytical models that do
  not require any calculation beyond evaluating a closed-form expression.
  No DFT, DMFT, or SCPH runs are needed.

  llm2_alternative
  ----------------
  ``cascades.llm2_alternative.LLM2Cascade``

  An alternative LLM-generated cascade that uses the *same* input data source
  as LLM1 (Materials Project band gaps when ``use_ml=True``) but replaces
  every physics surrogate with an independent model:

    Layer 1 (band gap) → O'Donnell–Chen Bose-Einstein renormalisation
                         (no zero-point term; E_g(0) exact at T=0)
    Layer 2 (transport) → Acoustic-phonon BTE (r = -1/2), no DMFT Z_qp
    Layer 3 (κ_L)       → Debye-Callaway integral (parameter-free)

  Layers 4–8 are identical to LLM1.

Usage
-----
>>> from thermoelectric_cascade.cascades import XiOriginalCascade, LLM1Cascade, LLM2Cascade
>>> from thermoelectric_cascade import Material
>>> mat = Material.from_paper()
>>>
>>> # Xi 2018 original two-filter workflow
>>> xi = XiOriginalCascade(mat)
>>> print(xi.estimate_ZT(T=700))
>>>
>>> # LLM1 8-layer ab-initio-free cascade
>>> llm1 = LLM1Cascade(mat)
>>> result = llm1.run(T_range=(300, 900))
>>> result.plot()
>>>
>>> # LLM2 alternative cascade (same inputs, different physics)
>>> llm2 = LLM2Cascade(mat, use_ml=False)
>>> result2 = llm2.run(T_range=(300, 900))
>>> result2.plot()
"""

from .xi2018.runner            import XiOriginalCascade
from .llm_assembled.runner     import LLM1Cascade, LLMAssembledCascade
from .llm2_alternative.runner  import LLM2Cascade

__all__ = ["XiOriginalCascade", "LLM1Cascade", "LLMAssembledCascade", "LLM2Cascade"]
