"""
cascades.xi2018
===============
Self-contained reproduction of the Xi et al. JACS 2018 thermoelectric
discovery workflow.

This sub-package implements exactly — and only — what Xi et al. did:
  1. Band-gap filter:           E_g(DFT-GGA) > 0.1 eV
  2. Atomic-mass filter:        M_avg > 80 amu
  3. Power-factor estimate:     Boltzmann transport (parabolic band,
                                 constant relaxation time)
  4. Thermal conductivity:      Slack formula (analytic, no phonon BTE)
  5. ZT = S² σ T / (κ_e + κ_L)

No ML, no self-consistent loop, no Monte Carlo UQ, no FEM device model.
All inputs are taken directly from the Material descriptor — values that
are either tabulated in the paper or require only a single DFT-GGA run.

The sole public class is ``XiOriginalCascade``.
"""

from .runner import XiOriginalCascade

__all__ = ["XiOriginalCascade"]
