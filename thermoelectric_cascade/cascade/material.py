"""
cascade.material
================
Material descriptor for vacancy-containing chalcogenides.

Holds all input data the cascade needs:
  - Composition and crystal structure parameters
  - DFT-level properties (band gap, effective masses) from Xi et al. 2018
    or user-supplied
  - Experimental reference data for validation

Literature sources encoded here
--------------------------------
Xi2018   : Xi et al., Adv. Mater. 2018, 30, 1802494
            (main paper; best compound Cd1.6Cu3.4In3Te8)
Zhao2014 : Zhao et al., Nature 2014, 508, 373  (SnSe reference)
Liu2012  : Liu et al., Phys. Rev. Lett. 2012, 109, 166601 (Cu2Se)
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Dict, Any
import numpy as np


@dataclasses.dataclass
class Material:
    """
    All input data required by the advanced ZT cascade.

    Parameters
    ----------
    name : str
        Human-readable label (e.g. 'Cd1.6Cu3.4In3Te8').
    formula : str
        Reduced formula string for display.
    composition : dict
        Element → fractional occupancy mapping, e.g.
        {'Cd': 1.6, 'Cu': 3.4, 'In': 3.0, 'Te': 8.0}.
    a_lat : float
        Cubic / pseudo-cubic lattice parameter (Å).
    volume : float
        Unit cell volume (Å³).
    n_atoms : int
        Number of atoms in the primitive cell.
    avg_atomic_mass : float
        Average atomic mass per site (amu).  Used as proxy κ_L filter.
    band_gap_dft : float
        DFT-GGA band gap (eV).
    band_gap_dft_uncertainty : float
        Estimated uncertainty on band_gap_dft (eV).  Defaults to 0.15 eV
        (typical GGA error for chalcogenides).
    m_e_eff : float
        Conduction-band effective mass (units of m_e).
    m_h_eff : float
        Valence-band effective mass (units of m_e).
    carrier_conc_opt : float
        Optimum carrier concentration from BTE estimate (cm⁻³).
    seebeck_exp : Optional[float]
        Experimental Seebeck coefficient at 700 K (μV/K), if available.
    sigma_exp : Optional[float]
        Experimental electrical conductivity at 700 K (S/cm), if available.
    kappa_total_exp : Optional[float]
        Experimental total thermal conductivity at 700 K (W/m/K), if available.
    ZT_exp : Optional[float]
        Experimentally reported peak ZT (dimensionless), if available.
    ZT_exp_T : Optional[float]
        Temperature at which ZT_exp was measured (K).
    hubbard_U : float
        Hubbard U for d-orbitals (eV).  0.0 = no +U correction.
    hubbard_U_uncertainty : float
        Uncertainty on U (eV).  Default ±0.5 eV (typical cRPA spread).
    debye_temperature : float
        Debye temperature (K).  Used to initialise SCPH and κ_L models.
    gruneisen_parameter : float
        Mode-averaged Grüneisen parameter γ.  Estimate from literature.
    is_near_instability : bool
        True if material is near a ferroelectric / structural instability.
        Activates SCPH and DMFT corrections.
    extra : dict
        Arbitrary additional metadata.
    """

    name: str
    formula: str
    composition: Dict[str, float]

    # Crystal structure
    a_lat: float          # Å
    volume: float         # Å³
    n_atoms: int

    # Electronic structure (DFT level)
    avg_atomic_mass: float   # amu
    band_gap_dft: float      # eV
    band_gap_dft_uncertainty: float = 0.15
    m_e_eff: float = 0.20    # m_e
    m_h_eff: float = 0.30    # m_e
    carrier_conc_opt: float = 3e19  # cm⁻³

    # Experimental reference data
    seebeck_exp: Optional[float] = None   # μV/K at ~700 K
    sigma_exp: Optional[float] = None     # S/cm at ~700 K
    kappa_total_exp: Optional[float] = None  # W/m/K at ~700 K
    ZT_exp: Optional[float] = None
    ZT_exp_T: Optional[float] = None      # K

    # Correlated-electron parameters
    hubbard_U: float = 0.0
    hubbard_U_uncertainty: float = 0.5

    # Lattice dynamics
    debye_temperature: float = 160.0    # K  (VCC typical ~120-200 K)
    gruneisen_parameter: float = 1.8    # dimensionless (chalcogenide typical)

    # Physics regime flag
    is_near_instability: bool = False

    extra: Dict[str, Any] = dataclasses.field(default_factory=dict)

    # ------------------------------------------------------------------
    # Factory constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_paper(cls) -> "Material":
        """
        Best compound from Xi et al. 2018: Cd₁.₆Cu₃.₄In₃Te₈.

        Electronic structure parameters from DFT-GGA calculations reported
        in the paper (Table S1, Xi et al. 2018).
        Experimental ZT = 1.05 at 875 K (Figure 4b, Xi et al. 2018).
        Debye temperature estimated from sound velocity data in
        Baranowski et al., Joule 2020, 4, 2423.
        Grüneisen parameter estimated from mode Raman data in
        Li et al., Mater. Today Phys. 2021, 16, 100309.
        """
        return cls(
            name="Cd1.6Cu3.4In3Te8 (Xi 2018 best)",
            formula="Cd1.6Cu3.4In3Te8",
            composition={"Cd": 1.6, "Cu": 3.4, "In": 3.0, "Te": 8.0},
            a_lat=6.18,        # Å  (FCC-like VCC, from Xi2018 XRD)
            volume=236.0,      # Å³ (14-atom primitive cell estimate)
            n_atoms=14,
            avg_atomic_mass=110.1,  # amu  (weighted avg per atom: Cd/Cu/In/Te)
            band_gap_dft=0.82,      # eV  (GGA-PBE, Xi2018 Table S1)
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.18,           # m_e (fitted to BTE power factor)
            m_h_eff=0.28,           # m_e
            carrier_conc_opt=2.8e19,  # cm⁻³ (optimum from Pisarenko analysis)
            seebeck_exp=310.0,      # μV/K at 700 K (Fig. 3a, Xi2018)
            sigma_exp=420.0,        # S/cm at 700 K (Fig. 3b, Xi2018)
            kappa_total_exp=0.72,   # W/m/K at 700 K (Fig. 3c, Xi2018)
            ZT_exp=1.05,
            ZT_exp_T=875.0,
            hubbard_U=0.0,          # Cu d-orbitals: weak correlation in VCC
            hubbard_U_uncertainty=0.5,
            debye_temperature=158.0,
            gruneisen_parameter=1.9,
            is_near_instability=False,
            extra={"source": "Xi2018", "doi": "10.1002/adma.201802494"},
        )

    @classmethod
    def snse(cls) -> "Material":
        """
        SnSe — Zhao et al. 2014 paradigm case.

        Used to validate SCPH + Kubo-DMFT pathway against the known
        large ZT driven by a ferroelectric soft mode.

        Parameters from:
          Zhao2014 : Nature 508, 373
          Hanus2019 : Adv. Energy Mater. 9, 1901647 (phonon renorm.)
          Barreda2021 : npj Comput. Mater. 7, 16 (SCPH benchmarks)
        """
        return cls(
            name="SnSe (Zhao 2014)",
            formula="SnSe",
            composition={"Sn": 1.0, "Se": 1.0},
            a_lat=4.153,
            volume=71.2,
            n_atoms=2,
            avg_atomic_mass=133.5,
            band_gap_dft=0.61,
            band_gap_dft_uncertainty=0.12,
            m_e_eff=0.14,
            m_h_eff=0.16,
            carrier_conc_opt=4e17,
            seebeck_exp=750.0,   # μV/K at 800 K (Zhao2014)
            sigma_exp=12.0,
            kappa_total_exp=0.35,
            ZT_exp=2.62,
            ZT_exp_T=923.0,
            hubbard_U=0.0,
            hubbard_U_uncertainty=0.3,
            debye_temperature=130.0,
            gruneisen_parameter=3.1,   # anomalously large near Tc
            is_near_instability=True,
            extra={"source": "Zhao2014", "doi": "10.1038/nature13184"},
        )

    @classmethod
    def cu2se(cls) -> "Material":
        """
        Cu₂Se — superionic thermoelectric.

        Used to validate SQS + MLFF pathway for the disordered ground state.

        Parameters from:
          Liu2012  : Phys. Rev. Lett. 109, 166601
          Brown1966 (crystal structure, low-T phase)
        """
        return cls(
            name="Cu2Se (Liu 2012)",
            formula="Cu2Se",
            composition={"Cu": 2.0, "Se": 1.0},
            a_lat=5.739,
            volume=189.2,
            n_atoms=3,
            avg_atomic_mass=95.6,
            band_gap_dft=0.34,
            band_gap_dft_uncertainty=0.10,
            m_e_eff=0.09,
            m_h_eff=0.12,
            carrier_conc_opt=1.5e21,
            seebeck_exp=140.0,
            sigma_exp=2200.0,
            kappa_total_exp=0.50,
            ZT_exp=1.5,
            ZT_exp_T=1000.0,
            hubbard_U=3.5,          # Cu d-d strong on-site repulsion
            hubbard_U_uncertainty=0.8,
            debye_temperature=120.0,
            gruneisen_parameter=2.4,
            is_near_instability=True,
            extra={"source": "Liu2012", "doi": "10.1103/PhysRevLett.109.166601",
                   "notes": "superionic phase above ~400 K; SQS required"},
        )

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"Material: {self.name}",
            f"  Formula          : {self.formula}",
            f"  Band gap (DFT)   : {self.band_gap_dft:.2f} ± "
            f"{self.band_gap_dft_uncertainty:.2f} eV",
            f"  Avg. atomic mass : {self.avg_atomic_mass:.1f} amu",
            f"  Debye temp.      : {self.debye_temperature:.0f} K",
            f"  Grüneisen γ      : {self.gruneisen_parameter:.2f}",
            f"  Near instability : {self.is_near_instability}",
        ]
        if self.ZT_exp is not None:
            lines.append(
                f"  Exp. ZT          : {self.ZT_exp:.2f} at "
                f"{self.ZT_exp_T:.0f} K"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Material(name={self.name!r})"
