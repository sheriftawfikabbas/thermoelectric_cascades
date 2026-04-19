"""
data.vcc_library
================
Material library for the VCC screening set from Xi et al.,
J. Am. Chem. Soc. 2018, 140, 10785–10793.

The paper started from 82,412 MIP entries, ran automated DFT on 214
diamond-like chalcogenides, filtered to 161 by band gap (E_g > 0.1 eV),
then ranked by power factor at 700 K before experimental verification.

This module provides Material descriptors for:
  - 12 stoichiometric IIB-IIIA₂-VIA₄ VCCs (Te- and Se-based)
  - 3 Cu-intercalated Cd₂₋ₓCu₃₊ₓIn₃Te₈ compounds (x = 0, 0.2, 0.4)
  - 4 ternary chalcopyrite references (I-III-VI₂)

Structural parameters
---------------------
All VCC compounds share the defect-chalcopyrite (I-4) crystal structure with
an FCC Te/Se anion sublattice.  Lattice parameters are estimated from ICSD
entries and the VCA rule; volumes are scaled from the a_lat.

  Te-based VCCs  a_lat ≈ 6.0–6.3 Å,  V/atom ≈ 16–18 Å³
  Se-based VCCs  a_lat ≈ 5.6–5.9 Å,  V/atom ≈ 13–15 Å³

Electronic parameters
---------------------
DFT-GGA band gaps are estimated from the trends visible in Figure 2b of
Xi et al. 2018 and supplementary GGA calculations in the same group's earlier
papers (refs 63–65 in Xi 2018).  Effective masses are estimated from band
curvatures reported for analogous compounds (CuInTe₂, CdTe).

Debye temperatures and Grüneisen parameters
--------------------------------------------
θ_D is estimated from the speed-of-sound / elastic constant data available
for the closest binary chalcogenides.  γ is estimated from Raman mode
anharmonicity data following the same approach as Xi et al. 2018 SI.

Usage
-----
>>> from thermoelectric_cascade.data.vcc_library import build_vcc_library
>>> library = build_vcc_library()
>>> for m in library:
...     print(m.name, m.band_gap_dft, m.avg_atomic_mass)
"""

from __future__ import annotations
from ..cascade.material import Material


# ---------------------------------------------------------------------------
# Average atomic mass helper (cross-checks the hardcoded values below)
# ---------------------------------------------------------------------------

_MASSES = {
    "Cd": 112.41, "Cu": 63.55,  "In": 114.82, "Te": 127.60,
    "Zn": 65.38,  "Hg": 200.59, "Ga": 69.72,  "Se": 78.96,
    "S":  32.06,  "Ag": 107.87, "Sn": 118.71,
}


def _avg_mass(composition: dict) -> float:
    total = sum(composition.values())
    return sum(_MASSES[el] * v / total for el, v in composition.items())


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_vcc_library() -> list:
    """
    Return the full VCC screening library as a list of Material objects.

    Order mirrors the paper's screening priority: stoichiometric VCCs
    (heaviest-anion first, so Te before Se), then the Cu-intercalated
    optimization series, then chalcopyrite references.
    """
    return (
        _telluride_vccs()
        + _selenide_vccs()
        + _cu_intercalated_series()
        + _chalcopyrite_references()
    )


# ---------------------------------------------------------------------------
# Stoichiometric IIB-IIIA₂-VIA₄ telluride VCCs
# ---------------------------------------------------------------------------

def _telluride_vccs() -> list:
    """
    Six IIB-IIIA₂-Te₄ compounds.  All have 7 atoms per formula unit
    (primitive cell of the defect-chalcopyrite structure).

    DFT E_g values are GGA-PBE estimates from Xi et al. 2018 Figure 2b
    and related group papers; effective masses from band-curvature fits
    in the same reference set.
    """
    # Lattice and volume for the 7-atom primitive cell.
    # Te VCCs: a_lat ~ 6.0–6.3 Å.  Volume from a_lat³/4 × 2 (FCC packing).
    # Debye T and Grüneisen estimated from Raman + elastic data (see SI).

    return [
        # ── CdIn₂Te₄ ── highlighted in Fig 2b; parent of best compound ──
        Material(
            name="CdIn2Te4",
            formula="CdIn2Te4",
            composition={"Cd": 1.0, "In": 2.0, "Te": 4.0},
            a_lat=6.165,
            volume=118.0,       # Å³, 7-atom primitive cell
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Cd": 1, "In": 2, "Te": 4}), 1),
            band_gap_dft=0.88,           # eV, GGA-PBE (Xi2018 Fig 2b)
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.19,
            m_h_eff=0.27,
            carrier_conc_opt=3.0e19,     # cm⁻³, BTE optimum estimate
            debye_temperature=140.0,     # K
            gruneisen_parameter=1.75,
            is_near_instability=False,
            extra={
                "anion": "Te", "cation_IIB": "Cd", "cation_IIIA": "In",
                "source": "Xi2018", "highlighted": True,
                "note": "stoichiometric parent; σ limited by high V_f(Cd)",
            },
        ),

        # ── ZnIn₂Te₄ ── highlighted in Fig 2b ──
        Material(
            name="ZnIn2Te4",
            formula="ZnIn2Te4",
            composition={"Zn": 1.0, "In": 2.0, "Te": 4.0},
            a_lat=6.10,
            volume=115.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Zn": 1, "In": 2, "Te": 4}), 1),
            band_gap_dft=0.98,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.21,
            m_h_eff=0.30,
            carrier_conc_opt=3.0e19,
            debye_temperature=155.0,
            gruneisen_parameter=1.65,
            is_near_instability=False,
            extra={
                "anion": "Te", "cation_IIB": "Zn", "cation_IIIA": "In",
                "source": "Xi2018", "highlighted": True,
            },
        ),

        # ── HgIn₂Te₄ ── heavy Hg; near-semimetal due to relativistic gap closure
        Material(
            name="HgIn2Te4",
            formula="HgIn2Te4",
            composition={"Hg": 1.0, "In": 2.0, "Te": 4.0},
            a_lat=6.33,
            volume=126.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Hg": 1, "In": 2, "Te": 4}), 1),
            band_gap_dft=0.15,           # eV; near-semimetal
            band_gap_dft_uncertainty=0.12,
            m_e_eff=0.10,
            m_h_eff=0.14,
            carrier_conc_opt=5.0e19,
            debye_temperature=120.0,
            gruneisen_parameter=2.10,
            is_near_instability=False,
            extra={
                "anion": "Te", "cation_IIB": "Hg", "cation_IIIA": "In",
                "source": "Xi2018",
                "note": "gap barely above 0.1 eV filter; highest avg mass in Te series",
            },
        ),

        # ── CdGa₂Te₄ ──
        Material(
            name="CdGa2Te4",
            formula="CdGa2Te4",
            composition={"Cd": 1.0, "Ga": 2.0, "Te": 4.0},
            a_lat=6.05,
            volume=110.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Cd": 1, "Ga": 2, "Te": 4}), 1),
            band_gap_dft=0.77,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.20,
            m_h_eff=0.28,
            carrier_conc_opt=3.0e19,
            debye_temperature=148.0,
            gruneisen_parameter=1.80,
            is_near_instability=False,
            extra={
                "anion": "Te", "cation_IIB": "Cd", "cation_IIIA": "Ga",
                "source": "Xi2018",
            },
        ),

        # ── ZnGa₂Te₄ ──
        Material(
            name="ZnGa2Te4",
            formula="ZnGa2Te4",
            composition={"Zn": 1.0, "Ga": 2.0, "Te": 4.0},
            a_lat=5.95,
            volume=105.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Zn": 1, "Ga": 2, "Te": 4}), 1),
            band_gap_dft=1.05,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.23,
            m_h_eff=0.32,
            carrier_conc_opt=2.5e19,
            debye_temperature=162.0,
            gruneisen_parameter=1.60,
            is_near_instability=False,
            extra={
                "anion": "Te", "cation_IIB": "Zn", "cation_IIIA": "Ga",
                "source": "Xi2018",
            },
        ),

        # ── HgGa₂Te₄ ── highlighted in Fig 2b ──
        Material(
            name="HgGa2Te4",
            formula="HgGa2Te4",
            composition={"Hg": 1.0, "Ga": 2.0, "Te": 4.0},
            a_lat=6.12,
            volume=114.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Hg": 1, "Ga": 2, "Te": 4}), 1),
            band_gap_dft=0.35,
            band_gap_dft_uncertainty=0.12,
            m_e_eff=0.12,
            m_h_eff=0.17,
            carrier_conc_opt=5.0e19,
            debye_temperature=128.0,
            gruneisen_parameter=2.00,
            is_near_instability=False,
            extra={
                "anion": "Te", "cation_IIB": "Hg", "cation_IIIA": "Ga",
                "source": "Xi2018", "highlighted": True,
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Stoichiometric IIB-IIIA₂-VIA₄ selenide VCCs
# ---------------------------------------------------------------------------

def _selenide_vccs() -> list:
    """
    Six IIB-IIIA₂-Se₄ compounds.

    Se VCCs have higher band gaps (+0.3–0.5 eV vs Te analogues),
    higher Debye temperatures, and lower average atomic masses —
    all of which typically worsen thermoelectric performance vs
    the Te-based counterparts, as correctly captured by the screening.
    """
    return [
        # ── HgIn₂Se₄ ── highlighted in Fig 2b ──
        Material(
            name="HgIn2Se4",
            formula="HgIn2Se4",
            composition={"Hg": 1.0, "In": 2.0, "Se": 4.0},
            a_lat=5.92,
            volume=103.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Hg": 1, "In": 2, "Se": 4}), 1),
            band_gap_dft=0.50,
            band_gap_dft_uncertainty=0.12,
            m_e_eff=0.14,
            m_h_eff=0.19,
            carrier_conc_opt=4.0e19,
            debye_temperature=155.0,
            gruneisen_parameter=1.85,
            is_near_instability=False,
            extra={
                "anion": "Se", "cation_IIB": "Hg", "cation_IIIA": "In",
                "source": "Xi2018", "highlighted": True,
            },
        ),

        # ── CdIn₂Se₄ ──
        Material(
            name="CdIn2Se4",
            formula="CdIn2Se4",
            composition={"Cd": 1.0, "In": 2.0, "Se": 4.0},
            a_lat=5.82,
            volume=98.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Cd": 1, "In": 2, "Se": 4}), 1),
            band_gap_dft=1.19,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.22,
            m_h_eff=0.31,
            carrier_conc_opt=2.0e19,
            debye_temperature=172.0,
            gruneisen_parameter=1.55,
            is_near_instability=False,
            extra={
                "anion": "Se", "cation_IIB": "Cd", "cation_IIIA": "In",
                "source": "Xi2018",
            },
        ),

        # ── ZnIn₂Se₄ ── band gap likely too large for optimal TE
        Material(
            name="ZnIn2Se4",
            formula="ZnIn2Se4",
            composition={"Zn": 1.0, "In": 2.0, "Se": 4.0},
            a_lat=5.72,
            volume=93.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Zn": 1, "In": 2, "Se": 4}), 1),
            band_gap_dft=1.52,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.24,
            m_h_eff=0.34,
            carrier_conc_opt=1.5e19,
            debye_temperature=195.0,
            gruneisen_parameter=1.45,
            is_near_instability=False,
            extra={
                "anion": "Se", "cation_IIB": "Zn", "cation_IIIA": "In",
                "source": "Xi2018",
                "note": "gap large; carrier optimisation shifts ZT peak to high T",
            },
        ),

        # ── HgGa₂Se₄ ──
        Material(
            name="HgGa2Se4",
            formula="HgGa2Se4",
            composition={"Hg": 1.0, "Ga": 2.0, "Se": 4.0},
            a_lat=5.71,
            volume=93.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Hg": 1, "Ga": 2, "Se": 4}), 1),
            band_gap_dft=0.62,
            band_gap_dft_uncertainty=0.12,
            m_e_eff=0.14,
            m_h_eff=0.20,
            carrier_conc_opt=4.0e19,
            debye_temperature=162.0,
            gruneisen_parameter=1.80,
            is_near_instability=False,
            extra={
                "anion": "Se", "cation_IIB": "Hg", "cation_IIIA": "Ga",
                "source": "Xi2018",
            },
        ),

        # ── CdGa₂Se₄ ──
        Material(
            name="CdGa2Se4",
            formula="CdGa2Se4",
            composition={"Cd": 1.0, "Ga": 2.0, "Se": 4.0},
            a_lat=5.67,
            volume=91.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Cd": 1, "Ga": 2, "Se": 4}), 1),
            band_gap_dft=1.29,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.24,
            m_h_eff=0.34,
            carrier_conc_opt=1.5e19,
            debye_temperature=192.0,
            gruneisen_parameter=1.50,
            is_near_instability=False,
            extra={
                "anion": "Se", "cation_IIB": "Cd", "cation_IIIA": "Ga",
                "source": "Xi2018",
            },
        ),

        # ── ZnGa₂Se₄ ── lightest compound; expected to fail mass filter
        Material(
            name="ZnGa2Se4",
            formula="ZnGa2Se4",
            composition={"Zn": 1.0, "Ga": 2.0, "Se": 4.0},
            a_lat=5.45,
            volume=81.0,
            n_atoms=7,
            avg_atomic_mass=round(_avg_mass({"Zn": 1, "Ga": 2, "Se": 4}), 1),
            band_gap_dft=1.75,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.28,
            m_h_eff=0.38,
            carrier_conc_opt=1.0e19,
            debye_temperature=225.0,
            gruneisen_parameter=1.35,
            is_near_instability=False,
            extra={
                "anion": "Se", "cation_IIB": "Zn", "cation_IIIA": "Ga",
                "source": "Xi2018",
                "note": "lightest VCC; expect to fail mass filter",
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Cu-intercalated Cd₂₋ₓCu₃₊ₓIn₃Te₈ series
# ---------------------------------------------------------------------------

def _cu_intercalated_series() -> list:
    """
    The experimentally optimized series from Xi et al. 2018 Figures 2c–d.

    Cu progressively substitutes onto Cd sites, converting each
    CdIn₂Te₄ unit into a mixed (Cd,Cu) cation-site compound.
    The key effects are:
      (a) Cu vacancies are easy to form (ΔH ≈ 0.4 eV vs 2.3+ eV for Cd/In),
          enabling carrier-concentration control.
      (b) Cu/Cd mass fluctuation increases Klemens disorder scattering,
          suppressing κ_L.
    The best reported compound is x = 0.4 → Cd₁.₆Cu₃.₄In₃Te₈ (ZT ≈ 1.04).

    All three compounds use a 16-atom formula unit (2× the 7-atom VCC cell).
    Volume is set to 2× the CdIn₂Te₄ primitive-cell volume.
    """
    compounds = []

    # ── x = 0 : Cd₂Cu₃In₃Te₈ ──
    # avg_mass = (2×112.41 + 3×63.55 + 3×114.82 + 8×127.60) / 16
    compounds.append(Material(
        name="Cd2Cu3In3Te8",
        formula="Cd2Cu3In3Te8",
        composition={"Cd": 2.0, "Cu": 3.0, "In": 3.0, "Te": 8.0},
        a_lat=6.18,
        volume=236.0,           # 2× CdIn₂Te₄ primitive cell
        n_atoms=16,
        avg_atomic_mass=round(_avg_mass({"Cd": 2, "Cu": 3, "In": 3, "Te": 8}), 1),
        band_gap_dft=0.82,
        band_gap_dft_uncertainty=0.15,
        m_e_eff=0.18,
        m_h_eff=0.27,
        carrier_conc_opt=1.5e19,
        debye_temperature=155.0,
        gruneisen_parameter=1.85,
        is_near_instability=False,
        extra={
            "series": "Cd2-xCu3+xIn3Te8", "x_Cu": 0.0,
            "source": "Xi2018", "fig": "Fig 2c/d",
        },
    ))

    # ── x = 0.2 : Cd₁.₈Cu₃.₂In₃Te₈ ──
    # avg_mass = (1.8×112.41 + 3.2×63.55 + 3×114.82 + 8×127.60) / 16
    compounds.append(Material(
        name="Cd1.8Cu3.2In3Te8",
        formula="Cd1.8Cu3.2In3Te8",
        composition={"Cd": 1.8, "Cu": 3.2, "In": 3.0, "Te": 8.0},
        a_lat=6.18,
        volume=236.0,
        n_atoms=16,
        avg_atomic_mass=round(_avg_mass({"Cd": 1.8, "Cu": 3.2, "In": 3, "Te": 8}), 1),
        band_gap_dft=0.82,
        band_gap_dft_uncertainty=0.15,
        m_e_eff=0.18,
        m_h_eff=0.27,
        carrier_conc_opt=2.0e19,
        debye_temperature=157.0,
        gruneisen_parameter=1.87,
        is_near_instability=False,
        extra={
            "series": "Cd2-xCu3+xIn3Te8", "x_Cu": 0.2,
            "source": "Xi2018", "fig": "Fig 2c/d",
        },
    ))

    # ── x = 0.4 : Cd₁.₆Cu₃.₄In₃Te₈ ── BEST COMPOUND (ZT ≈ 1.04 at 875 K)
    compounds.append(Material.from_paper())

    return compounds


# ---------------------------------------------------------------------------
# Ternary chalcopyrite references (I-III-VI₂)
# ---------------------------------------------------------------------------

def _chalcopyrite_references() -> list:
    """
    I-III-VI₂ chalcopyrites included in Xi et al. 2018 as the baseline
    reference materials (Figure 4a experimental points).

    These are 4-atom primitive cells (chalcopyrite / zincblende-like).
    They have comparable band gaps to the VCCs but lower average mass
    and no vacancy-driven disorder, so κ_L is typically higher.
    """
    return [
        # ── CuInTe₂ ── avg_mass = (63.55+114.82+2×127.60)/4 = 108.4 amu
        Material(
            name="CuInTe2",
            formula="CuInTe2",
            composition={"Cu": 1.0, "In": 1.0, "Te": 2.0},
            a_lat=6.16,
            volume=58.0,
            n_atoms=4,
            avg_atomic_mass=round(_avg_mass({"Cu": 1, "In": 1, "Te": 2}), 1),
            band_gap_dft=0.95,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.17,
            m_h_eff=0.24,
            carrier_conc_opt=5.0e19,
            debye_temperature=148.0,
            gruneisen_parameter=1.70,
            is_near_instability=False,
            extra={
                "type": "chalcopyrite", "source": "Xi2018_reference",
                "fig": "Fig 4a",
            },
        ),

        # ── CuInSe₂ ── avg_mass = (63.55+114.82+2×78.96)/4 = 84.1 amu
        Material(
            name="CuInSe2",
            formula="CuInSe2",
            composition={"Cu": 1.0, "In": 1.0, "Se": 2.0},
            a_lat=5.78,
            volume=48.0,
            n_atoms=4,
            avg_atomic_mass=round(_avg_mass({"Cu": 1, "In": 1, "Se": 2}), 1),
            band_gap_dft=1.00,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.09,
            m_h_eff=0.71,
            carrier_conc_opt=3.0e19,
            debye_temperature=170.0,
            gruneisen_parameter=1.55,
            is_near_instability=False,
            extra={
                "type": "chalcopyrite", "source": "Xi2018_reference",
                "fig": "Fig 4a",
            },
        ),

        # ── CuGaTe₂ ── avg_mass = (63.55+69.72+2×127.60)/4 = 97.1 amu
        Material(
            name="CuGaTe2",
            formula="CuGaTe2",
            composition={"Cu": 1.0, "Ga": 1.0, "Te": 2.0},
            a_lat=5.99,
            volume=53.5,
            n_atoms=4,
            avg_atomic_mass=round(_avg_mass({"Cu": 1, "Ga": 1, "Te": 2}), 1),
            band_gap_dft=1.23,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.19,
            m_h_eff=0.27,
            carrier_conc_opt=2.0e19,
            debye_temperature=158.0,
            gruneisen_parameter=1.65,
            is_near_instability=False,
            extra={
                "type": "chalcopyrite", "source": "Xi2018_reference",
                "fig": "Fig 4a",
            },
        ),

        # ── AgInTe₂ ── avg_mass = (107.87+114.82+2×127.60)/4 = 119.5 amu
        Material(
            name="AgInTe2",
            formula="AgInTe2",
            composition={"Ag": 1.0, "In": 1.0, "Te": 2.0},
            a_lat=6.41,
            volume=65.5,
            n_atoms=4,
            avg_atomic_mass=round(_avg_mass({"Ag": 1, "In": 1, "Te": 2}), 1),
            band_gap_dft=0.96,
            band_gap_dft_uncertainty=0.15,
            m_e_eff=0.16,
            m_h_eff=0.22,
            carrier_conc_opt=4.0e19,
            debye_temperature=138.0,
            gruneisen_parameter=1.80,
            is_near_instability=False,
            extra={
                "type": "chalcopyrite", "source": "Xi2018_reference",
            },
        ),
    ]
