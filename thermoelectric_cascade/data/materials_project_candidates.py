"""
data.materials_project_candidates
=================================
Build a diamond-like chalcogenide candidate library directly from the
Materials Project instead of the curated paper-derived in-repo set.

This mirrors the paper's logic more closely:
  1. broad database query
  2. composition / structure prefilter
  3. band-gap filter
  4. downstream thermoelectric screening

The returned objects are ``Material`` instances populated with MP band
gaps plus heuristic non-band-gap fields needed by the cascade.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List

from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Composition, Element

from ..cascade.material import Material


ALLOWED_CATIONS = {
    "Cu", "Ag", "Au",       # IB
    "Zn", "Cd", "Hg",       # IIB
    "Al", "Ga", "In", "Tl", # IIIA
    "Si", "Ge", "Sn", "Pb", # IVA
}
ALLOWED_ANIONS = {"S", "Se", "Te"}
ALLOWED_ELEMENTS = ALLOWED_CATIONS | ALLOWED_ANIONS

_MASS = {el.symbol: el.atomic_mass.real for el in Element}


def _avg_atomic_mass(composition: Dict[str, float]) -> float:
    total = sum(composition.values())
    return sum(_MASS[el] * amt for el, amt in composition.items()) / total


def _is_allowed_chemistry(composition: Composition) -> bool:
    species = set(composition.get_el_amt_dict())
    anions = species & ALLOWED_ANIONS
    cations = species - ALLOWED_ANIONS
    return (
        len(anions) == 1
        and len(cations) >= 1
        and cations <= ALLOWED_CATIONS
        and species <= ALLOWED_ELEMENTS
    )


def _anion_species(composition: Composition) -> str:
    anions = sorted(set(composition.get_el_amt_dict()) & ALLOWED_ANIONS)
    if len(anions) != 1:
        raise ValueError(f"Expected exactly one chalcogen anion, got {anions}")
    return anions[0]


def _tetrahedral_filter(structure, anion_symbol: str) -> bool:
    """
    Approximate the paper's diamond-like filters using local coordination:
      - cations coordinated by four anions
      - anions coordinated by four cations
    """
    cnn = CrystalNN(distance_cutoffs=None, porous_adjustment=False)
    cation_ok = []
    anion_ok = []

    for i, site in enumerate(structure):
        specie = str(site.specie)
        try:
            nn = cnn.get_nn_info(structure, i)
        except Exception:
            return False
        neigh_species = [str(x["site"].specie) for x in nn]
        if specie == anion_symbol:
            cn = sum(s not in ALLOWED_ANIONS for s in neigh_species)
            anion_ok.append(cn == 4)
        else:
            cn = sum(s == anion_symbol for s in neigh_species)
            cation_ok.append(cn == 4)

    if not cation_ok or not anion_ok:
        return False
    frac_c = sum(cation_ok) / len(cation_ok)
    frac_a = sum(anion_ok) / len(anion_ok)
    return frac_c >= 0.8 and frac_a >= 0.8


def _effective_masses(band_gap: float, anion: str) -> tuple[float, float]:
    base_e = {"S": 0.18, "Se": 0.16, "Te": 0.13}[anion]
    base_h = {"S": 0.32, "Se": 0.28, "Te": 0.24}[anion]
    corr = 0.03 * max(0.0, 1.0 - min(band_gap, 1.5))
    m_e_eff = min(max(base_e + corr, 0.09), 0.35)
    m_h_eff = min(max(base_h + corr, 0.14), 0.50)
    return m_e_eff, m_h_eff


def _debye_and_gruneisen(avg_mass: float, anion: str) -> tuple[float, float]:
    theta_base = {"S": 180.0, "Se": 160.0, "Te": 140.0}[anion]
    theta = theta_base + 0.12 * (100.0 - avg_mass)
    theta = min(max(theta, 110.0), 220.0)

    gamma_base = {"S": 1.60, "Se": 1.75, "Te": 1.90}[anion]
    gamma = gamma_base + 0.002 * (avg_mass - 100.0)
    gamma = min(max(gamma, 1.5), 2.4)
    return theta, gamma


def _carrier_conc_opt(band_gap: float, anion: str) -> float:
    base = {"S": 2.5e19, "Se": 3.0e19, "Te": 3.5e19}[anion]
    if band_gap < 0.4:
        base *= 1.4
    elif band_gap > 1.2:
        base *= 0.8
    return base


def _doc_to_material(doc) -> Material:
    structure = doc.structure
    comp = structure.composition
    comp_dict = {el: float(v) for el, v in comp.get_el_amt_dict().items()}
    anion = _anion_species(comp)
    avg_mass = _avg_atomic_mass(comp_dict)
    m_e_eff, m_h_eff = _effective_masses(float(doc.band_gap), anion)
    theta_d, gamma = _debye_and_gruneisen(avg_mass, anion)

    extra = {
        "source": "Materials Project",
        "mp_material_id": str(doc.material_id),
        "mp_formula_pretty": str(doc.formula_pretty),
        "spacegroup_symbol": getattr(getattr(doc, "symmetry", None), "symbol", None),
        "energy_above_hull_eV": float(getattr(doc, "energy_above_hull", 0.0) or 0.0),
    }

    return Material(
        name=f"{doc.formula_pretty} ({doc.material_id})",
        formula=str(doc.formula_pretty),
        composition=comp_dict,
        a_lat=float(structure.lattice.a),
        volume=float(structure.volume),
        n_atoms=int(structure.num_sites),
        avg_atomic_mass=float(avg_mass),
        band_gap_dft=float(doc.band_gap),
        band_gap_dft_uncertainty=0.10,
        m_e_eff=m_e_eff,
        m_h_eff=m_h_eff,
        carrier_conc_opt=_carrier_conc_opt(float(doc.band_gap), anion),
        debye_temperature=theta_d,
        gruneisen_parameter=gamma,
        is_near_instability=False,
        extra=extra,
    )


def build_mp_diamondlike_library(
    api_key: str | None = None,
    band_gap_min: float = 0.1,
    energy_above_hull_max: float = 0.05,
    theoretical: bool = False,
) -> List[Material]:
    """
    Query Materials Project for allowed chalcogenide chemistries and return
    the subset that passes an approximate diamond-like structural filter.
    """
    from mp_api.client import MPRester

    api_key = api_key or os.getenv("MP_API_KEY")
    if not api_key:
        raise ValueError(
            "build_mp_diamondlike_library requires an API key via api_key=... "
            "or the MP_API_KEY environment variable."
        )

    fields = [
        "material_id",
        "formula_pretty",
        "band_gap",
        "energy_above_hull",
        "structure",
        "symmetry",
        "deprecated",
        "theoretical",
    ]

    docs_by_id = {}
    with MPRester(api_key) as mpr:
        for anion in sorted(ALLOWED_ANIONS):
            docs = mpr.materials.summary.search(
                elements=[anion],
                num_elements=(2, 4),
                band_gap=(band_gap_min, None),
                energy_above_hull=(0.0, energy_above_hull_max),
                deprecated=False,
                fields=fields,
                num_chunks=None,
                chunk_size=500,
            )
            for doc in docs:
                docs_by_id[str(doc.material_id)] = doc

    materials = []
    for doc in docs_by_id.values():
        structure = doc.structure
        comp = structure.composition
        if not _is_allowed_chemistry(comp):
            continue
        anion = _anion_species(comp)
        if not _tetrahedral_filter(structure, anion):
            continue
        try:
            mat = _doc_to_material(doc)
        except Exception:
            continue
        materials.append(mat)

    materials.sort(key=lambda m: (m.formula, m.extra.get("mp_material_id", "")))
    return materials


def export_materials_csv(materials: Iterable[Material], path) -> Path:
    """
    Write a material library to CSV for reproducible reuse without requerying MP.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "name",
        "formula",
        "composition_json",
        "a_lat",
        "volume",
        "n_atoms",
        "avg_atomic_mass",
        "band_gap_dft",
        "band_gap_dft_uncertainty",
        "m_e_eff",
        "m_h_eff",
        "carrier_conc_opt",
        "debye_temperature",
        "gruneisen_parameter",
        "is_near_instability",
        "extra_json",
    ]

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for mat in materials:
            writer.writerow(
                {
                    "name": mat.name,
                    "formula": mat.formula,
                    "composition_json": json.dumps(mat.composition, sort_keys=True),
                    "a_lat": mat.a_lat,
                    "volume": mat.volume,
                    "n_atoms": mat.n_atoms,
                    "avg_atomic_mass": mat.avg_atomic_mass,
                    "band_gap_dft": mat.band_gap_dft,
                    "band_gap_dft_uncertainty": mat.band_gap_dft_uncertainty,
                    "m_e_eff": mat.m_e_eff,
                    "m_h_eff": mat.m_h_eff,
                    "carrier_conc_opt": mat.carrier_conc_opt,
                    "debye_temperature": mat.debye_temperature,
                    "gruneisen_parameter": mat.gruneisen_parameter,
                    "is_near_instability": mat.is_near_instability,
                    "extra_json": json.dumps(mat.extra, sort_keys=True),
                }
            )

    return path
