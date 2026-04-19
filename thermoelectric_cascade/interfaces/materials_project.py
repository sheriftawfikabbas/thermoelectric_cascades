"""
interfaces.materials_project
============================
Materials Project-backed replacements for locally predicted band gaps.

The main use case is Layer 1 of the cascade: instead of predicting a
0 K band gap with a local ML model, query the Materials Project summary
API for the closest matching material entry and use its reported PBE /
PBE+U band gap directly.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from pymatgen.core import Composition


class MaterialsProjectBandgap:
    """
    Layer-1 backend that fetches band gaps from the Materials Project.

    Parameters
    ----------
    api_key : str, optional
        Materials Project API key. If omitted, uses ``MP_API_KEY`` from the
        environment.
    band_gap_min : float
        Minimum MP band gap to consider when searching. Default 0.1 eV.
    energy_above_hull_max : float
        Maximum allowed MP energy above hull in eV. Default 0.05 eV.
    include_gnome : bool
        Forwarded to the MP summary search API. Default False.
    query_limit : int
        Maximum number of fallback chemsys candidates to inspect.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        band_gap_min: float = 0.1,
        energy_above_hull_max: float = 0.05,
        include_gnome: bool = False,
        query_limit: int = 25,
    ):
        self.api_key = api_key or os.getenv("MP_API_KEY")
        if not self.api_key:
            raise ValueError(
                "MaterialsProjectBandgap requires an API key via api_key=... "
                "or the MP_API_KEY environment variable."
            )
        self.band_gap_min = float(band_gap_min)
        self.energy_above_hull_max = float(energy_above_hull_max)
        self.include_gnome = include_gnome
        self.query_limit = int(query_limit)
        self._doc_cache: Dict[Tuple[str, int, float], object] = {}

    @staticmethod
    def _norm_comp(comp: Composition) -> dict[str, float]:
        total = sum(comp.get_el_amt_dict().values())
        return {el: amt / total for el, amt in comp.get_el_amt_dict().items()}

    @classmethod
    def _composition_distance(cls, a: Composition, b: Composition) -> float:
        aa = cls._norm_comp(a)
        bb = cls._norm_comp(b)
        keys = set(aa) | set(bb)
        return sum(abs(aa.get(k, 0.0) - bb.get(k, 0.0)) for k in keys)

    @staticmethod
    def _preferred_formulas(comp: Composition) -> List[str]:
        # Use only chemically specific formulas here. Anonymized formulas
        # (e.g. ABC2) are too broad and can match unrelated compounds.
        return [comp.reduced_formula]

    @staticmethod
    def _cache_key(material, target_comp: Composition) -> Tuple[str, int, float]:
        return (
            target_comp.reduced_formula,
            int(material.n_atoms),
            round(float(material.volume), 3),
        )

    def _best_doc(self, material):
        from mp_api.client import MPRester

        target_comp = Composition(material.composition)
        cache_key = self._cache_key(material, target_comp)
        cached = self._doc_cache.get(cache_key)
        if cached is not None:
            return cached
        chemsys = "-".join(sorted(target_comp.get_el_amt_dict()))
        fields = [
            "material_id",
            "formula_pretty",
            "band_gap",
            "energy_above_hull",
            "volume",
            "nsites",
            "composition_reduced",
        ]

        with MPRester(self.api_key) as mpr:
            # First try exact/reduced formulas for clean integer chemistries.
            docs = []
            for formula in self._preferred_formulas(target_comp):
                exact_docs = mpr.materials.summary.search(
                    formula=[formula],
                    band_gap=(self.band_gap_min, None),
                    energy_above_hull=(0.0, self.energy_above_hull_max),
                    fields=fields,
                    num_chunks=1,
                    chunk_size=10,
                )
                docs.extend(exact_docs)

            # Fallback: same chemical system, similar number of sites.
            if not docs:
                docs = mpr.materials.summary.search(
                    chemsys=chemsys,
                    band_gap=(self.band_gap_min, None),
                    energy_above_hull=(0.0, self.energy_above_hull_max),
                    num_sites=(
                        max(1, int(material.n_atoms) - 2),
                        int(material.n_atoms) + 4,
                    ),
                    fields=fields,
                    num_chunks=1,
                    chunk_size=self.query_limit,
                )

        if not docs:
            raise LookupError(
                f"No Materials Project entries found for {material.name} "
                f"with band_gap >= {self.band_gap_min:.2f} eV and "
                f"energy_above_hull <= {self.energy_above_hull_max:.2f} eV"
            )

        def score(doc) -> tuple[float, float, float]:
            doc_comp = (
                doc.composition_reduced
                if isinstance(doc.composition_reduced, Composition)
                else Composition(doc.composition_reduced)
            )
            comp_dist = self._composition_distance(target_comp, doc_comp)
            nsite_dist = abs(float(doc.nsites or 0) - float(material.n_atoms))
            vol_dist = abs(float(doc.volume or 0.0) - float(material.volume))
            return (comp_dist, nsite_dist, vol_dist)

        best_doc = min(docs, key=score)
        self._doc_cache[cache_key] = best_doc
        return best_doc

    def predict_from_material(self, material):
        """
        Match ``material`` to the closest MP summary doc and return
        ``(band_gap_eV, sigma_eV)``.
        """
        doc = self._best_doc(material)
        sigma = min(getattr(material, "band_gap_dft_uncertainty", 0.15), 0.10)
        return float(doc.band_gap), float(sigma)
