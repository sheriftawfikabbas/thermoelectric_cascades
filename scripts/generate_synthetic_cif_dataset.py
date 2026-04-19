#!/usr/bin/env python3
"""
Generate a synthetic zincblende / chalcopyrite / defect-chalcopyrite CIF dataset,
relax the structures with the pretrained M3GNet PES model, and predict band gaps
with the pretrained matgl MEGNet band-gap model.

Dataset design
--------------
The generator follows the compositional logic used in the Xi et al. screening:

  1. Build an 8-atom zincblende parent AX cell (4 cation + 4 anion sites).
  2. Create ABX2 by substituting two of the four cation sites with B.
  3. Create AB2X4 by deleting one remaining A cation from the same 8-site cell.

The cell never exceeds 8 crystallographic sites. Defect-containing candidates are
represented explicitly as 7-atom structures.

Cation classes (paper-style)
-----------------------------
  IB  (group 11) : Cu, Ag            – I-site (A position, monovalent)
  IIB (group 12) : Zn, Cd, Hg        – II-site (A position, divalent)
  IIIA (group 13): Al, Ga, In, Tl    – III-site (B position, trivalent)
  IVA (group 14) : Si, Ge, Sn, Pb   – IV-site (B position, tetravalent)

By default this script generates:
  - AX   with A in IB ∪ IIB and X in {S, Se, Te}
  - ABX2 and AB2X4 with A in IB ∪ IIB, B in IIIA ∪ IVA, X in {S, Se, Te}

This expands the original IIB-IIIA-chalcogen subset to the four canonical cation
classes used in multinary chalcogenide thermoelectric screening.

Outputs
-------
<out_dir>/
  initial_cifs/
  relaxed_cifs/
  synthetic_dataset_summary.csv
  synthetic_dataset_summary_filtered.csv   (E_g > bandgap_min, default 0.1 eV)
"""

from __future__ import annotations

import argparse
import csv
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import torch
from pymatgen.core import Element, Lattice, Structure
from pymatgen.io.cif import CifWriter


# --- cation classes (paper-style) -------------------------------------------
IB   = ["Cu", "Ag"]                 # group 11 – monovalent, I-site
IIB  = ["Zn", "Cd", "Hg"]          # group 12 – divalent,   II-site
IIIA = ["Al", "Ga", "In", "Tl"]    # group 13 – trivalent,  III-site
IVA  = ["Si", "Ge", "Sn", "Pb"]    # group 14 – tetravalent, IV-site

# A-site (zincblende parent cation) and B-site (substituting cation)
A_CATIONS = IB + IIB
B_CATIONS = IIIA + IVA

ANIONS = ["S", "Se", "Te"]


# Approximate zincblende parent lattice constants (Å).
# IIB-VI values are well-established experimental lattice parameters.
# IB-VI values are estimates seeded from Shannon ionic radii and related
# zincblende halide data (e.g. CuCl = 5.41 Å); M3GNet will relax to
# the true minimum – the starting geometry only needs to be reasonable.
ZINCBLENDE_A = {
    # IIB – VI  (experimental)
    ("Zn", "S"):  5.41,
    ("Zn", "Se"): 5.67,
    ("Zn", "Te"): 6.10,
    ("Cd", "S"):  5.82,
    ("Cd", "Se"): 6.05,
    ("Cd", "Te"): 6.48,
    ("Hg", "S"):  5.85,
    ("Hg", "Se"): 6.09,
    ("Hg", "Te"): 6.46,
    # IB – VI  (estimates; Cu+ r=0.60 Å ≈ Zn2+, Ag+ r=1.15 Å ≈ Cd2+)
    ("Cu", "S"):  5.42,
    ("Cu", "Se"): 5.62,
    ("Cu", "Te"): 6.02,
    ("Ag", "S"):  5.72,
    ("Ag", "Se"): 5.95,
    ("Ag", "Te"): 6.37,
}


@dataclass
class SyntheticRecord:
    family: str
    formula: str
    name: str
    initial_cif: Path
    relaxed_cif: Path | None = None
    bandgap_eV: float | None = None
    relax_status: str = "not_run"
    bandgap_status: str = "not_run"
    n_atoms: int = 0


def _zincblende_parent(a: float, cation: str, anion: str) -> Structure:
    """8-atom conventional zincblende cell."""
    species = [cation] * 4 + [anion] * 4
    frac_coords = [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.5),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.0),
        (0.25, 0.25, 0.25),
        (0.25, 0.75, 0.75),
        (0.75, 0.25, 0.75),
        (0.75, 0.75, 0.25),
    ]
    return Structure(Lattice.cubic(a), species, frac_coords)


def _make_abx2(parent: Structure, b_species: str) -> Structure:
    """Replace two of four cation sites to obtain A2B2X4 -> ABX2 reduced."""
    struct = parent.copy()
    cation_indices = [0, 1, 2, 3]
    for idx in cation_indices[:2]:
        struct[idx] = b_species
    return struct


def _make_ab2x4(ternary: Structure, a_species: str) -> Structure:
    """Delete one A cation from A2B2X4 to obtain AB2X4 (7 occupied sites)."""
    struct = ternary.copy()
    a_indices = [i for i, site in enumerate(struct) if site.specie.symbol == a_species]
    if not a_indices:
        raise ValueError(f"No {a_species} site found to delete")
    struct.remove_sites([a_indices[0]])
    return struct


def _write_cif(structure: Structure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Site labels are not unique",
            category=UserWarning,
        )
        writer = CifWriter(structure)
    writer.write_file(path)


def build_synthetic_structures(out_dir: Path) -> list[SyntheticRecord]:
    initial_dir = out_dir / "initial_cifs"
    records: list[SyntheticRecord] = []

    for a in A_CATIONS:
        for x in ANIONS:
            parent = _zincblende_parent(ZINCBLENDE_A[(a, x)], a, x)
            ax_formula = f"{a}{x}"
            ax_name = f"{a}{x}_zb8"
            ax_path = initial_dir / f"{ax_name}.cif"
            _write_cif(parent, ax_path)
            records.append(
                SyntheticRecord(
                    family="AX",
                    formula=ax_formula,
                    name=ax_name,
                    initial_cif=ax_path,
                    n_atoms=len(parent),
                )
            )

            for b in B_CATIONS:
                ternary = _make_abx2(parent, b)
                ternary_formula = f"{a}{b}{x}2"
                ternary_name = f"{ternary_formula}_synthetic8"
                ternary_path = initial_dir / f"{ternary_name}.cif"
                _write_cif(ternary, ternary_path)
                records.append(
                    SyntheticRecord(
                        family="ABX2",
                        formula=ternary_formula,
                        name=ternary_name,
                        initial_cif=ternary_path,
                        n_atoms=len(ternary),
                    )
                )

                vcc = _make_ab2x4(ternary, a)
                vcc_formula = f"{a}{b}2{x}4"
                vcc_name = f"{vcc_formula}_synthetic_vcc"
                vcc_path = initial_dir / f"{vcc_name}.cif"
                _write_cif(vcc, vcc_path)
                records.append(
                    SyntheticRecord(
                        family="AB2X4",
                        formula=vcc_formula,
                        name=vcc_name,
                        initial_cif=vcc_path,
                        n_atoms=len(vcc),
                    )
                )

    return records


def load_models():
    import matgl
    from matgl.ext.ase import Relaxer

    pes_model = matgl.load_model("M3GNet-MP-2021.2.8-PES")
    bandgap_model = matgl.load_model("MEGNet-MP-2019.4.1-BandGap-mfi")
    relaxer = Relaxer(potential=pes_model)
    return relaxer, bandgap_model


def _predict_bandgap(model, structure: Structure, state_index: int = 3) -> float:
    # The pretrained band-gap wrapper expects a categorical state index.
    state_attr = torch.tensor([state_index], dtype=torch.long)
    if hasattr(model, "predict_structure"):
        pred = model.predict_structure(structure, state_attr=state_attr)
    else:
        pred = model(structure, state_attr=state_attr)
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    if hasattr(pred, "item"):
        pred = pred.item()
    return float(pred)


def relax_and_predict(
    records: Iterable[SyntheticRecord],
    out_dir: Path,
    fmax: float,
    steps: int,
    state_index: int,
) -> None:
    relaxed_dir = out_dir / "relaxed_cifs"
    relaxer, bandgap_model = load_models()

    for rec in records:
        try:
            structure = Structure.from_file(rec.initial_cif)
            result = relaxer.relax(structure, fmax=fmax, steps=steps)
            final_structure = result["final_structure"]
            relaxed_path = relaxed_dir / rec.initial_cif.name
            _write_cif(final_structure, relaxed_path)
            rec.relaxed_cif = relaxed_path
            rec.relax_status = "ok"
        except Exception as exc:  # pragma: no cover - runtime dependent
            rec.relax_status = f"failed: {type(exc).__name__}: {exc}"
            continue

        try:
            rec.bandgap_eV = _predict_bandgap(bandgap_model, final_structure, state_index=state_index)
            rec.bandgap_status = "ok"
        except Exception as exc:  # pragma: no cover - runtime dependent
            rec.bandgap_status = f"failed: {type(exc).__name__}: {exc}"


def predict_existing_relaxed(records: Iterable[SyntheticRecord], out_dir: Path, state_index: int) -> None:
    relaxed_dir = out_dir / "relaxed_cifs"
    _, bandgap_model = load_models()

    for rec in records:
        relaxed_path = relaxed_dir / rec.initial_cif.name
        if not relaxed_path.exists():
            rec.relax_status = "missing_relaxed_cif"
            rec.bandgap_status = "skipped"
            continue

        rec.relaxed_cif = relaxed_path
        rec.relax_status = "ok"
        try:
            structure = Structure.from_file(relaxed_path)
            rec.bandgap_eV = _predict_bandgap(bandgap_model, structure, state_index=state_index)
            rec.bandgap_status = "ok"
        except Exception as exc:  # pragma: no cover - runtime dependent
            rec.bandgap_status = f"failed: {type(exc).__name__}: {exc}"


_SUMMARY_FIELDS = [
    "family",
    "formula",
    "name",
    "n_atoms",
    "initial_cif",
    "relaxed_cif",
    "bandgap_eV",
    "relax_status",
    "bandgap_status",
]


def _rec_to_row(rec: SyntheticRecord) -> dict:
    return {
        "family": rec.family,
        "formula": rec.formula,
        "name": rec.name,
        "n_atoms": rec.n_atoms,
        "initial_cif": rec.initial_cif,
        "relaxed_cif": rec.relaxed_cif or "",
        "bandgap_eV": "" if rec.bandgap_eV is None else f"{rec.bandgap_eV:.6f}",
        "relax_status": rec.relax_status,
        "bandgap_status": rec.bandgap_status,
    }


def write_summary(records: Iterable[SyntheticRecord], out_dir: Path) -> Path:
    path = out_dir / "synthetic_dataset_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        for rec in records:
            writer.writerow(_rec_to_row(rec))
    return path


def write_filtered_summary(
    records: Iterable[SyntheticRecord],
    out_dir: Path,
    bandgap_min: float = 0.1,
) -> Path:
    """Write a second summary CSV containing only records with E_g > bandgap_min eV.

    Records where band-gap prediction failed (bandgap_eV is None) are excluded.
    """
    path = out_dir / "synthetic_dataset_summary_filtered.csv"
    kept = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        for rec in records:
            if rec.bandgap_eV is not None and rec.bandgap_eV > bandgap_min:
                writer.writerow(_rec_to_row(rec))
                kept += 1
    return path, kept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("thermoelectric_cascade_package/synthetic_cif_dataset"),
    )
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--bandgap-state",
        type=int,
        default=3,
        choices=(0, 1, 2, 3),
        help="Categorical state index passed to the pretrained MEGNet band-gap model.",
    )
    parser.add_argument(
        "--skip-relax",
        action="store_true",
        help="Only generate initial CIFs and summary CSV; do not run matgl models.",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Reuse existing relaxed CIFs in <out_dir>/relaxed_cifs and only run band-gap prediction.",
    )
    parser.add_argument(
        "--bandgap-min",
        type=float,
        default=0.1,
        help=(
            "Minimum predicted band gap (eV) for the filtered summary CSV. "
            "Only records with E_g > this value appear in "
            "synthetic_dataset_summary_filtered.csv. Default: 0.1 eV."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = build_synthetic_structures(args.out_dir)
    if args.predict_only:
        predict_existing_relaxed(records, args.out_dir, state_index=args.bandgap_state)
    elif not args.skip_relax:
        relax_and_predict(records, args.out_dir, fmax=args.fmax, steps=args.steps, state_index=args.bandgap_state)
    summary = write_summary(records, args.out_dir)
    filtered_summary, n_kept = write_filtered_summary(records, args.out_dir, bandgap_min=args.bandgap_min)
    print(f"generated_records,{len(records)}")
    print(f"summary_csv,{summary}")
    print(f"filtered_csv,{filtered_summary}")
    print(f"filtered_records,{n_kept}")
    print(f"bandgap_min_eV,{args.bandgap_min}")


if __name__ == "__main__":
    main()
