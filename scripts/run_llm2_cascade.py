#!/usr/bin/env python3
"""
run_llm2_cascade.py
===================
Run the LLM2 cascade on the same material pool as LLM1 and write results to CSV.

LLM2 differences from LLM1
---------------------------
  Layer 1: O'Donnell-Chen Bose-Einstein renormalisation (no zero-point term)
  Layer 2: Acoustic-phonon BTE (r=-1/2), no DMFT Z_qp
  Layer 3: Debye-Callaway integral (parameter-free)
  Layers 4-8: identical to LLM1

Data sources are the same as LLM1:
  - synthetic_dataset_summary_filtered.csv (MEGNet band gaps)
  - Materials Project query (if MP_API_KEY is set)
"""

from __future__ import annotations

import csv
import os
import sys
import argparse
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from thermoelectric_cascade_package.thermoelectric_cascade.cascade.material import Material
from thermoelectric_cascade_package.thermoelectric_cascade.cascades.llm2_alternative.runner import LLM2Screener
from thermoelectric_cascade_package.thermoelectric_cascade.data.materials_project_candidates import (
    build_mp_diamondlike_library,
    _avg_atomic_mass,
    _anion_species,
    _effective_masses,
    _debye_and_gruneisen,
    _carrier_conc_opt,
)

MEGNET_RMSE_EV = 0.53


def load_synthetic_materials(csv_path: Path) -> list[Material]:
    from pymatgen.core import Composition, Structure

    materials: list[Material] = []
    skipped = 0

    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                formula = row["formula"]
                band_gap = float(row["bandgap_eV"])

                comp_pmg = Composition(formula)
                comp_dict = {el: float(v) for el, v in comp_pmg.get_el_amt_dict().items()}

                relaxed_cif = row.get("relaxed_cif", "").strip()
                if not relaxed_cif or not Path(relaxed_cif).exists():
                    skipped += 1
                    continue
                struct = Structure.from_file(relaxed_cif)
                a_lat   = float(struct.lattice.a)
                volume  = float(struct.volume)
                n_atoms = int(struct.num_sites)

                anion    = _anion_species(comp_pmg)
                avg_mass = _avg_atomic_mass(comp_dict)
                m_e, m_h = _effective_masses(band_gap, anion)
                theta_d, g = _debye_and_gruneisen(avg_mass, anion)
                n_opt    = _carrier_conc_opt(band_gap, anion)

                mat = Material(
                    name=f"{formula} (synthetic-MEGNet)",
                    formula=formula,
                    composition=comp_dict,
                    a_lat=a_lat,
                    volume=volume,
                    n_atoms=n_atoms,
                    avg_atomic_mass=avg_mass,
                    band_gap_dft=band_gap,
                    band_gap_dft_uncertainty=MEGNET_RMSE_EV,
                    m_e_eff=m_e,
                    m_h_eff=m_h,
                    carrier_conc_opt=n_opt,
                    debye_temperature=theta_d,
                    gruneisen_parameter=g,
                    is_near_instability=False,
                    extra={
                        "source": "synthetic-MEGNet",
                        "family": row.get("family", ""),
                        "relaxed_cif": relaxed_cif,
                    },
                )
                materials.append(mat)
            except Exception as exc:
                skipped += 1
                print(f"  [warn] skipped {row.get('formula','?')}: {exc}")

    print(f"  Loaded {len(materials)} synthetic materials ({skipped} skipped).")
    return materials


def load_mp_materials(api_key: str) -> list[Material]:
    print("\n  Querying Materials Project ...")
    materials = build_mp_diamondlike_library(
        api_key=api_key,
        band_gap_min=0.1,
        energy_above_hull_max=0.05,
    )
    print(f"  MP query returned {len(materials)} diamond-like chalcogenides.")
    return materials


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--synthetic-csv", type=Path,
        default=Path(
            "thermoelectric_cascade_package/synthetic_cif_dataset_llm1/"
            "synthetic_dataset_summary_filtered.csv"
        ),
    )
    p.add_argument(
        "--out-csv", type=Path,
        default=Path("thermoelectric_cascade_package/run_llm2_cascade_results.csv"),
    )
    p.add_argument("--pf-top-n", type=int, default=15)
    p.add_argument("--N-mc",     type=int, default=32)
    p.add_argument("--N-T",      type=int, default=20)
    p.add_argument("--T-min",    type=float, default=300.0)
    p.add_argument("--T-max",    type=float, default=900.0)
    p.add_argument("--source",   choices=["synthetic", "mp", "both"], default="both")
    p.add_argument("--no-uq",    action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.getenv("MP_API_KEY", "")

    print("\n" + "=" * 72)
    print("  LLM2 Cascade — data source assembly")
    print("=" * 72)

    all_materials: list[Material] = []

    if args.source in ("synthetic", "both"):
        print(f"\n[1/2] Reading synthetic structures: {args.synthetic_csv}")
        all_materials.extend(load_synthetic_materials(args.synthetic_csv))

    if args.source in ("mp", "both"):
        if not api_key:
            print("\n[2/2] MP_API_KEY not set — skipping MP query.")
        else:
            print("\n[2/2] Running Materials Project query ...")
            mp_mats = load_mp_materials(api_key)
            syn_formulas = {m.formula for m in all_materials}
            new_mp = [m for m in mp_mats if m.formula not in syn_formulas]
            print(f"  {len(new_mp)} unique MP entries added "
                  f"({len(mp_mats) - len(new_mp)} duplicate formulas dropped).")
            all_materials.extend(new_mp)

    print(f"\n  Total candidate pool: {len(all_materials)} materials")

    if not all_materials:
        print("ERROR: no materials — check --synthetic-csv and/or MP_API_KEY.")
        sys.exit(1)

    print("\n" + "=" * 72)
    print("  Running 4-stage VCC screening (LLM2 cascade)")
    print("=" * 72)

    screener = LLM2Screener(
        materials=all_materials,
        gap_min=0.1,
        mass_min=80.0,
        pf_top_n=args.pf_top_n,
        T_screen=700.0,
        T_range=(args.T_min, args.T_max),
        N_T=args.N_T,
        run_uq=not args.no_uq,
        N_mc=args.N_mc,
        scan_n=True,
        sc_tol=0.03,
        use_ml=False,   # use stored band_gap_dft directly (same as LLM1 synthetic path)
    )

    report = screener.screen(verbose=True)

    out = args.out_csv
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out)
    print(f"\nResults written to: {out}")


if __name__ == "__main__":
    main()
