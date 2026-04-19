# thermoelectric_cascade

Advanced theory cascade for accurate ZT prediction in vacancy-containing
chalcogenides, implementing the eight-layer workflow described in the
accompanying JCIM Viewpoint manuscript.

## Installation

```bash
pip install -e .
```

Requires Python ≥ 3.9, NumPy, SciPy, Matplotlib.

## Quickstart

```python
from thermoelectric_cascade import Cascade, Material

# Xi et al. 2018 best compound: Cd1.6Cu3.4In3Te8
mat = Material.from_paper()
cas = Cascade(mat)
result = cas.run(T_range=(300, 900), N_T=25, N_mc=64)

print(result.summary())
result.plot()          # 2×3 summary figure
result.plot_uq()       # ZT(T) with 90% credible interval
result.plot_sobol()    # Sobol sensitivity indices
result.diagnose()      # Layer 8 gap-signal analysis
result.to_csv("ZT_cascade.csv")
```

## Package structure

```
thermoelectric_cascade/
├── cascade/
│   ├── material.py        # Material descriptor + literature data
│   ├── runner.py          # Cascade orchestrator (top-level API)
│   ├── result.py          # CascadeResult with plotting and export
│   └── selfconsistent.py  # Layer 5: e-ph self-consistency loop
├── surrogates/
│   ├── electronic.py      # Layers 1-2: cDFPT + Kubo-DMFT surrogates
│   └── phonon.py          # Layers 3-4: SCPH + SQS/MLFF surrogates
├── uq/
│   └── montecarlo.py      # Layer 6: Monte Carlo UQ + Sobol indices
├── device/
│   └── fem.py             # Layer 7: 1-D FEM device model → η(T)
├── diagnostics/
│   └── gap_signal.py      # Layer 8: gap-signal diagnostics
└── interfaces/
    └── real_data.py       # Drop-in replacements for real DFT/DMFT outputs
```

## The eight cascade layers

| Layer | Method | Surrogate | Real-data interface |
|-------|--------|-----------|---------------------|
| 1 | cDFPT + Wannier: band gap renormalisation | Fan-Migdal + Brinkman-Rice | `DFPTBandInterface` |
| 2 | Kubo-DMFT transport: S, σ, κ_e | Mahan-Sofo spectral function | `DMFTTransportInterface` |
| 3 | SCPH phonons: Ω_qν(T), κ_L | Slack + Callaway + Klemens | `SCPHPhononInterface` |
| 4 | SQS + MLFF: disordered ground state | Klemens disorder correction | `SCPHPhononInterface` |
| 5 | Self-consistent e-ph loop | Iterative feedback channels A+B | (automatic) |
| 6 | Monte Carlo UQ + Sobol indices | 5-parameter prior sampling | (automatic) |
| 7 | FEM device model: η(T_hot, T_cold) | 1-D finite-difference Newton-Raphson | (automatic) |
| 8 | Gap-signal diagnostics | Table-driven heuristic | (automatic) |

## Swapping in real calculation outputs

Once you have run an actual DFPT/DMFT/SCPH calculation, replace the surrogate
with a drop-in interface:

```python
from thermoelectric_cascade.interfaces import (
    DFPTBandInterface, DMFTTransportInterface, SCPHPhononInterface
)

# After running TRIQS/DFTTools, export T, S, sigma, kappa_e to CSV
dmft_interface = DMFTTransportInterface("triqs_transport.csv")

# After running ALAMODE + ShengBTE, export T, kappa_L to CSV
scph_interface = SCPHPhononInterface("shengbte_kappa.csv")

cas = Cascade(mat, layer2=dmft_interface, layer3=scph_interface)
result = cas.run()
```

## Carrier concentration optimisation

```python
scan = cas.scan_carrier_concentration(T_range=(300, 900))
print(f"Optimal n = {scan['n_opt']:.2e} cm⁻³, ZT_max = {scan['ZT_max']:.3f}")
```

## Three materials pre-loaded

```python
mat_vcc  = Material.from_paper()   # Cd1.6Cu3.4In3Te8 (Xi 2018)
mat_snse = Material.snse()         # SnSe (Zhao 2014) — near-instability
mat_cu2se = Material.cu2se()       # Cu2Se (Liu 2012) — superionic
```

## Uncertainty quantification

The UQ layer samples five uncertain parameters:

| Parameter | Prior | Physical meaning |
|-----------|-------|-----------------|
| xc_delta | Normal(0, σ_xc) | XC functional correction to E_g |
| U_delta | Normal(0, σ_U) | Hubbard U uncertainty |
| gruneisen_delta | Normal(0, 0.15γ₀) | Grüneisen parameter uncertainty → κ_L |
| tau_imp_factor | LogNormal(0, 0.5) | Impurity scattering time uncertainty → σ |
| disorder_factor | Normal(1, 0.2) | Klemens disorder strength → κ_L |

First-order Sobol indices identify which parameter dominates ZT uncertainty
at each temperature, directing further calculation effort.

## Running the tests

```bash
python thermoelectric_cascade/tests/test_cascade.py
```
