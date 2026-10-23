# CISST1

Code for *Bath-Controlled Barnett Alignment in Chiral Transport*, by
Mohamad Niknam and Louis-S. Bouchard.

## Install

Use Python 3.12 or later. Run from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce

```sh
make reproduce PYTHON=python
```

Generates the paper's 18 PDF figure files and the diffusion-landscape plot.
CSV/JSON files are written to `data/`, plots to `figures/`, LaTeX tables to
`tables/`, and restart files to `build/`. Model parameters are specified in
the scripts. Transport calculations resume from matching restart files.

Individual targets:

```sh
make figures PYTHON=python     # figures other than Figure 9
make transport PYTHON=python   # Figure 9 and its 15-point contact sweep
make test PYTHON=python        # unit tests
```

## Figure Sources

| Paper figure | Script in `scripts/` |
| --- | --- |
| 1-2 | `hahn_transport.py` |
| 3 | `alignment_memory.py` |
| 4 | `hahn_transport.py`, `plot_hahn_baths.py` |
| 5 | `spatial_bath.py` |
| 6 | `quantum_helix.py` |
| 7 | `alignment_bounds.py` |
| 8 | `hopping_transport.py` |
| 9 | `benchmark_momentum.py`, `contact_sweep.py`, `plot_momentum_contacts.py` |
| 10-11, 13 | `generate_figures.py` |
| 12 | `solve_contact_transparency.py` |
| 14-16 | `robustness.py` |
| 17 | `spectral_tests.py` |

`momentum_transport.py` contains the finite-channel solver;
`junction_transport.py` supplies shared operators. `momentum_scattering.py`
contains the multichannel scattering calculation. `kramers_hopping.py`
contains the single-doublet hopping model.

`alignment_protocols.py` generates the active-turn requirements table,
paired-preparation dynamics, and resonant thermal-state comparison.
