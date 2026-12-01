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

Generates the paper's 19 PDF figure files and the diffusion-landscape plot.
CSV/JSON files are written to `data/`, plots to `figures/`, LaTeX tables to
`tables/`, and restart files to `build/`. Model parameters are specified in
the scripts. Transport calculations resume from matching restart files.

Individual targets:

```sh
make figures PYTHON=python     # figures other than Figures 9 and 10
make transport PYTHON=python   # reservoir and prepared-beam transport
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
| 10 | `winding_transfer.py` |
| 11-12, 14 | `generate_figures.py` |
| 13 | `solve_contact_transparency.py` |
| 15-17 | `robustness.py` |
| 18 | `spectral_tests.py` |

`momentum_transport.py` contains the finite-channel solver;
`junction_transport.py` supplies shared operators. `momentum_scattering.py`
contains the multichannel scattering calculation. `kramers_hopping.py`
contains the single-doublet hopping model.

Run `python scripts/winding_transfer.py` for the thermal single-electron beam.
In `data/winding_transfer.csv`, columns such as `T_up_dn` give the probability
of transmission into up spin for an incident down spin. R denotes reflection;
exchange denotes a change in total oscillator energy.
`python scripts/winding_transfer.py --reservoirs` computes the two-Fermi-lead
currents with the full reference phonon spectrum.

`alignment_protocols.py` generates the active-turn requirements table,
paired-preparation dynamics, and resonant thermal-state comparison.
