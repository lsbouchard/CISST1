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
make long-helix PYTHON=python  # long-channel spin, charge and population times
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

`long_helix_sweep.py resolution` generates the DNA-length table. Energies are
in meV and times in ps. The CSV field `T1_beam_e_ps` denotes the branch-contrast time in Table V: the e-folding time of the difference
of opposite dressed populations prepared in the incident orbital distribution;
`transit_R_ps` is the mean first-passage time conditional on transmission.
`P0`, `D22`, and `T` are fractions. The `time` calculation writes the full
population contrast and physical axial spin versus time. `long_helix_discrete.py`
extends the original finite two-oscillator scattering calculation at fixed
bond and contact parameters.

`python scripts/long_helix_sweep.py strain` calculates the fixed-twist
longitudinal-strain vertices and their spin and charge response. The scalar
and spin-dependent vertices act on the same normal coordinate.
