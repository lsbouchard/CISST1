# CISST1

Code for *Bath-Controlled Barnett Alignment in Chiral Transport*, by
Mohamad Niknam and Louis-S. Bouchard.

Calculation/plotting code and tests only. No saved results, manuscript, internal
notes, or exploratory material-study archive is required. Model inputs are
specified in the scripts.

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

This calculates the model results, generates all 18 PDF figure files used in
the paper (plus the diffusion-landscape diagnostic), and runs numerical checks.
It writes CSV/JSON data to `data/`, plots to `figures/`, LaTeX tables to `tables/`,
and restart checkpoints to `build/`. These generated directories are ignored
by Git. No downloaded data or electronic-structure installation is needed.

The finite-channel SCBA and frequency-response calculations are substantially
slower than the other figures; allow hours, depending on hardware. One
BLAS/OpenMP thread is used by default to avoid oversubscribing small matrices.
Rerun the same command after interruption: compatible transport checkpoints
are reused. Use a fresh checkout for a completely uncached calculation.

For a shorter check excluding the Figure 9 transport scan:

```sh
make quick PYTHON=python
```

Other commands:

```sh
make test PYTHON=python        # mathematical and solver regression tests
make transport PYTHON=python   # Figure 9, including the 15-point contact sweep
make validate PYTHON=python    # check results after complete regeneration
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
| 14-15 | `reciprocal_device.py` |
| 16 | `robustness.py` |
| 17 | `spectral_tests.py` |

`momentum_transport.py` is the finite-channel solver; `junction_transport.py`
supplies shared operators. `momentum_scattering.py` supplies independent
scattering controls. `kramers_hopping.py` checks doublet symmetry. The older
junction benchmark supports a solver regression test.

## Interpretation

These are specified theoretical models, not material-specific fits to Sun's
polymer. Physical spin, Kramers pseudospin, and orbital/mechanical angular
momentum are distinct. A Hanle-fit time is not automatically a population T1.
Figure 9 shading compares two numerical grids, not statistical confidence
limits. Validation uses tolerances because BLAS/platform differences can change
the final digits. Do not edit generated numerical values by hand.
