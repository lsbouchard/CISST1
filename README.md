# CISST1

Reproducible calculations for **Bath-Controlled Barnett Alignment in Chiral Transport**,
by Mohamad Niknam and Louis-S. Bouchard. October 17, 2026 verified release;
repository synchronized October 22, 2026.

Repository: https://github.com/lsbouchard/CISST1

The paper develops a conditional Barnett/open-system transport mechanism.
Sun et al. provide a relaxation-time reference, not a requirement to reproduce
their material-specific experiment. The retained molecular pilot calculations
are exploratory and are not presented as a validated explanation of that film.

The minimal Overleaf ZIP is separate: it contains only self-contained `main.tex`
and the figure PDFs actually used by the paper. Bibliography and tables
are embedded in the TeX file. The codebase contains no manuscript PDF or
third-party publications. An optional diffusion landscape remains reproducible
but is not a manuscript figure.

## Reproduce

### Contact-strength sweep (Figure 9d)

`make contact-sweep` computes 15 contact strengths from 0.70 to 1.40 on
medium and fine electronic/phonon grids, checks charge/spin balance and the
matched response, reproduces the three original anchor points, and renders
Figure 9. Checkpoints are reused only when the calculation source hashes match.
The generated data and provenance are `data/momentum/contact_sweep.csv` and
`data/momentum/contact_sweep_parameters.json`. Run
`python scripts/plot_momentum_contacts.py` to validate and redraw the packaged
data without recalculating them. The shaded range is a numerical-grid
comparison, not a statistical confidence interval or rigorous error bound.

### Alignment budget and bath memory (October 17 revision)

`scripts/alignment_memory.py` solves a specified resonant spin-oscillator GKSL
model without fitting a spin lifetime. It generates the buildup, exponential
active-residence response, oscillator-cutoff checks, and relaxation-budget
comparison in `data/alignment_*.csv` and `figures/fig_alignment_memory.pdf`.
The oscillator reservoir uses a narrow-band constant Bose occupation; this is
not exact thermal detailed balance at every frequency or a PII2T spectrum.
`scripts/test_alignment_memory.py` checks the analytic vacuum solution, short-time
coefficient, positivity, stationary product, projection/resolvent identity,
residence integration, and the positive-generator polarizing-source bound.

```bash
python scripts/alignment_memory.py
python scripts/test_alignment_memory.py
```

The revised paper includes the molecular pilot's spin-basis nonconvergence and
the contact-origin response time. It does not claim that a joint prediction of
PII2T mobility, intrinsic T1, and absolute inverse voltage has been completed.

### Driven multiorbital model (October 11 extension)

`DRIVEN_MULTIORBITAL_RESULTS.txt` and `DRIVEN_MULTIORBITAL_DERIVATION.txt`
describe the new coherence-retaining Fock-SCBA calculation and its limitations.
The small projected Hamiltonian/population/physical-spin matrices are supplied
in `data/sun_material/driven/*/operators_*.npz`. These let the transport
calculations run without repeating the electronic-structure calculations.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_sun_driven.py --tag stack3p6 --orbitals 8 --spacing .002 --feedback --tolerance 1e-12 --occupation-tolerance 1e-8 --progress --label driven_8_d2_conserving
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_sun_driven.py --tag equilibrium --orbitals 8 --spacing .002 --feedback --tolerance 1e-12 --occupation-tolerance 1e-8 --progress --label driven_8_d2_conserving
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_sun_driven_response.py --tag stack3p6 --feedback --label response_8_d2_g30_conserving
python scripts/test_sun_driven.py
python scripts/summarize_sun_driven.py
```

The phonon occupations respond to electronic emission and absorption; no
measured spin lifetime is inserted. The matrix electron-phonon vertex is an
explicit site-potential extension of a monomer hole derivative, not the full
material coupling. The AC probe retains its electronic vertex correction but
holds those occupations fixed. Reported phase ratios describe a contacted
pair, not intrinsic T1. Normalized inverse response is not an absolute Sun
voltage. No bulk mobility is inferred from a single pair.
The generated truncated structures do not assign the experimental film's
handedness or packing, and the site-potential coupling is not the actual
momentum-resolved electron-phonon vertex. These prevent a complete material
test of the alignment mechanism. Its polarization is not an upper bound on
the experimental film. Separately, omitted cross-mode vibrational correlations
prevent a phonon-angular-momentum calculation; phonon circulation is not
required for the electronic helical-frame version of the mechanism.
The drivers default to the explicit retarded Fock expression with a symmetric
PV-difference kernel. Historical spectral-reconstruction controls require
`--retarded-form hilbert`. Early explicit controls used a truncated intermediate
PV transform; the preferred runs have labels ending in `conserving` and retain
their exact producer snapshots. The separate bare-spin Ward check is essential
for signals this small. Optional `--initial PATH` accepts a matching previously
regenerated Green-function cache; the commands above instead start from zero.

To regenerate the electronic operators, first regenerate the AO caches with
the electronic procedures below, then run `prepare_sun_driven.py --tag TAG`.
Interchain sliding operators additionally require:

```bash
python scripts/prepare_sun_sliding.py
OMP_NUM_THREADS=1 python scripts/sun_sliding_curvature.py
python scripts/run_sun_sliding_axis.py --axis x
python scripts/run_sun_sliding_axis.py --axis y
python scripts/analyze_sun_sliding.py
python scripts/sun_driven_orbital.py
python scripts/sun_driven_spin_balance.py
```

The sliding coordinates are rigid displacements of a generated pair, not
experimental normal modes. Their force/curvature diagnostic must be read
before assigning frequencies. Large Green-function and AO caches are omitted
from the release; all calculation inputs and small projected operators remain.
The orbital diagnostic uses the leading nonrelativistic L operator and checks
its sign and origin dependence. It is kept distinct from physical spin,
mechanical rotation and phonon angular momentum. The torque audit requires
regenerated Green-function caches and reports a separate spin Ward residual.

### Anharmonic dynamics and intersite transport (October 11 extension)

`ANHARMONIC_TRANSPORT_RESULTS.txt` reports calculated structures and transfer
matrices separately from conditional transport closures. No simultaneous
material-specific prediction of mobility, microscopic T1 and Sun's inverse
voltage is claimed. `ANHARMONIC_TRANSPORT_DERIVATION.txt` defines the operators,
units, projection, exact independent-hop limitations and coherent comparison.

```bash
OMP_NUM_THREADS=1 python scripts/sun_anharmonic_md.py
OMP_NUM_THREADS=1 python scripts/sun_md_step_check.py
OMP_NUM_THREADS=1 python scripts/sun_hindered_rotor.py
OMP_NUM_THREADS=1 python scripts/sun_hindered_rotor.py --refine
OMP_NUM_THREADS=1 python scripts/sun_rotor_band_check.py
OMP_NUM_THREADS=1 python scripts/prepare_sun_stack.py
python scripts/check_sun_structures.py
python scripts/sun_intersite.py
python scripts/sun_intersite.py --sdf data/sun_material/stack/stack_3.6.sdf --tag stack3p6
python scripts/sun_intersite_warm.py
python scripts/sun_localization_check.py
python scripts/sun_localization_check.py --tag stack3p6 --sdf data/sun_material/stack/stack_3.6.sdf
python scripts/sun_localization_check.py --tag thermal_final --sdf data/sun_material/anharmonic/dimer_0.5fs_seed20261012/final.sdf
python scripts/sun_intersite_downfold.py
python scripts/sun_coherent_control.py
python scripts/sun_coherent_control.py --tag stack3p6 --sdf data/sun_material/stack/stack_3.6.sdf
python scripts/sun_coherent_control.py --tag thermal_final --sdf data/sun_material/anharmonic/dimer_0.5fs_seed20261012/final.sdf
python scripts/sun_intersite_transport.py
python scripts/summarize_sun_anharmonic.py
python -m unittest discover -s scripts -p 'test_*.py'
```

The direct GFN2 dimer trajectory uses classical nuclei and an unthermostatted
production segment. The independent rigid-fragment rotor is a conditional
clamped potential, not a relaxed free-energy barrier. The stacked pair is a
coarse, frozen-fragment slip search at published spacing constraints, not an
experimental packing assignment. The PBE/X2C calculation and the GFN2 nuclear
surface are distinct approximations. Electronic calculations can take tens of
minutes per geometry on the local CPU; `--resume` reuses matching AO caches.
No thermostat time, artificial phonon linewidth or target 70 ps lifetime is
inserted as a predicted spin-relaxation rate. The elastic coherent control
scans assumed contacts; it does not calculate a phonon-dressed material response.
The extended localization uses repeat-population thresholds, allowing unequal
subspace ranks. Both orbital-window and partition-threshold sensitivities are
retained. In a static one-dimensional chain a site-dependent spin rotation
removes the SU(2) link: uniform spin can dephase while a spatial spin helix
persists. The nominal sqrt(D*tau) is therefore not a spin-attenuation length.
The thermal endpoint is one structure, not a converged transfer correlation
function. The release retains the new small MD trajectory archive; large AO
caches and SCF checkpoints remain regenerable from the supplied inputs.
The initial intersite producer is archived under `data/sun_material/intersite/`.
The active runner keeps resume-projection output separate from the original SCF
log and rejects caches not marked electronically converged.

### Material-model diagnostics (October 11 extension)

The generated one-, two-, and four-repeat PII-2T models are isolated,
hydrogen-capped, butyl-substituted oligomers. They are not atomistic assignments
of the measured chiral films. MMFF94 vibrations and classical trajectories are
structural diagnostics, not first-principles phonons or measured bath spectra.
Install `requirements-material.txt` for this extension.

```bash
python scripts/sun_oligomer_modes.py
python scripts/sun_harmonic_dynamics.py
python scripts/sun_oligomer_dynamics.py --repeats 4 --duration-ps 20
python scripts/sun_oligomer_dynamics.py --repeats 4 --duration-ps 20 --dt-fs .125
python scripts/test_sun_oligomer.py
```

The electronic checks require the AO caches regenerated by
`scripts/run_sun_fragment.py`. With PySCF available, run:

```bash
python scripts/refine_sun_derivative.py
python scripts/refine_sun_derivative.py --extra
python scripts/sun_physical_spin.py
python scripts/sun_projection_spectrum.py
```

The semiempirical force calculation and scalar carrier-mode couplings use
GFN2-xTB through `tblite==0.7.0`. The force worker is a separate process to
avoid incompatible OpenMP runtimes in the host SciPy and tblite builds.

```bash
OMP_NUM_THREADS=1 python scripts/sun_gfn2_modes.py --repeats 1
OMP_NUM_THREADS=1 python scripts/sun_gfn2_modes.py --repeats 2
OMP_NUM_THREADS=1 python scripts/sun_reorganization.py
OMP_NUM_THREADS=1 python scripts/sun_hole_phonon.py
OMP_NUM_THREADS=1 python scripts/sun_mode_linearity.py
python scripts/sun_vibration_validation.py
python scripts/sun_quantum_bath.py
python scripts/sun_hopping_kernel.py
python scripts/summarize_sun_vibrations.py
```

The current material calculation is summarized in `SUN_VIBRATION_RESULTS.txt`;
operator definitions and the unresolved physical assumptions are in
`PROJECTION_AND_VIBRATIONS.txt`. These extend, rather than validate, the older
synthetic transport calculation. Binary AO, Hessian and trajectory caches are
retained in the author workspace and are regenerated by the source scripts.
The finite-temperature check rejects the simple Cartesian harmonic treatment
of the softest GFN2 modes; the nominal hopping kernel is not a material result.
`sun_internal_geometry.py` provides a substantially faster geomeTRIC geometry
cross-check for the dimer (optional `geometric==1.1.1`).
Run `sun_internal_geometry.py --repeats 2`, followed by
`sun_gfn2_modes.py --repeats 2 --internal-start`, to avoid the slow Cartesian
optimization on future runs. This writes a separate `2_internal_modes` result;
`--geometry-only` independently verifies the imported gradient without
starting the Hessian. The original calculation producer is archived with data.

These checks separately assess displacement-step convergence, static orbital
truncation, and the physical-spin representation. They do not establish a
material-specific electron-phonon relaxation time. Do not combine electronic
derivatives at the old 30-degree geometry with modes at a different geometry.

Python 3.12 or later is required by the pinned dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/generate_figures.py
.venv/bin/python scripts/solve_contact_transparency.py
.venv/bin/python scripts/reciprocal_device.py
.venv/bin/python scripts/robustness.py
.venv/bin/python scripts/spectral_tests.py
.venv/bin/python scripts/hahn_transport.py
.venv/bin/python scripts/quantum_helix.py
.venv/bin/python scripts/hopping_transport.py
.venv/bin/python scripts/kramers_hopping.py
.venv/bin/python scripts/alignment_bounds.py
.venv/bin/python scripts/spatial_bath.py
.venv/bin/python scripts/validate_outputs.py
.venv/bin/python scripts/test_models.py
.venv/bin/python scripts/test_hopping_transport.py
.venv/bin/python scripts/test_kramers_hopping.py
.venv/bin/python scripts/test_alignment_extensions.py
.venv/bin/python scripts/test_junction_transport.py
.venv/bin/python scripts/validate_junction.py
```

The manuscript generators recreate eighteen figure PDFs, their CSV/JSON data,
and three tables. The separate junction generator below recreates its own data
and two additional figures.
Do not edit generated numbers. Change model inputs in the scripts and rerun.
PDF timestamps are stripped. Repeatability is tested on the same pinned runtime;
other BLAS libraries can change last digits, so validation uses tolerances.

## Models

### Field-transit bound and spatial bath

`scripts/alignment_bounds.py` implements the conditional thermal-flight bound
and its unique sharp envelope. The dimensionless budget is
`C = pi*N*hbar*c_zeta/(kB*T*T1)`; speed optimization holds the matched population
lifetime fixed, or uses a justified lower lifetime bound. A Hanle-fit time is
not automatically that lifetime. The hypothetical SI examples are not
experimental estimates. Stable logarithmic optimization also handles extreme
dimensionless budgets without exponential overflow.

`scripts/spatial_bath.py` resolves a reciprocal one-dimensional acoustic bath
sampled at axial speed `v_z`. It uses the shifted spectrum at `omega+q*v_z`,
not a Gibbs target imposed at the dressed gap. The exact boson operators and
normalization are given in the manuscript. The zero-speed spectrum matches
the collective model, but a moving path can invert the dressed population.
The sonic trajectory is singular and is excluded, including a guard band in
the plotted example. The 100-turn examples have small relaxation/gap and
relaxation/correlation-scale ratios. The correlation scale is a diagnostic,
not a rigorous error estimate for algebraic bath-correlation tails. Small
orbital recoil must separately be justified for a physical system.

`infer_affinity` reconstructs the sampled spectral asymmetry from calibrated
spin-flux polarization, dressed axis, active transit, and the matched rate.
It rejects saturation and inconsistent inputs. Eighteen new tests check
independent numerical maximization, asymptotics, SI conversion, spectral
quadrature, detailed balance, a full spin-generator exponential, reversal
symmetries, zero coupling, input validation, and affinity reconstruction.
The acoustic model also has an exact temperature-independent sign threshold:
inversion at supersonic speed is possible only if `c_zeta/(b_h*q_c) < 2`.
The alignment extension adds 18 numerical tests. The full suite now has 98
tests, including the momentum-resolved transport and response calculation below.

### Momentum-resolved finite channel and spin response

`momentum_transport.py` extends the static finite-channel model with reciprocal
cosine/sine SOC vertices at each phonon wave number. The thermal bath covariance
is fixed and its coherent mean is clamped to zero. The Fock diagram is treated
self-consistently in full spin/spatial matrices; Hartree displacement is omitted
in both the dc and response calculations. This is an explicitly stated model
boundary condition, not an unreported change to the older Hartree benchmark.

`spin_response` differentiates the same Fock functional at two energies. It
retains the response vertex and the causal real self-energy. Its output is the
complex physical-spin susceptibility and drain-spin response, not a lifetime
inferred from a one-electron linewidth. The field-removal curve and integrated
response time include contact escape. No measured or fitted T1 is inserted.
In `response.csv`, `omega` is probe energy `hbar*omega_physical/t`, not an SI
frequency. Susceptibility and charge-response columns have units `1/t`;
spin-weighted particle-rate responses and continuity residuals have units
`1/hbar`. Multiplying the spin-weighted particle rate by `hbar/2` gives the
angular-momentum current. Relaxation times use `hbar/t`.

```bash
make momentum PYTHON=.venv/bin/python
```

This recomputes all new dc and frequency samples, additional grid/window/cutoff
controls, independent two-oscillator scattering, and the four-panel figure.
It is slower than routine validation. `benchmark_momentum.py --resume` accepts
only a source-matched local checkpoint; checkpoints are not distributed.
`make validate` regenerates the plot from validated CSVs, runs all tests, and
recomputes a finite-q dc case and its ac response. The data under `data/momentum/`
are synthetic calculations, not experimental measurements. See
`MOMENTUM_RESULTS.txt` for numerical results, units and approximation limits.

### Microscopic feasibility controls

`scripts/kramers_hopping.py` tests a zero-field incoherent network with one
Kramers doublet per site. Time-reversal-even hop blocks have equal singular
values. Scalar phonon rates and unpolarized injection therefore do not produce
spin polarization, even with biased spin-independent injection and escape.
The doublet Pauli matrices are not identified with physical spin. Six tests
and 200 seeded finite-time samples validate this restricted model. This result
does not exclude coherent multiorbital transport or other resolved mechanisms.

`MICROSCOPIC_FEASIBILITY.md` records the evidence and remaining calculation.
`scripts/run_dirac_pilot.py --install DIRAC_SHARE_DIRECTORY --output OUTPUT`
runs six X2C/AMFI and spin-free finite-displacement SCF calculations on chosen
achiral H2S geometry. Recorded energies and inputs are under `data/dirac_pilot/`.
This is an engine test, not a calculation of polymer SOC matrix derivatives,
phonon spectra, T1, or CISS. It is deliberately not rerun by `make validate`.
Each run uses private temporary input and scratch directories. The default
output is `data/dirac_pilot`, and only fresh engine output is parsed.

`scripts/extract_sun_sources.py FIG3.xlsx FIG4.xlsx` reads publisher-provided
source workbooks using standard-library OOXML parsing. Download links and SHA256
hashes are recorded in `data/sun2024/provenance.json`. Original cells are retained;
the explicitly plotted fivefold ICISS scale is removed only in a derived CSV.
Mobility-axis labeling discrepancies remain flagged rather than silently fixed.
The publisher PDFs and XLSX files are not redistributed in the code bundle.
Supplementary Fig. S25 also reports approximately 100 ps ICISS fit times for a
separate R-D'/S-D' batch; these are not the main-text Figure 3 samples.

### Event-resolved hopping

`scripts/hopping_transport.py` separates active transfer maps from unbiased
spin loss during exponential waiting times. A fixed count of directed transfers
has an exact exit polarization; a Poisson event clock has a separate exact
time-domain population generator. The latter rate is `r_hop * (1 - a)`, not
`-r_hop * log(a)`. With no waiting loss, changing the hopping clock alone
does not change exit polarization at fixed event count and transfer map.

The generator writes `hopping_event_count.csv`, `hopping_waiting_loss.csv`, and
`fig_hopping_alignment.pdf`. Eight independent tests check Kraus completeness,
Choi positivity, full Bloch action, direct density-matrix iteration, waiting-time
quadrature, a population-generator exponential, a Poisson-count average, and
limiting cases. The illustrative target is not derived from a microscopic
hopping Hamiltonian and is not fitted to experimental lifetimes.

Sun et al., Nature Materials 23, 782-789 (2024),
doi:10.1038/s41563-024-01838-8, report main-text ISHE fit times of 25 +/- 5 ps
and 40 +/- 10 ps, and ICISS fit times of 2.5 +/- 0.5 ns and 0.9 +/- 0.1 ns
for S-PII2T and R-PII2T, respectively. These protocol-dependent Hanle parameters
are not automatically the dressed population time in the smooth-channel model.

The main mechanism is implemented in `hahn_transport.py`: a selected directed
helical trajectory samples a rotating Rashba interaction and Rashba-amplitude
fluctuations. Transforming both gives a stationary spin-plus-bath problem.
Weak-coupling thermal transition rates produce a dressed alignment target and
population relaxation time, followed by finite-transit outgoing spin polarization.
Hahn, Tenn, and Augustine (2006) motivate the rotating-interaction/relaxation
construction; the molecular coupling assumed here is not established by their
nuclear-spin calculation.

`Helix` accepts traversal frequency magnitude `omega`, signed mean SOC ratio `zeta`,
radius-to-pitch-parameter ratio `pitch_ratio`, fluctuating SOC rate `g`, bath
cutoff `omega_c`, temperature ratio `theta=kB*T/(hbar*omega_c)`, and signed
chirality/flow. Frequencies and `g` are in 1/s. The bath spectrum has units s.
The mean Hamiltonian and all jump operators are explicit 2-by-2 matrices;
`hamiltonian` returns H_rot/hbar in rate units. `rates()` returns the downward
and upward dressed-state rates and the normalized energy eigenvectors.
`polarization(time)` returns laboratory physical-spin Pz for unpolarized entry.
`target()` is undefined (NaN) when both rates vanish, whereas the finite-time
polarization correctly stays zero. Remove both mean and fluctuating SOC for the
zero-SOC limit. The API deliberately requires nonzero traversal frequency; it
does not extrapolate a selected-trajectory model into an equilibrium junction.

`bath="covariant"` uses a Rashba-amplitude coupling rotating with the sampled
helix. `bath="lab_fixed"` uses a distinct laboratory sigma_x coupling, including
both frequency-shifted sideband rates. These are different physical baths,
not different coordinate descriptions of the same bath. `jumps()` implements
the covariant model's complete secular dissipator, including dephasing.

`flight_response(gamma, transit, frequency)` returns the dimensionless complex
exit/target response for harmonic target modulation at fixed axis and population
rate, using exp(-i*frequency*t). Rates/frequencies are in 1/s and transit is in s.
Its transit numerator is retained; the single-pole result is only a long-flight
limit. Current modulation generally changes more than this target alone.

The three main figures and their CSV/JSON data cover alignment, the joint
mean/fluctuating SOC limit at finite transit time, and bath-dependent finite
transit versus stationary polarization. Parameters are synthetic reference
units, not experimental molecular estimates. The model gives a dissipative
spin polarizer, not unequal coherent elastic transmission eigenvalues.
Inverse CISS still requires matching orbital occupations and reservoir feedback;
it cannot be inferred by reversing this trajectory formula alone.

## Transport Extensions

`generate_figures.py` implements the stated constants, hypothetical
trajectory-substituted Barnett estimate, one-mode frequency response, and
closed-form drift/diffusion laws. A kinematic diffusion length does not establish
continuum validity at a molecular scale.

`solve_contact_transparency.py` solves `u'' - Pe*u' - u + 1 = 0` with independent
total-flux Robin contacts or two absorbing endpoints. Length is measured in
`sqrt(D*T1)`, `Pe = v*sqrt(T1/D)`, and `tau_i = kappa_i*sqrt(T1/D)`.
Reported contact fluxes point outward. Endpoint-anchored exponentials and stable
roots avoid overflow in the tested long-layer/high-drift regimes. Prescribed
drift is not automatically an equilibrium Onsager model.

`reciprocal_device.py` implements the equilibrium, zero-field, drift-free
three-port model. `Device` takes SI inputs: length [m], D [m^2/s], gamma [1/s],
susceptibility [J s^2/m^3], kappa [m/s], conversion a [C/m^3], and conductance per
area G [S/m^2]. Examples use synthetic dimensionless reference units, recorded
in `data/device_parameters.json`. The state has `cells` components.
`response(omega)` returns a complex 3-by-3 admittance and a `cells`-by-3 state
response, mapping `(V, h_L, h_R)` to `(j_c, I_L, I_R)`. Both spin currents point
inward, and `h_i = mu_spin_i/hbar` has frequency units.

```python
import sys
sys.path.insert(0, "scripts")
from reciprocal_device import Device, slowest_pole, infer_parameters

device = Device(cells=120, geometry="lumped")
Y, states = device.response(omega=1.0)
short_rates = device.decay_rates(load=0.0)
open_rates = device.decay_rates(load=float("inf"))
rate = slowest_pole(length=1.0, D=1.0, gamma=0.2, kappa=1.0)
local_device = Device(cells=120, geometry="local")
```

`slowest_pole` is the exact lowest symmetric Robin pole. `infer_parameters`
fits positive D, gamma, and kappa to a thickness series with known log-rate
uncertainty. It returns the SciPy fit, Jacobian singular values, and local
log-parameter covariance. Geometric-mean data scales make the fit independent
of the input units; parameter values are returned in those input units.
Dimensionless log parameters are bounded to [-12, 12], and the scaling factors
are recorded in `fit.parameter_scales`. Failed, boundary-limited, or numerically
rank-deficient fits are rejected. SI-unit invariance is regression-tested.
A full-rank Jacobian does not exclude poor conditioning, model error, parameter
drift across samples, or incorrect mode identification.

`geometry="lumped"` denotes reversible coupling of all spin elements to one
voltage port. `geometry="local"` denotes a uniform series conductor with
sigma = G*length and beta = a*length. The latter adds
`(beta**2/sigma)*(h - mean(h))` to spin loss, as required by local charge
conservation. Fast charge response alone does not make these geometries equal.
`stiffness()` returns capacity per cell, the full symmetric loss matrix, port
coupling matrix, and bare port conductances. Both geometries obey the same
passivity, reciprocity, and resistive-load determinant identities.

`asymmetric_pole` computes the lowest scalar Robin rate for unequal finite
contacts. It intentionally excludes local electrical feedback. It is validated
against a separate finite-volume discretization, including a reflecting end.

`robustness.py` generates contact-misspecification fits, restricted-length
information matrices, asymmetric port responses, comparisons of the two
electrical geometries, and the dynamic-capacity counterexample. It replaces
roundoff-only plots with physical contact asymmetry. The same-model noisy
recovery data remain available as a regression example, not a robustness claim.

## Quantum Completion and Applicability

`quantum_helix.py` constructs a static, symmetrized orbital-spin Rashba Hamiltonian
and its conserved screw generator Q=p_phi+Sz. `fourier_operators` returns
H/hbar [1/s], Q/hbar, and Sz/hbar on 2*(2*cutoff+1) Fourier-spin basis states.
`sector_hamiltonian` returns the exact 2-by-2 fixed-Q bulk fiber, including
orbital kinetic recoil. `sector_polarization` gives a pure +/-z preparation's
spin dynamics, with longitudinal relaxation, dephasing, and coherent precession.
`common_momentum_polarization` averages the two Q sectors of an unpolarized
beam with the same physical incident orbital momentum. It is a fixed-time
bulk spin calculation, not a finite-junction transmission solver.

The trajectory approximation needs I_h*abs(Omega)/hbar >> 1, not merely a large
equivalent field. The assumed free-electron-mass DNA-like geometry gives only
0.0668 at 1e13 assumed steps/s. The effective mass, physical channels, and
occupations must be established independently. Generated SI scale data use
CODATA 2022 m_e=9.1093837139e-31 kg as an illustrative mass, not a molecular fit.

`alignment_turns(fraction, rate_over_rotation)` computes the constant-flight
active-turn requirement. The reference rate needs 326 turns per T1 and 751
turns for 90% of its stationary target; ten turns give Pz=0.02914, not 0.96536.
Contact storage counts only while the same active helical generator persists.
The new figure and CSVs expose these two independent applicability conditions.
Generic spatial phonons can scatter between Q sectors and require a different
reservoir-resolved kinetic model. No inverse-CISS coefficient is inferred from
this conditional forward polarization.

## Scientific Assumptions

`spectral_tests.py` provides `spectrum(device)`, the modal port decomposition;
`tail_bracket(rate, weight, dc_tail, cutoff, alpha)`, a deterministic bracket
on the first electrically visible loaded rate; and `series_correction`, the
positive local electrical loss for piecewise-constant nonuniform coefficients.
The bracket takes rate/cutoff in 1/s, weight in S/m^2/s, residual dc conductance
in S/m^2, and alpha = R/(1+R*G) in ohm m^2. It raises an error when its sufficient
gap condition fails. The caller must independently establish the omitted-rate
cutoff; an absent fitted peak is not evidence of a gap. Measurement and model
uncertainty are not part of the returned interval.

The spectral example exports every modal weight, frequency sample, and load
bound to CSV, and records the inputs in `spectral_parameters.json`. The loaded
rates are calculated by direct diagonalization, separately from the bounds.
No measurement is fitted. The weighted local correction is independently tested
against charge conservation, the uneliminated field, and electrical power.

`Device` assumes a matched scalar spin mode and susceptibility, constant
coefficients, Markovian bulk relaxation, passive contacts, and a specified
electrical geometry with charge response faster than the spin bandwidth.
Fast-sector elimination generally changes dynamic capacity: a stable static
Schur complement is not by itself the observed inverse relaxation time.
The conversion vertex is an input, not derived from chirality or trajectory
curvature. Physical spin, orbital angular momentum, total electronic angular
momentum, mechanical rotation, and Kramers pseudospin are distinct.

The same-device cross coefficients satisfy `Y_cL = -Y_Lc` with the stated port
directions. Symmetric contacts and an even source give common spin conversion
while the differential response cancels. A passive resistive electrical load
adds a positive-semidefinite term to the decay operator. This prediction does
not cover circuit memory, finite-bias nonlinear response, or contact/material
changes with load.

For a finite model, the product of all loaded-to-short-circuit pole ratios is
`(1 + R*Ycc(0))/(1 + R*G)`. In a truly uniform single-node limit,
`lambda_open/lambda_short = Ycc(0)/G`. An apparently dominant measured pole does
not justify this last formula if other electrical spin modes carry dc weight.
The bare G must be independently calibrated or resolved in a suitable frequency
window. Neither identity uniquely identifies CISS.

More usefully, every simple short-circuit pole has initial load slope equal to
its electrical spectral numerator weight. These electrical self-response weights
are nonnegative; arbitrary spin-detector and cross-response weights need not be.
An isolated visible pole also gives a rank-one signed three-port numerator;
degeneracy replaces its pairwise factorization equality by an inequality.
Dark modes and mode crossings must be tracked explicitly. These statements
require a self-adjoint relaxation generator and a memoryless electrical load,
not merely passivity. The manuscript generalizes the construction to nonuniform
layers and to several kinetic distribution modes with physical-spin readout.

The thickness data are **synthetic**, with seed 20260904 and 2% Gaussian noise
in log rate. No experimental amplitude or fitted experimental relaxation time
is claimed. Fit uncertainties are conditional on the model and known noise.

## Finite Junction Benchmark

The separate finite-junction calculation is documented in
[JUNCTION_BENCHMARK.md](JUNCTION_BENCHMARK.md). It does not alter the manuscript's
figures or silently identify steady-state transport with a scalar T1.

```bash
make junction
make junction-validate
make junction-figures
```

`junction_transport.py` retains all spatial and physical-spin matrix elements
in a self-consistent Fock+Hartree electron-phonon calculation. The static helix
has spin-independent Fermi leads and a thermal Rashba-amplitude bath. No spin
target or additional Barnett Zeeman term is inserted. The solver exposes charge,
energy, and spin-torque balance, spin accumulation, gross spin extraction, and
net drain spin per particle as distinct observables. Matrices have dimension
`2*sites`; energy is in t, time in hbar/t, and particle flux in t/hbar.

`benchmark_junction.py` regenerates five CSVs and parameter metadata under
`data/junction/`, and two figure PDFs under `figures/junction/`. Every plotted
parameter point is resolution-checked. The full scan is slower than the unit
tests. To resume an interrupted scan, use
`python scripts/benchmark_junction.py --resume`; checkpoints are accepted only
for identical solver sources, runtime, controls, and inputs. The default
`make junction` recalculates from scratch. Checkpoints are not distributed.
`make junction-figures` first validates the stored data, including a fresh
transport case, then redraws both figures without repeating the full scan.
Parameter metadata records the producing source hashes and numerical runtime.

Independent tests include elastic scalar-gauge reduction, Landauer current,
thermal detailed balance, frame invariance, full multichannel scattering
unitarity, and a dilute-beam comparison of SCBA and exact phonon scattering.
Both this benchmark and its parameter map are synthetic, not a material fit.

## Verification

`validate_outputs.py` recalculates every series and all three tables and rejects
nonfinite residuals and incomplete samples. `test_models.py` also checks an
independent boundary-value solver, limiting cases, extreme contacts, corrupted
data, power balance, reciprocity, passivity, mesh convergence, load-dependent
eigenvalue ordering, and identifiability.
Tests additionally cover unequal-contact root convergence, local feedback,
both-geometry power balance, determinant identities, and misleading fits under
contact-model misspecification. Spectral tests include reconstruction,
residue factorization, load-slope/interlacing checks, 80 randomized tail-bound
cases, SI rescaling, dark/degenerate modes, nonuniform local power balance, and
multimode kinetic projection with a controlled fast conductivity background.
The core suites cover the device model, junction transport, hopping,
Kramers-hopping controls, bath/bound calculations, finite-momentum response,
and finite-memory alignment. Full unittest discovery in the release
environment passes 171 tests, including the exploratory material extensions.
Mechanism tests check the exact spin-frame
transformation, thermal KMS balance and stationary Gibbs state, direct master
equation integration and positivity, laboratory/rotating open-system covariance,
zero SOC and reversal symmetries, lab-fixed sideband cancellation, residence-time
averaging, finite-flight frequency quadrature, screw-coordinate bookkeeping,
physical-unit rescaling, invalid inputs, and weak rate/gap ratios.
Additional independent quantum tests check Hermiticity, screw conservation,
time-reversal symmetry and zero equilibrium spin, exact Fourier-block matching,
the fluctuation vertex, matrix-exponential spin dynamics, common-momentum
preparation, and the finite-turn constraint. Signed Rashba coefficients and
overflow-safe large finite electrical loads have regression coverage.
The GitHub Actions workflow runs `make validate`: it regenerates manuscript
figures, runs the core tests, validates stored junction samples, and recomputes old and finite-q cases
on Python 3.12 and 3.14. The full junction scan is a separate, slower command.
CI verification is separate from the author-side PDF build.

The author workspace additionally has the BibTeX manuscript and a `make pdf`
target. The minimal Overleaf archive needs pdfLaTeX and REVTeX4-2, not Python or
BibTeX. No redistribution license has yet been selected for the public code.

## Physical-scale feasibility extension

`FEASIBILITY_RESULTS.txt` separates completed calculations from a material fit.
The new files do not replace the manuscript's original finite-q benchmark.

```sh
make feasibility-check
python scripts/scan_transport_feasibility.py --no-response --max-sites 9 --resume
python scripts/scan_transport_feasibility.py --label compact_N5_noise0.05 --spacing 0.005
```

The eight additional tests check FFT contractions against the original solver,
off-grid thermal detailed balance, positive self-energies, zero equilibrium
lead spin current, matched response, Kramers-block spin dynamics, and contact
scaling. They are separate from the 98 manuscript tests.

The acoustic spectrum has a specified sound speed and lattice cutoff. Its
positive energy-bin quadrature preserves symmetrized spatial covariance and
thermal detailed balance. Energy/momentum discretization still requires grid
refinement. Source-hashed JSON records include failures as well as converged
calculations. `data/transport_feasibility/rejected_interpolation_screen/`
preserves an exploratory interpolation method that failed the equilibrium-spin
control; those results must not be used as physical predictions.

Longer weak-contact channels use the dilute, energy-secular limit while keeping
each full Kramers doublet and the projected physical spin. The bath vertices
and their decay matrix are calculated, not replaced by a fitted spin target.
Contact-attached decay, bulk decay, and experimental Hanle-fit times remain
distinct. The separate rate-matched hopping channel is an illustrative fitted
control, not a derivation from the acoustic bath or an explanation of ICISS.

## Public-data and electronic-structure extension

`SUN_MATERIAL_DERIVATION.txt` defines the scalar/SOC phonon vertices and the
finite-film Hanle forward problem. `SUN_MATERIAL_RESULTS.txt` reports the
completed calculations and their limitations. These exploratory calculations
are separate from the manuscript and are not a material-specific CISS prediction.

```sh
make material-check
make material-data
python scripts/prepare_sun_fragment.py
python scripts/run_sun_fragment.py
python scripts/analyze_sun_active_space.py
python scripts/analyze_sun_active_space.py --orbitals 12
python scripts/analyze_sun_active_space.py --orbitals 16
python scripts/analyze_sun_active_space.py --orbitals 24
python scripts/sun_detector_dynamics.py
python scripts/summarize_sun_material.py
```

The first two commands need only the base requirements. Fragment generation
needs RDKit; electronic calculations additionally need PySCF and h5py (see
`requirements-material.txt`). On Apple Silicon, a working local PySCF build
may require `DYLD_LIBRARY_PATH` pointing to Homebrew's libomp. The author run
used the local PySCF 2.14.0 installation, two threads, PBE/def2-SVP, grid level 2,
spin-free X2C scalar screening and contracted-basis one-electron X2C SOC.

The five-point torsional calculation uses a generated 68-atom capped repeat,
not an experimental assembly. It writes four 8x8 matrices of derivatives in
eV/rad at each of two displacement sizes. They are NOT quantized mode vertices,
a measured Rashba coefficient, or a calculated material T1. Normal modes,
packing, full sidechains, two-electron SOC, and subspace/basis convergence remain
outstanding. `--resume` checks source and geometry hashes before cache reuse.
Raw AO caches and SCF checkpoints remain in the author workspace; the lean
code release retains the regenerating inputs, text logs, CSV matrices and
provenance, but excludes these large regenerable binary caches.

The full-AO-transport pilot has a 28% scalar displacement sensitivity and is
not converged. The separate `analyze_sun_active_space.py` calculation defines a
geometry-dependent spectral projector and transports that eight-orbital space;
its scalar and SOC derivatives change by about 0.06% on halving the step.
Moving-projector SOC terms are included, so its vertex definition differs from
the fixed-projector pilot. Neither result is a material phonon coupling.
The 8/12/16/24-orbital window comparison shows that the SOC vertex remains
window-sensitive even though the step check is good. Compare the same central
eight orbitals via `active_window_sensitivity.csv`; full-window matrix norms
alone are misleading because the matrix dimension changes.
`verify_sun_restart.py` checks that resuming preserves logs and binary caches
and reproduces the derivative matrices. The archived original producer under
`data/sun_material/electronic/` is retained for source-hash provenance; the
active runner fixes its log-overwriting-on-resume issue without changing SCF physics.

`sun_hanle.py` fits the actual published Figure 3 cells, not the Table III
batches. It distinguishes spin-flux and spin-density detection, uses a
3x3 Bloch-diffusion solver with two Robin interfaces, and records assumed film
thickness, diffusion and FMR geometry. Amplitudes/offsets are fitted: these are
normalized-shape consistency tests, not absolute voltage predictions or new
microscopic lifetime measurements. No unpublished author data are used.
`sun_detector_dynamics.py` computes the corresponding zero-field pump-removal
transients: flux detection rejects the uniform mode and can decay much faster
than density detection with the same microscopic lifetime. This prediction
assumes reflecting boundaries after removal and is conditional on fitted inputs.
The 15 additional tests cover boundary balance, analytic limits, the electron
precession sign, detector weighting/transients, Pauli decomposition and vertex units.
