# Change log

## GitHub synchronization - 2026-10-22

- Published the verified October 17 code/data release, including finite-memory
  alignment, the 15-point two-grid contact sweep, and all subsequent figure fixes.
- Clarified the scope of the material pilot and updated stale README test counts.
- Kept generated figures/tables and working caches outside version control;
  the source generators and packaged input/output data remain reproducible.

## Contact-symmetry plot clarification - 2026-10-17

- Removed the duplicate legend from Figure 14(b), leaving the exact-zero
  symmetric-contact curve unobstructed. Panel (a)'s color key serves both.
- Clarified that the nearly flat ratio cancels the largely shared frequency
  roll-off; the panel diagnoses contact asymmetry, not another relaxation time.
- Changed the panel title to describe contact-asymmetry contrast. No model
  parameters or response data were changed to exaggerate the variation.

## Resolved contact dependence - 2026-10-17

- Replaced Figure 9(d)'s three contact settings with 15 independently solved
  settings from 0.70 to 1.40 in steps of 0.05, each on medium and fine grids.
- Recomputed the three original anchor settings as consistency checks.
- Added a shaded medium/fine numerical-grid range, not a statistical confidence
  interval; its physical width is preserved even when below the line width.
- Added contact_sweep.py, plot_momentum_contacts.py, generated CSV/provenance,
  and make contact-sweep. The archived solver and original benchmark sources
  remain unchanged so their recorded provenance is preserved.

## Figure presentation - 2026-10-17

- Moved Figure 3(c)'s legend below the upper curve, at the right.
- Expressed Figure 4(b) in percent, removing the exponent/title collision.
- Put Figure 5's near-sonic shading below all curves and calculated a continuous
  collective reference, with its own generated CSV. The spatial-bath exclusion
  remains explicit rather than interpolating across an unevaluated interval.
- Redesigned Figure 13 with distinct electrical, spin and relaxation pathways,
  inward-positive spin-current arrows, and clearer typographic hierarchy.
- Retained the existing certified numerical-bound band. Deterministic curves
  without estimated input uncertainty or sampling variance are not given
  invented statistical bands.

## Alignment budget and resolved bath memory - 2026-10-17

- Derived the qubit polarizing source from the imaginary antisymmetric part of
  a positive Kossakowski matrix and bounded it by directional relaxation.
- Added a collinear relaxation budget separating aligning and unbiased rates.
- Solved a finite-memory resonant spin-phonon model and independent active-exit
  resolvent; retained the narrow-band thermal approximation explicitly.
- Verified the vacuum analytic solution, quadratic onset, oscillator cutoff,
  complete positivity, and exact projected memory-resolvent identity.
- Added the molecular pilot's negative convergence result to the manuscript,
  instead of presenting it as a quantitative explanation of Sun's data.
- Updated the literature comparison for the October 2026 Acharya and van
  Schilfgaarde preprint, distinguishing equilibrium from linear response.

## Driven multiorbital phonon dressing - 2026-10-11

- Added molecular multiorbital Fock-SCBA with causal self-energy and kinetic
  phonon occupations computed from the same electron-hole transitions.
- Retained orbital coherence and picture-changed physical spin for generated
  intrachain and interchain geometries; supplied small projected operators.
- Added matched DC charge/spin response, occupation feedback and AC electronic
  vertex corrections, with explicit contact and fixed-phonon limitations.
- Added charge/energy balance, equilibrium detailed-balance, finite-difference
  response, operator symmetry and spin-charge reciprocity tests. The complete
  suite passes 159 tests.
- Corrected the finite-window retarded Fock discretization using a symmetric
  principal-value difference kernel; added independent bare-spin conservation
  tests that detect errors hidden by a closed total stationary spin budget.
- Retained the earlier discretizations as labelled numerical controls. Reported
  the unconverged orbital-basis dependence of the small spin signal and the
  persistence of the contacted phase response when SOC is removed.
- Added independent interchain sliding electronic derivatives and a local
  structural force/curvature diagnostic rather than assigning assumed modes.
- Distinguished scalar phonon heating from directed vibrational angular momentum.
- Added canonical electronic orbital-moment and physical-spin torque diagnostics,
  explicitly separating both from mechanical rotation and phonon angular momentum.
- Added full-AO overlap alignment for nested interchain force operators, retaining
  raw matrices and reporting the removed zero-field symmetry noise.
- Preserved original experimental data and manuscript. No bulk mobility,
  intrinsic T1 or absolute experimental inverse-voltage prediction is claimed.

## Anharmonic dynamics and intersite transport - 2026-10-11

- Added direct GFN2 dimer dynamics and an identical-initial-state NVE timestep
  check, without a harmonic force approximation or a production thermostat.
- Added a conditional inter-repeat torsional potential, refined near its
  minimum, and independent periodic-grid/plane-wave quantum-rotor checks.
- Constructed explicitly labelled slipped interchain pairs at public spacing
  constraints, keeping this distinct from the covalent intrachain dimer.
- Added scalar/SOC transfer projections, physical-spin picture change and an
  energy-dependent, norm-corrected Feshbach projection check.
- Separated equal-rank from population-threshold localization, tested the
  full occupied space and varied the population cutoff instead of forcing
  identical ranks on the two molecular sites.
- Derived charge diffusion and spin decay from the same transfer operator,
  distinguishing exact rate ratios from unvalidated absolute Marcus rates.
- Corrected the interpretation of uniform spin-mode decay: static 1D links
  support a conserved spin helix, so sqrt(D*tau) is not an attenuation length.
- Added an elastic multiorbital contact-sensitivity control retaining coherence,
  without claiming that it supplies a phonon self-energy or microscopic T1.
- Added numerical tests, source data, operator definitions and a results report.
  No experimental source values or manuscript claims were overwritten.

## Projection, polymer modes and thermal validity - 2026-10-11

- Extended relativistic fragment finite differences to +/-0.25, +/-0.125 and
  +/-0.0625 degrees; preserved the original producer and caches.
- Tested static SOC projection through all 690 scalar orbitals and explicitly
  picture-changed physical Dirac spin, with independent integral checks.
- Generated connected 1/2/4-repeat PII-2T oligomers with provenance and stable
  MMFF local minima; implemented projected Hessians and timestep-tested dynamics.
- Rejected quantitative MMFF vibrational matching after a public carbonyl
  Raman benchmark; added stationary GFN2-xTB structures and Hessian refinement.
- Added a geomeTRIC internal-coordinate geometry cross-check and isolated the
  native force worker to avoid conflicting OpenMP runtimes.
- Calculated charge-state reorganization, 198 scalar hole-mode couplings,
  quantum displacement correlations, and a conditional hopping kernel.
- Checked charge-mode derivatives against energy differences and tested the
  harmonic expansion at thermal amplitudes. The soft Cartesian modes fail;
  nominal harmonic hopping estimates are not accepted material predictions.
- Added projection/downfolding and operator definitions, reproducible outputs
  and tests. No material spin lifetime, polarization or agreement with Sun's
  spin experiment is claimed. The manuscript and original source data remain
  unchanged pending a validated spin-dependent transport calculation.

## Polymer fragment and published Hanle source data - 2026-10-10

- Added a labelled, generated E-isoindigo-bithiophene capped-repeat model and
  five-point relativistic PBE calculation using the local PySCF installation.
- Exported overlap-aligned scalar and one-electron SOC torsional derivatives
  with displacement, Hermiticity and time-reversal diagnostics. These are not
  quantized phonon vertices or a material-specific relaxation calculation.
- Derived dimensioned electron-phonon vertices, including same-mode scalar/SOC
  interference, active-space projection and physical-spin picture-change limits.
- Added charge constraints from the published table without hiding conflicting
  orientation labels or treating inferred carrier density as independent data.
- Implemented the finite-film 3x3 Bloch-diffusion solution with Robin contacts;
  fitted published Hanle cells under explicit thickness and detector scenarios.
- Tested a shared-lifetime flux/density detector alternative without claiming
  that a fitted amplitude derives the microscopic inverse-CISS mechanism.
- Derived the corresponding pump-removal diffusion-mode expansion and exported
  conditional flux/density transients with the same fitted lifetime.
- Diagnosed a 28% scalar step sensitivity in full-AO transport; retained it as
  an unconverged pilot. Added a separately defined moving spectral-active-space
  derivative with approximately 0.06% scalar/SOC step changes and a projector test.
- Tested 8/12/16/24-orbital windows and retained the remaining SOC sensitivity;
  no converged material vertex or relaxation rate is claimed from the fragment.
- Fixed restart log preservation and verified identical matrices on cache reuse.
- Added fifteen independent tests and kept the manuscript sources unchanged.

## Physical-scale feasibility study - 2026-10-10

- Added room-temperature acoustic-bath scans in physical units, two geometry
  scenarios, contact and coupling variations, and explicit numerical checks.
- Added a thermal-balance-preserving FFT contraction backend. Quarantined an
  exploratory off-grid interpolation scheme after an equilibrium-spin control
  detected an artifact; the original manuscript solver remains unchanged.
- Derived the dilute energy-secular limit of the same Kramers-resolved bath,
  retained physical-spin projections, and tested lengths up to 64 nm.
- Added matched-contact decay calculations, a completely positive fitted
  hopping control, and conditional thermal length/relaxation constraints.
- Kept conversion coefficients, transmitted polarization, bulk relaxation, and
  contact-attached response distinct. No material-specific fit is asserted.

## Finite-momentum transport and matched response - 2026-10-10

- Computed finite-channel transport with reciprocal momentum-resolved thermal
  SOC fluctuations and Fermi reservoirs, retaining all spatial/spin coherences.
- Derived and solved the two-energy response vertex of the same self-consistent
  Fock functional. Exported spin accumulation, drain-spin response, field-removal
  dynamics and an integrated response time without inserting a fitted T1.
- Specified the zero coherent phonon mean and omitted Hartree displacement in
  both stationary and response equations. Kept the older Fock+Hartree benchmark
  and its source data unchanged.
- Added medium/fine dc and full frequency runs, finer-grid and cutoff/window
  controls, a two-oscillator scattering reference, and 15 independent tests.
- Checked elastic field-removal dynamics against direct unitary evolution in
  a finite channel with long leads, independently of the frequency solver.
- Derived and verified the regular weak-noise separation: spin output vanishes
  quadratically while the contact-attached response time has a finite limit.
- Added a full-width four-panel figure, finite-channel results in the main text,
  and explicit operators/units/response derivations in Appendix P.
- Removed the requested wording from the manuscript. Retained the distinction
  between contact-attached spin decay and the active population alignment time.

## Bath and field-transit audit - 2026-10-10

- Derived the thermal field-transit bound, its unique sharp optimum, and its
  small-budget asymptotics. Distinguished a pointwise bound from optimizing
  speed with an unjustified constant experimental lifetime.
- Derived wavevector-resolved sampled detailed balance and a spectral-support
  criterion for preservation of the thermal alignment sign. Added an explicit
  acoustic bath that can reverse the target and the finite-flight spin signal.
- Added a calibrated polarization/lifetime/residence protocol for inferring
  the sampled bath affinity, including domain and conditioning limitations.
- Classified the acoustic sign-inversion threshold exactly, with an explicit
  monotonicity argument and temperature/amplitude independence assumptions.
- Added two figure generators, four CSVs, two parameter records, and 18 tests.
  The new bath is synthetic; no material fit or parameter-free CISS magnitude
  is claimed. All original experimental cells remain unchanged.
- Added missing close prior work: Vittmann et al. (2023), Qin et al. (2025),
  and the September 2026 Zhang et al. phonon-chirality preprint. Narrowed the
  novelty statement to explicit alignment criteria and transport tests.
- Fixed DIRAC pilot scratch/input collisions and stale-output exposure;
  corrected its default output location and checked the installed executable.
- Retained the distinctions between physical spin, orbital screw momentum,
  mechanical rotation, Hanle-fit lifetimes, and dressed population relaxation.
- Preserved REVTeX two-column format, author affiliations, GitHub data statement,
  and separate minimal Overleaf and reproducible-code archives.

## Microscopic feasibility and source audit - 2026-09-30

- Added a single-Kramers-doublet incoherent hopping generator, six tests, and
  200 reproducible finite-time controls. Spin-independent injection and escape
  cannot polarize this reduction; doublet Pauli coordinates are not physical spin.
- Preserved original Sun Figure 3 and 4 source cells and provenance. Removed
  the plotted factor of five only in a separately labeled derived ICISS column.
- Recorded the R-D 70 +/- 10 ps ISHE and 0.4 +/- 0.1 ns ICISS fitted times;
  conversion coefficients are not transmitted spin-flux polarization.
- Added a portable DIRAC finite-displacement engine pilot and a feasibility
  report. This pilot is not a polymer spin-phonon calculation or a CISS fit.

## Experimental constraints and event-resolved hopping - 2026-09-30

- Promoted the verified Sun et al. main-text relaxation measurements into the
  manuscript, distinguishing picosecond ISHE and nanosecond ICISS fit times
  from the conditional dressed-state population relaxation time.
- Added an exact directed hopping extension with explicit completely positive
  trace-preserving spin maps, independent exponential waiting, and unbiased
  waiting loss. Derived fixed-event exit polarization and the distinct Poisson
  clock rate; identified when slowing transport leaves alignment unchanged or
  reduces it. These are conditional predictions, not a microscopic hopping
  mechanism or an experimental fit.
- Added one two-panel figure, two generated CSVs, and eight operator and
  numerical regression tests, integrated into `make validate` and CI.
- Evaluated the helical Rashba noise projection exactly and distinguished
  population transitions from dephasing and detector-weighted Hanle lifetimes.
- Expanded the manuscript's experimental tests and retained the Hahn-inspired
  angular-momentum and recoil derivations. Made the Barnett diagnostic figure
  use the full column width.
- Kept the self-contained TeX-plus-figures Overleaf delivery separate from the
  lean reproducible code archive. Did not modify third-party data or claim
  agreement with measured CISS magnitudes.

## Finite-junction transport benchmark - 2026-09-29

- Added a finite static helical wire with spin-degenerate reservoirs and a
  thermal Rashba-amplitude bath. Calculated outgoing spin flux with full spatial
  and spin-matrix Fock+Hartree SCBA, without an imposed alignment target.
- Retained finite-band contact embeddings, Pauli occupations, orbital recoil,
  the causal retarded self-energy, and charge, heat, and spin-torque balances.
- Added independent elastic SU(2)-gauge reduction, dilute multichannel phonon
  scattering, thermal balance, enantiomer/flow/frame controls, and energy-unit
  rescaling. Added a shuffled-input figure-label regression; expanded coverage
  from 37 to 50 tests.
- Generated five CSVs with 54 samples, parameter/source/runtime metadata, and
  two separately documented figures. Every selected map and variation point
  has explicit joint energy/bath-grid resolution checks; the reference also
  has separate bath-cutoff and energy-window checks.
- The synthetic reference net drain ratio is 0.0177309%; the largest tested
  ratio is 0.0937223%. These are conditional model results, not experimental
  fits, material predictions, or evidence for a large molecular CISS signal.
- Distinguished accumulation, gross extraction, and net spin/particle ratios;
  left the zero-current ratio undefined. Did not relabel a linewidth or elastic
  residence time as a unique physical-spin T1.
- Added validated plot-only regeneration, source-matched checkpoint resumption,
  a technical benchmark report, and CI validation of every stored sample plus
  a freshly computed transport case. Checkpoints are not distributed.
- Kept the manuscript, its PDF, and the minimal TeX-plus-figures Overleaf ZIP
  unchanged while this separate transport benchmark is scientifically assessed.

## Full scientific and numerical audit - 2026-09-29

- Added a static, symmetrized orbital-spin Rashba Hamiltonian, exact screw
  conservation, and fixed-Q fibers including kinetic recoil. The Barnett term
  now has explicit orbital energy and momentum bookkeeping.
- Distinguished unpolarized spin at one Q from an unpolarized beam with one
  physical orbital momentum; added the two-sector Bloch solution and tests.
- Quantified the active-turn requirement: the reference example needs 326
  turns per alignment time and 751 for 90% of the target; ten turns give 2.91%
  polarization. Large stationary targets are not short-molecule predictions.
- Added the orbital-action diagnostic: the illustrative free-electron-mass
  DNA-like estimate gives 0.0668 hbar at 1e13 assumed steps/s and does not
  justify prescribed semiclassical motion. No effective mass was fitted.
- Added a two-panel applicability figure, three CSVs, a parameter JSON file,
  and quantum_helix.py. Expanded independent regression coverage to 37 tests.
- Fixed rejection of signed Rashba coefficients and overflow for large finite
  resistive loads; retained correct small-load behavior and added regressions.
- Added the closest geometric-SOC references, clarified the novelty relative
  to frame-only and orbital-Edelstein descriptions, and updated Shmayev et al.
  to its published journal record.
- Qualified Hanle-inferred relaxation as protocol-dependent, distinguished
  contact storage from active helical residence, and corrected a lambda typo.
- Preserved REVTeX two-column formatting, UCLA affiliation, GitHub-only data
  availability, explicit operator arguments, and separate minimal/code ZIPs.

## Hahn-inspired CISS mechanism restored - 2026-09-05

- Rebuilt the main text around helical Rashba coupling, the Barnett spin-frame
  term, spin--lattice alignment, and transmitted physical-spin polarization.
- Based the physical construction partly on Hahn, Tenn, and Augustine (2006),
  distinguishing their rotating nuclear-spin and prepared-order calculations
  from the explicitly assumed electronic transport bath used here.
- Transformed the Hamiltonian and Rashba-amplitude bath together; derived
  thermal transition rates, a completely positive master equation, rotating-frame
  T1/T2, the alignment target, and finite-transit/residence-time predictions.
- Added an explicit lab-fixed bath control with shifted transition frequencies;
  did not assume that any thermal bath equilibrates the rotating-frame field.
- Distinguished dissipative outgoing spin polarization from coherent elastic
  filtering, and specified orbital work, torque, and reservoir-matching limits.
- Distinguished the canonical helical screw generator from bare orbital
  angular momentum, and stated semiclassical and dilute-injection assumptions.
- Derived and numerically checked the finite-flight frequency response; its
  single-pole limit requires residence long compared with the alignment time.
- Added three mechanism figures, source CSV/JSON files, and eight regression
  tests (30 total), including independent frame-covariant dynamics integration.
- Moved generic device spectroscopy, kinetic matching, and reduction results
  to appendices while preserving Appendix C's explicit operator derivations.
- Retitled the paper `A Barnett Mechanism for Chiral Spin Transport` and removed
  obsolete prose restricting the Barnett role to an auxiliary response coordinate.
- Retained the minimal TeX-plus-figures ZIP and separate reproducible code ZIP.

## Mode-resolved spectroscopy and nonuniform layers - 2026-09-05

- Derived a directly testable relation between electrical modal weights and
  initial load-induced rate slopes, with the finite-load secular equation.
- Added rigorous unresolved-mode bounds using residual dc conductance and an
  independently justified lower bound on omitted rates. Added a figure and
  source CSV/JSON files; its band is truncation error, not experimental error.
- Derived positivity/complete monotonicity of the electrical self-response and
  rank-one cross-port pole factorization, with dark-mode and degeneracy limits.
  Distinguished these properties from signed physical-spin detector weights.
- Extended local electrical elimination to nonuniform material coefficients
  through a weighted-variance loss. Stated the conjugate-potential flux law,
  interface matching, weak operator domain, coercivity, and continuum spectrum.
- Relaxed the invariant-physical-spin assumption to a kinetic spectral subspace,
  defined physical-spin readout, and bounded the fast conductivity approximation.
- Updated the abstract, operational protocol, predictions, novelty comparison,
  and conclusions around calibrated cross-measurement tests. No microscopic
  source or experimental agreement is claimed from the new algebra.
- Added six regression tests (22 total), including 80 randomized truncation
  cases, independent loaded diagonalization, unit rescaling, and local power.
- Preserved the two-column template, explicit Appendix C derivations, source
  data, minimal TeX-plus-figures archive, and separate reproducible code bundle.

## Controlled reduction and inference robustness - 2026-09-05

- Moved the contact-resolved device and electrical-load results to the front;
  moved the Barnett diagnostic, operator background, and elementary transport
  solutions to appendices while preserving the explicit Appendix C identities.
- Replaced the uncontrolled dynamic Schur identification by an exact resolvent,
  an effective capacity matrix, and a norm bound on the memory remainder.
- Added a rank-one kinetic projector, physical-spin susceptibility, reciprocal
  conversion overlap, and a bare-conductivity matching example that excludes
  the retained spin pole.
- Distinguished lumped voltage coupling from a local series conductor; derived
  and implemented the positive loss of nonuniform spin profiles required by
  local charge conservation.
- Added the finite-mode load determinant identity and its calibrated single-node
  electrical-admittance/decay-rate consequence, with explicit limitations.
- Added unequal-contact pole calculations, misleading equal-contact fits,
  restricted-length conditioning, and asymmetric common/differential response.
  Replaced the main same-model recovery plot and roundoff-only reciprocity plot.
- Added geometry-dependent rates plotted in common units; retained synthetic
  recovery data and all existing source generators for reproducibility.
- Expanded comparison with prior chiral Edelstein transport and reciprocal
  spin-pumping feedback; added verified Cheng and Rogdakis references.
- Specified same-device, spin-sensitive, contact-calibrated load tests; separated
  microwave carrier frequency from longitudinal envelope response.
- Fixed residual volume/operator notation. Preserved REVTeX4-2 two columns,
  UCLA affiliation, GitHub-only data statement, and separate minimal/code ZIPs.

## Contact-resolved response release - 2026-09-04

- Retitled the paper `Relaxation and Reciprocity in Chiral Spin Transport`.
- Replaced the difference-only spin port by independent inward contact currents.
  Derived a passive spatial three-port admittance and its Onsager identity.
- Added free-energy power balance, common/differential drive selection, exact
  Robin poles, synthetic thickness inference, and electrical-load feedback.
- Separated equilibrium linear response from finite drift and finite-bias
  differential response; corrected the Kubo sign and electrostatic-bias parity.
- Fixed the isolated-doublet susceptibility and stated virtual-transition
  corrections; restricted the Pauli Hamiltonian to weak magnetic fields.
- Clarified static-potential torque and conjugate-port sign conventions.
  Separated volume/voltage and Galerkin/eigenfunction notation.
- Stabilized contact exponentials and roots; added a weighted uniqueness
  argument, independent BVP checks, and nonfinite/corrupt-data regressions.
- Added the reciprocal device generator, complete output validation, synthetic
  inference metadata/table, ten numerical regression tests, and a GitHub Actions
  workflow for Python 3.12 and 3.14.
- Corrected Bloom et al.'s authors, updated Cho et al.'s publication details,
  and added Eckvahl, Latawiec, and Chiesa radical-pair work without equating
  those correlated dynamics with scalar transport relaxation.
- Credited earlier relaxation/diffusion/Edelstein models and narrowed novelty
  to the complete device, operational tests, and inference.
- Removed the kinematic diffusion map from the paper, retaining code/data;
  improved plot labels and added full-width operational figures.
- Preserved two-column REVTeX, UCLA affiliation, no acknowledgments, and the
  GitHub-only data statement. Kept minimal Overleaf and calculation ZIPs separate.

## Angular-momentum distinction release - 2026-08-07

- Shortened the title to `Relaxation-Limited Chiral Barnett Response`.
- Made the physical current-induced electronic-angular-momentum density the
  primary response and retained the Barnett frequency only as an optional
  response coordinate.
- Stated the local-quasiequilibrium condition required to infer spin from that
  auxiliary coordinate; otherwise a direct current-to-spin coefficient is
  required.
- Added Hahn, Tenn, and Augustine's zero-field Barnett analysis and used it to
  state the rotor-coupling-reaction-torque criterion for any physical Barnett
  interpretation.
- Recast $\Omega_{\chi}$ and $H_{\chi}^{\rm aux}$ as auxiliary response
  coordinates; the electric field or reservoir bias remains the physical drive.
- Added a typed three-sector angular-momentum balance in which spin-orbit and
  bath-transfer torques cancel internally and the circuit supplies the net
  source.
- Derived the vector Markov closure by explicit block-generator adiabatic
  elimination, including all block dimensions, its Schur complement, its
  stability condition, and the leading memory correction.
- Proved that target-density and volumetric-rate drives are non-identifiable at
  fixed `T1`, because only their combined source enters the bulk equation.
- Added finite-device mode poles and an explicitly normalized Green-Kubo
  derivation of the charge-spin Onsager-Casimir relation.
- Added a prepared-order initial-condition protocol, while stating that coherent
  oscillations require a resolved coupled model and are not a universal CISS
  prediction or a one-$T_1$ response.
- Distinguished collective rigid rotation of the nuclear framework or lattice,
  electronic orbital angular momentum, physical electron spin, total electronic
  angular momentum, internal angular-momentum channels, and Kramers pseudospin.
- Reserved $\Omega_{\rm mech}$ for mechanical rotation, $\Omega_{\rm frame}$
  for a coordinate-frame rate, $\Omega_{\rm traj}$ for the helical trajectory
  estimate, and $\Omega_{\chi}$ for the nonequilibrium generalized force.
- Replaced language suggesting that projection converts orbital angular
  momentum into spin. The rank-two projector now only represents distinct
  operators in one low-energy subspace; spin response is carried by an explicit
  physical-spin--electronic-angular-momentum cross-susceptibility.
- Replaced the informal full-space/projected-matrix identification by an
  isometry, an explicit rank-2 projector on the microscopic Hilbert space, and
  a typed `2 x 2` compression map; added a basis-invariance check for every
  physical response tensor.
- Exhibited the exact affine reparameterization freedom between target-density
  and torque-rate sources and derived dissipative stability directly from the
  positive-definite symmetric part of the `3 x 3` relaxation generator.
- Stated throughout that the trajectory-based Barnett identification is a
  hypothetical diagnostic introduced in this manuscript, not an earlier theory
  or publication by the authors.
- Clarified the full rotation generator, eliminated the last unqualified
  angular-velocity symbols, and split the Coriolis identity to fit one column.
- Generalized the contact solver to independent left and right transparencies
  and both drift directions, and added differential, boundary, and integrated
  conservation residuals.
- Restricted the physical interpretation of total-flux Robin boundaries at
  finite drift, while retaining and validating the general analytic boundary
  problem; redesigned the displayed drift-free contact comparison for clear
  two-column rendering.
- Regenerated and validated all numerical outputs, rebuilt the self-contained
  REVTeX4-2 source, and inspected every final figure and PDF page.
- Rebuilt a minimal Overleaf archive containing only `main.tex` and figure PDFs;
  scripts, CSV data, validation code, and this change log are in the separate
  code archive.

## Audited release - 2026-07-30

- Converted the manuscript to two-column REVTeX4-2 `reprint` format and made
  Figure 5 fill one column.
- Preserved the central conclusion while separating three distinct open-system
  protocols: target-density relaxation, volumetric injection, and boundary
  injection.
- Corrected and typed the Pauli spin-orbit, spin-rotation, Barnett-field,
  drift-diffusion, boundary-flux, and Onsager-Casimir equations.
- Defined the rank-two projector, every projected `2 x 2` operator, all `3 x 3`
  response maps, thermodynamic ports, dimensions, parities, and assumptions.
- Expanded Appendix C with explicit time-reversal, enantiomer, projection, and
  canonical-correlation derivations in continuous prose.
- Recast the novelty relative to orbital Edelstein and relaxon theories around
  protocol-resolved dynamics, finite-length response, frequency dependence,
  contacts, and direct-inverse reciprocity.
- Updated and live-checked the 2024-2026 literature; recent preprints remain
  identified as preprints, and no uncited data agreement is claimed.
- Added the analytic finite-contact calculation, its CSV output, residual
  checks, and absorbing/partial/reflecting contact figure.
- Regenerated every figure and numerical table using the requested constants;
  added `scripts/validate_outputs.py` to check every generated value.
- Removed vector-rendering seams from Figure 5 and manually inspected all six
  figure files and all 12 final manuscript pages.
- Removed the acknowledgments section and set the data-availability URL to
  `https://github.com/lsbouchard/CISST1`.
- Verified clean builds with no undefined citations, undefined references, or
  overfull boxes, and confirmed visually that every deferred float rendered.
