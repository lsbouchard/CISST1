# Microscopic Feasibility and Experimental Source Audit

September 30, 2026. This report separates completed checks from research still
required. It does not claim a first-principles explanation of measured CISS.

## Main Scientific Result

The simplest incoherent single-Kramers-doublet model cannot supply the
polarizing transfer map used in the conditional hopping example. In paired
bases, a time-reversal-even 2 x 2 hopping block is
`T = t I + i d . tau`, with real t and d, and
`T T† = T† T = (t² + |d|²) I`.
Each nonzero normalized block is unitary. Arbitrary scalar phonon rates,
unpolarized injection, and spin-independent escape preserve local density
blocks `rho_i = p_i I/2`. The compressed physical spin in a Kramers pair is
time-reversal odd and traceless, so every physical-spin expectation vanishes.
No identification of doublet Pauli coordinates with physical spin is made.

Six tests include a biased open steady state with nonzero outgoing particle
flux, thermal detailed balance, trace preservation, positivity, and invalid
time-reversal blocks. A seeded generator checks 200 finite-time states.
This is a restricted limiting case. It does not constrain every coherent
multichannel junction, spin-active contact, or nonthermal bath. Multiple
orbitals alone do not guarantee a polarizing source.

Consequence: calculating only a spin-orbit hopping amplitude and an event rate
would not close our mechanism. The next transport model must retain the joint
orbital-spin state and identify the excluded process responsible for a
nonunital reduced spin map. A frame transformation cannot supply that process.

## Published Experimental Constraints

Primary source: Sun et al., Nature Materials 23, 782-789 (2024),
https://doi.org/10.1038/s41563-024-01838-8.
Supplement and source workbook URLs and hashes are in
`data/sun2024/provenance.json`.

- Main Figure 3: S-PII2T ISHE 25 +/- 5 ps and ICISS 2.5 +/- 0.5 ns;
  R-PII2T ISHE 40 +/- 10 ps and ICISS 0.9 +/- 0.1 ns.
- Supplementary Table III: R-D ISHE 70 +/- 10 ps and ICISS 0.4 +/- 0.1 ns.
  All four table samples, uncertainties, lengths, and angles are preserved.
- Supplementary Figure S25, printed page 24: approximately 100 ps ICISS
  lifetimes for R-D' and S-D' in a separate batch. No uncertainty is given in
  its caption. Thus subnanosecond ICISS fits do exist; a categorical assignment
  of short times only to ISHE would be incorrect.
- These are protocol-dependent Hanle-fit times, not independently measured
  population eigenvalues of our rotating-frame generator.
- Figure 4a source ICISS conversion lengths are plotted multiplied by five.
  The extraction script preserves raw cells and writes a separately unscaled
  CSV. Conversion lengths and conversion angles are not transmitted spin-flux
  polarization. Comparing the synthetic junction polarization directly with
  the reported roughly 0.07% conversion angle would be invalid.
- Figure 4a Para/Perp mobility labels have the reverse numerical ordering of
  Supplementary Table I headers. Nearby density prose also differs from its
  table's ordering. Retain both statements and do not select axes silently.
- Figure 4b source inverse ISHE times imply 150 ps for S-B and 60 ps for R-D,
  whereas Table III gives 140 +/- 10 and 70 +/- 10 ps. The differences fall at
  the quoted uncertainty boundaries; they are not proof of experimental error.
- Conversion lengths computed from Table III's angles and diffusion lengths
  differ from the source Figure 4a lengths by up to about 1.1%. The validator
  reports consistency within an explicitly chosen 2% cross-source tolerance,
  not exact equality or a measured error bar. Neither source is overwritten.
- The source Figure 3 spreadsheets supply normalized signals, not absolute
  injected spin current, voltage normalization, or pointwise uncertainties.
  A new precise lifetime fit additionally needs sample-matched angular FMR
  fields, effective magnetization, thickness, injection dependence, and the
  detection geometry used in supplementary Eqs. S9-S15. We have not invented
  these quantities or treated the S19 illustrative `d = lambda_s` as measured.

The full supplement was read and Table III and Figure S25 were visually checked.
The public code archive contains extracted factual data and provenance, not
the publisher's copyrighted PDF or spreadsheets.

## Electronic-Structure Feasibility

Installed DIRAC, CASTEP 24.1, and Quantum ESPRESSO 7.5 executables were located.
CASTEP's version command succeeds. QE's startup banner succeeds; no periodic
material calculation was performed. The installed QE bin directory did not
contain Wannier90, pw2wannier90, or EPW executables. No package was installed.

DIRAC completed six relativistic Hartree-Fock calculations: X2C with default
AMFI and spin-free X2C at symmetric S-H displacements -0.01, 0, and +0.01 A,
with uncontracted cc-pVDZ, 18 electrons, chosen bond length 1.336 A, and angle
92.1 degrees. The SCF error-vector threshold was 1e-8. Two executions gave
identical parsed energies to the stored precision. Inputs and energy records
are preserved; output hashes and executable hash establish provenance.

At the undisplaced geometry, relativistic minus spin-free total energy is
-0.000364923532004 Eh. The central derivative of this difference is
-0.0000320239394114 Eh/A. These are total-energy engine controls, NOT
spin-phonon transition matrix elements, an optimized geometry, or a polymer T1.
The chosen achiral H2S molecule is not an experimental material proxy.
No basis-set or finite-difference-step convergence is claimed for this pilot.

Two practical issues were fixed in the driver: DIRAC's launcher mishandles
spaces in input/scratch paths, so calculations stage in /tmp; molecule files
use the expected fixed-format header and bohr coordinates. An initial 1e-10
SCF threshold stalled near numerical noise; the recorded converged pilot uses
1e-8 instead and rejects severe errors or unconverged output.

## Calculation Needed to Close the Mechanism

1. Construct an orbital-resolved finite cluster or junction with explicit
   physical-spin operators, time-reversal symmetry, left/right reservoirs,
   and vibrational coordinates. Start with at least two coupled orbital
   doublets where necessary, retaining the relevant coherences. Recover the
   tested single-doublet restriction as a limiting case.
2. Use relativistic electronic structure to calculate H(Q), spin operators,
   hopping blocks, and derivatives with respect to mass-normalized vibrational
   coordinates in one matched basis. Gauge-align orbital subspaces across
   displaced geometries; independent eigenvector phases cannot define a
   matrix derivative. Compute phonons and thermal spectra, not an arbitrary
   bath amplitude fitted separately from transport.
3. Derive reservoir- and energy-resolved dynamics with thermal detailed
   balance at zero bias. Calculate charge flux, physical-spin flux, torque
   balance, and spin-response decay modes from the same dynamics. Check
   zero SOC, zero bias, enantiomer reversal, contact reversal, basis covariance,
   and numerical convergence. Do not label every decay eigenvalue T1.
4. Match the actual spin-pumping/Hanle voltage protocol, including ISHE
   leakage, magnetization tilt, diffusion, contacts, and normalization.
   Predict withheld observables with uncertainties rather than fitting a
   lifetime and conversion amplitude independently.
5. For PII2T, obtain or construct a structurally constrained supramolecular
   packing ensemble. The inspected Sun supplement does not supply a unique
   atomistic packing or CIF. Morphological helicity is not a uniquely specified
   helical electron trajectory. Geometry models must be labeled and compared
   across a packing ensemble, not presented as measured coordinates.

No additional experimental campaign is required to begin these calculations.
Published data are useful constraints, but their existence does not remove
the need for a sample-matched structure and a protocol-level forward model.
The current paper remains a conditional mechanism and consistency analysis,
not a closed material-specific explanation of large CISS polarization.
