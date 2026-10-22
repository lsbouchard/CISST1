#!/usr/bin/env python3
"""Validate and summarize the fragment/public-data study without fitting a T1."""
from pathlib import Path
import csv
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/sun_material'
ELECTRONIC = DATA / 'electronic/def2-svp_grid2'


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def load_vertices(path,n=8):
    entries = read_csv(path)
    matrices = np.zeros((2, 4, n, n), complex)
    seen = set()
    for row in entries:
        index = ([1., .5].index(float(row['step_deg'])),
                 ['scalar', 'sigma_x', 'sigma_y', 'sigma_z'].index(row['component']),
                 int(row['row']), int(row['column']))
        if index in seen:
            raise ValueError('duplicate matrix entry')
        seen.add(index)
        matrices[index] = float(row['real_eV_per_rad']) + 1j * float(row['imag_eV_per_rad'])
    if len(seen) != matrices.size or not np.isfinite(matrices).all():
        raise ValueError('incomplete or nonfinite derivatives')
    np.testing.assert_allclose(matrices, matrices.swapaxes(-1, -2).conj(), atol=1e-9)
    return matrices


def main():
    summary = json.loads((ELECTRONIC / 'summary.json').read_text())
    matrices=load_vertices(ELECTRONIC/'coupling_matrices.csv')
    active=load_vertices(ELECTRONIC/'active_space_coupling_matrices.csv')
    active_summary=json.loads((ELECTRONIC/'active_space_summary.json').read_text())
    assert active_summary['script_sha256']==hashlib.sha256((ROOT/'scripts/analyze_sun_active_space.py').read_bytes()).hexdigest()
    np.testing.assert_allclose(np.linalg.norm(active[1,0]),active_summary['scalar_norm_eV_per_rad'],rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(active[1,1:]),active_summary['SOC_norm_eV_per_rad'],rtol=1e-12)
    windows=[]
    for n in [8,12,16,24]:
        suffix='' if n==8 else f'_N{n}'
        block=load_vertices(ELECTRONIC/('active_space_coupling_matrices'+suffix+'.csv'),n)
        center=slice(n//2-4,n//2+4)
        block=block[1,:,center,center]
        windows.append(dict(orbitals=n,scalar_norm_eV_per_rad=float(np.linalg.norm(block[0])),
                            SOC_norm_eV_per_rad=float(np.linalg.norm(block[1:])),
                            scalar_relative_to_N8=float(np.linalg.norm(block[0]-active[1,0])/np.linalg.norm(active[1,0])),
                            SOC_relative_to_N8=float(np.linalg.norm(block[1:]-active[1,1:])/np.linalg.norm(active[1,1:]))))
    with (ELECTRONIC/'active_window_sensitivity.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(windows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(windows)
    np.testing.assert_allclose(np.linalg.norm(matrices[1, 0]),
                               summary['scalar_derivative_frobenius_eV_per_rad'], rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(matrices[1, 1:]),
                               summary['SOC_derivative_frobenius_eV_per_rad'], rtol=1e-12)
    for record in summary['records']:
        if not record['converged']:
            raise ValueError('unconverged SCF point')
        tag = f"torsion_{record['angle_offset_deg']:+.1f}".replace('+', 'p').replace('-', 'm')
        assert record['xyz_sha256'] == hashlib.sha256((DATA/'fragment'/(tag+'.xyz')).read_bytes()).hexdigest()
    fits = read_csv(DATA / 'hanle/fits.csv')
    shape_tests = read_csv(DATA / 'hanle/proportional_detector_test.csv')
    charge = read_csv(DATA / 'charge/charge_constraints.csv')
    hanle_meta = json.loads((DATA / 'hanle/provenance.json').read_text())
    assert hanle_meta['raw_source_sha256'] == hashlib.sha256((ROOT/'data/sun2024/figure3_raw_cells.csv').read_bytes()).hexdigest()
    assert hanle_meta['script_sha256'] == hashlib.sha256((ROOT/'scripts/sun_hanle.py').read_bytes()).hexdigest()
    dynamics_meta=json.loads((DATA/'hanle/mixed_detector_dynamics_provenance.json').read_text())
    assert dynamics_meta['script_sha256']==hashlib.sha256((ROOT/'scripts/sun_detector_dynamics.py').read_bytes()).hexdigest()
    assert dynamics_meta['fits_sha256']==hashlib.sha256((DATA/'hanle/fits.csv').read_bytes()).hexdigest()
    selected = [r for r in fits if r['boundary']=='mixed' and r['shared_lifetime']=='True' and float(r['thickness_nm'])==10.]
    dynamics = read_csv(DATA/'hanle/mixed_detector_times.csv')
    reference_cache = ELECTRONIC / 'torsion_p0.0.npz'
    if reference_cache.exists():
        with np.load(reference_cache) as ref:
            indices = summary['orbital_indices_zero_based']
            c = ref['X'].T @ ref['overlap'] @ ref['coeff'][:, indices]
            np.testing.assert_allclose(c.conj().T @ c, np.eye(8), atol=1e-10)
            projected = np.array([c.conj().T @ h @ c for h in ref['components']]) * 27.211386245981
            reference_rows = [dict(component=name, row=i, column=j,
                                   real_eV=float(projected[a,i,j].real),
                                   imag_eV=float(projected[a,i,j].imag))
                              for a,name in enumerate(['scalar','sigma_x','sigma_y','sigma_z'])
                              for i in range(8) for j in range(8)]
            with (ELECTRONIC/'reference_matrices.csv').open('w', newline='') as stream:
                writer=csv.DictWriter(stream, fieldnames=list(reference_rows[0]), lineterminator='\n')
                writer.writeheader();writer.writerows(reference_rows)
    lines = [
        'PII-2T FRAGMENT AND PUBLISHED HANLE DATA: COMPLETED RESULTS',
        '',
        'STATUS',
        'This is a completed fragment pilot and a public-data forward-model analysis.',
        'It is NOT a completed material-specific electron-phonon transport prediction.',
        'No new material T1, absolute ICISS voltage, or large polarization is claimed.',
        '',
        '1. LOCAL ELECTRONIC-STRUCTURE CALCULATION',
        'Five neutral isolated capped-repeat geometries, 68 atoms, 284 electrons, 690 scalar AOs.',
        'Generated E-isoindigo-bithiophene repeat with butyl sidechains; not author coordinates.',
        'PBE/def2-SVP, grid level 2, density-fitted spin-free X2C scalar Fock matrix.',
        'SOC from the contracted-basis nuclear-potential one-electron X2C core,',
        'projected onto the screened spin-free orbitals; no electron-electron SOC mean field.',
        'Local PySCF 2.14.0 was used. DIRAC/QE/CASTEP were not used to generate these numbers.',
        'Fixed reference subspace: four occupied plus four empty orbitals, each with spin.',
        'Each scalar/Pauli component is 8 x 8; the combined operator is 16 x 16.',
        'Reference torsion 30 degrees; symmetric displacements +/-1 and +/-0.5 degrees.',
        'These displacements are not an R/S enantiomer pair; no assembly handedness is assigned.',
        'Matrices are overlap-aligned into one reference frame before differentiation.',
        'SOC norms mean sqrt(sum_xyz ||d h^a/dphi||_F^2) over Pauli-component matrices;',
        'the Frobenius norm of their combined spin-orbital operator is sqrt(2) times larger.',
        '',
        'Full-AO transport followed by a fixed reference-space projection (pilot):',
        f"Scalar derivative Frobenius norm: {summary['scalar_derivative_frobenius_eV_per_rad']:.9g} eV/rad.",
        f"Combined SOC derivative Frobenius norm: {summary['SOC_derivative_frobenius_eV_per_rad']:.9g} eV/rad.",
        f"Scalar relative change on halving step: {summary['scalar_step_relative_change']:.6g}.",
        f"SOC relative change on halving step: {summary['SOC_step_relative_change']:.6g}.",
        f"Maximum Hermiticity residual: {summary['hermiticity_error']:.6g} eV/rad.",
        f"Scalar imaginary-part norm: {summary['scalar_imaginary_norm']:.6g} eV/rad.",
        f"SOC real-part norm: {summary['SOC_real_norm']:.6g} eV/rad.",
        f"Largest final SCF orbital-gradient norm: {max(r['gradient_norm'] for r in summary['records']):.6g} (PySCF convention).",
        'SCF convergence flags passed. The extra SCF cycle can exceed the requested 1e-6 gradient tolerance;',
        'the actual final norms above and in the logs are retained rather than hidden.',
        'IMPORTANT: the 28% scalar step sensitivity means this pilot scalar derivative',
        'is NOT displacement-converged. It must not be promoted as a material coupling.',
        '',
        'Separately specified moving spectral-active-space Hamiltonian:',
        'P(q) follows eight scalar frontier orbitals; an 8x8 polar overlap transports',
        'their projected Hamiltonian into the reference active frame. This avoids',
        'transporting the entire 690-orbital spectrum before truncation.',
        f"Scalar derivative Frobenius norm: {active_summary['scalar_norm_eV_per_rad']:.9g} eV/rad.",
        f"Combined SOC derivative Frobenius norm: {active_summary['SOC_norm_eV_per_rad']:.9g} eV/rad.",
        f"Scalar relative change on halving step: {active_summary['scalar_step_relative_change']:.6g}.",
        f"SOC relative change on halving step: {active_summary['SOC_step_relative_change']:.6g}.",
        'Both step changes are about 0.06%; scalar diagonal slopes also agree with',
        'finite-difference orbital-energy slopes at this displacement scale.',
        'The SOC derivative includes movement of the orbital projector and therefore',
        'need not equal the fixed-projector result. These are two explicitly different',
        'effective-operator definitions, not interchangeable estimates of one vertex.',
        'This active-space step check is not basis/active-window/ensemble convergence.',
        'An explicit window check compares the SAME central eight reference orbitals:',
        *[f"Window N={r['orbitals']}: scalar norm {r['scalar_norm_eV_per_rad']:.7g} eV/rad, SOC norm {1000*r['SOC_norm_eV_per_rad']:.7g} meV/rad; SOC matrix change from N=8 {100*r['SOC_relative_to_N8']:.5g}%." for r in windows],
        'The SOC vertex remains window-sensitive. A converged low-energy reduction',
        'including the induced connection and eliminated-state corrections is needed',
        'before assigning rates. Reporting only the favorable displacement check',
        'would conceal this limitation; all tested windows are included.',
        '',
        'These are torsional derivatives, NOT quantized phonon vertices. Their norm ratio',
        'is not a spin-flip probability. Basis, active-subspace and thermal-ensemble',
        'convergence have not been demonstrated. The reference is not a DFT minimum.',
        'No normal-mode spectrum, charged-polaron response, two-electron SOC, full-sidechain/packing response,',
        'physical-spin picture change or electrode coupling is included.',
        '',
        '2. CHARGE-TRANSPORT CONSTRAINTS',
        'Using the nondegenerate Einstein relation at 300 K and SI Table I:',
    ]
    for row in charge:
        if row['sample']=='R-D':
            lines.append(f"R-D {row['axis_under_table_headers']}: mu={float(row['mobility_cm2_Vs']):g} cm^2/(V s), D={float(row['D_Einstein_nm2_ps']):.8g} nm^2/ps.")
    lines.extend([
        'These are in-plane FET mobilities. They do not measure the cross-plane D_z',
        'needed for the spin-pumping profile. The density was inferred from conductivity',
        'and mobility, so reconstructing conductivity is not independent validation.',
        'Source orientation-label inconsistencies are retained in the CSV/provenance.',
        '',
        '3. FITS OF THE ACTUAL PUBLISHED MAIN FIGURE 3 HANLE SOURCE CELLS',
        '23 angles per curve, two enantiomers, ISHE and ICISS. Not the Table III batches.',
        '6 GHz FMR pump, 233 Hz voltage modulation. The spin profile is quasistatic',
        'on the modulation scale. Applied field and ferromagnet angles are distinguished.',
        'Carrier precession uses the free-electron gyromagnetic magnitude, not a computed g tensor.',
        '36 conditional fits: 3 detector/boundary models x 3 thicknesses x',
        '2 enantiomers x shared/separate effective lifetimes.',
        'Film thicknesses 10/30/100 nm and D_z=1.55 nm^2/ps are SCENARIOS, not measured inputs.',
        'FMR effective magnetization, voltage amplitudes and offsets are fitted nuisance parameters.',
        'Injection follows the magnetization direction; its magnitude is assumed angle-independent.',
        'The matched angle-dependent injection/FMR amplitude was not available as source data.',
        '',
        'A single population with proportional detector kernels requires an affine',
        'relation between the two traces, even with anisotropic relaxation. Direct',
        'affine regression leaves '+', '.join(f"{100*float(r['normalized_RMSE']):.2f}% ({r['hand']})" for r in shape_tests)+' normalized RMS residual.',
        'The normalization is each ICISS trace maximum absolute value; no source error',
        'bars are supplied, so these are residual measures, not significance levels.',
        '',
        'A different physically possible readout uses ISHE proportional to integrated',
        'spin flux and ICISS proportional to integrated spin density in the SAME',
        'reflecting slab. Conditional 10 nm, D_z=1.55 nm^2/ps shared-lifetime fits:',
    ])
    for row in selected:
        base=next(r for r in fits if r['hand']==row['hand'] and r['boundary']=='reflecting' and r['shared_lifetime']=='True' and float(r['thickness_nm'])==10.)
        lines.append(f"{row['hand']}: tau={float(row['tau_ISHE_ps']):.6g} ps, M_eff={float(row['meff_T']):.6g} T, normalized RMSE={float(row['normalized_RMSE']):.6g} (proportional-flux baseline {float(base['normalized_RMSE']):.6g}).")
    lines.extend([
        'Different detector weightings can substantially reduce the mismatch while',
        'using one lifetime. These fits neither measure the true microscopic T1 nor',
        'derive the spin-density-to-charge coefficient. They do not establish',
        'agreement within experimental uncertainty. Changing thickness/boundaries',
        'moves inferred times, and some fits hit parameter bounds (see fits.csv).',
        'In particular, 10 nm is not a known thickness of these Figure 3 devices;',
        'the shared-lifetime mixed fits at 30 nm reach the chosen M_eff upper bound.',
        'The favorable 10 nm example therefore cannot be presented as a device explanation.',
        '',
        'The SAME fitted model gives a conditional zero-field pump-removal prediction:',
        'density detection retains the uniform exp(-t/tau) mode; flux detection',
        'rejects it and reads odd spatial modes. With reflecting boundaries after',
        'source removal, the flux integrated decay time is (tau/2)[1-2x/sinh(2x)],',
        'x=d/(2 sqrt(D tau)); its thin-film limit is d^2/(12D), not tau.',
        *[f"{r['hand']}: density time {float(r['tau_density_ps']):.5g} ps; flux integrated time {float(r['flux_integrated_time_ps']):.5g} ps; slowest flux mode {float(r['flux_slowest_mode_ps']):.5g} ps." for r in dynamics],
        'This is a model prediction, not a new measured lifetime. It requires the',
        'specified boundary/switch-off protocol; a magnetic interface with backflow',
        'will change the modes. Both matrix/analytic steady limits and transient',
        'spectral-sum identities are tested independently.',
        '',
        '4. CONSEQUENCE FOR THE MECHANISM',
        'Scalar and spin-dependent couplings to one phonon must enter as one matrix',
        'vertex, retaining their interference. Adding independently fitted rates',
        'cannot replace that calculation. In the zero-field inter-orbital-secular',
        'single-Kramers-doublet limit, a time-reversal-even block has form',
        'M=a I+i b.sigma with real a,b; M^dagger M=(a^2+|b|^2)I.',
        'Spin-independent injection/escape then gives zero generated spin and zero',
        'spin-to-charge conversion in that approximation, despite possible fast',
        'spin decay. This statement does not cover coherent multiorbital transport,',
        'magnetic contacts, driven phonons or general interacting sectors.',
        '',
        '5. WHAT REMAINS TO CLOSE A MATERIAL-SPECIFIC CLAIM',
        'A validated structural ensemble with oligomer/sidechain/packing convergence;',
        'stable normal modes or thermal correlation functions of the same vertices;',
        'consistent physical-spin projection and relevant occupied carrier states;',
        'charge transport and cross-plane diffusion from that same model;',
        'microscopic spin-charge conversion plus injection/backflow and shunting;',
        'matched device thickness and FMR-angle geometry or controlled uncertainty ranges.',
        'Public source files were searched; no author coordinates were located.',
        'The user supplied no unpublished data. No author request was sent.',
        '',
        'See SUN_MATERIAL_DERIVATION.txt for operators, dimensions and assumptions,',
        'data/sun_material/PUBLIC_SOURCE_SEARCH.txt for the bounded public-data search,',
        'and README.md for reproduction. Original manuscript sources are unchanged.',
        '',
        'PRIMARY SOURCES',
        'Sun et al. (2024): https://doi.org/10.1038/s41563-024-01838-8',
        'Park et al. (2022): https://doi.org/10.1038/s41467-022-30420-6',
    ])
    (ROOT/'SUN_MATERIAL_RESULTS.txt').write_text('\n'.join(lines)+'\n')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'build/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    values = [abs(active[1, 0]), 1000*np.sqrt(np.sum(abs(active[1, 1:])**2, axis=0))]
    for ax, value, title, units in zip(axes, values,
            ['Scalar derivative', 'Spin-dependent derivative'], ['eV/rad', 'meV/rad']):
        im=ax.imshow(value, origin='lower', cmap='viridis')
        ax.set_title(title); ax.set_xlabel('Reference orbital index'); ax.set_ylabel('Reference orbital index')
        fig.colorbar(im, ax=ax, label=units, fraction=.05)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.text(.06, .03, 'Moving active-space derivatives of a generated repeat; not phonon couplings or spin-flip probabilities.', fontsize=8)
    (ROOT/'figures/sun_material').mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT/'figures/sun_material/fragment_derivative_matrices.png', dpi=180)
    plt.close(fig)
    decays=read_csv(DATA/'hanle/mixed_detector_decay.csv')
    fig,ax=plt.subplots(figsize=(7,4.7))
    for hand,color in [('S','#227d86'),('R','#b85436')]:
        r=[v for v in decays if v['hand']==hand and float(v['time_ps'])<=200.]
        for key,style,label in [('normalized_density','-','density'),('normalized_flux','--','flux')]:
            ax.semilogy([float(v['time_ps']) for v in r],[float(v[key]) for v in r],style,
                        c=color,label=f'{hand}: {label}')
    ax.set_xlim(0,200);ax.set_ylim(1e-5,1.1)
    ax.set_xlabel('Time after pump removal (ps)');ax.set_ylabel('Normalized signal')
    ax.set_title('Conditional pump-removal dynamics');ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(rect=(0,.1,1,1))
    fig.text(.09,.025,'Fitted inputs, d = 10 nm; reflecting boundaries after removal. Not a material T1 prediction.',fontsize=8)
    fig.savefig(ROOT/'figures/sun_material/mixed_detector_decay.png',dpi=180);plt.close(fig)
    verification = dict(matrix_entries_per_projection=int(matrices.size), geometries=len(summary['records']),
                        source_data_sha256=hanle_meta['raw_source_sha256'],
                        source_data_hash_verified=True, hanle_source_hash_verified=True,
                        geometry_hashes_verified=True, hermiticity_verified=True,
                        scope='Fragment pilot and conditional normalized Hanle fits, not a material prediction')
    (DATA/'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    print('\n'.join(lines[:32]))


if __name__ == '__main__':
    main()
