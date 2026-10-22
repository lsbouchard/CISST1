"""Assemble audited projection/structure results without inventing a spin rate."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
EL=ROOT/'data/sun_material/electronic/def2-svp_grid2'
NUC=ROOT/'data/sun_material/oligomer_modes'


def main():
    scalar_names=['scalar','sigma_x','sigma_y','sigma_z']
    coarse={s:np.zeros((4,8,8),complex) for s in [1.,.5]}
    with (EL/'coupling_matrices.csv').open() as f:
        for r in csv.DictReader(f):
            coarse[float(r['step_deg'])][scalar_names.index(r['component']),int(r['row']),int(r['column'])]=complex(float(r['real_eV_per_rad']),float(r['imag_eV_per_rad']))
    for s in [.25,.125,.0625]:
        coarse[s]=np.load(EL/f'refined_steps/derivative_{s}.npy')
    extrap={s:(4*coarse[s]-coarse[2*s])/3 for s in [.5,.25,.125,.0625]}
    refinement=[]
    for s in [.5,.25,.125,.0625]:
        refinement.append(dict(step_deg=s,
            scalar_relative_change=float(np.linalg.norm(coarse[s][0]-coarse[2*s][0])/np.linalg.norm(coarse[s][0])),
            soc_relative_change=float(np.linalg.norm(coarse[s][1:]-coarse[2*s][1:])/np.linalg.norm(coarse[s][1:]))))
    richardson=dict(scalar_relative_change=float(np.linalg.norm(extrap[.0625][0]-extrap[.125][0])/np.linalg.norm(extrap[.0625][0])),
        soc_relative_change=float(np.linalg.norm(extrap[.0625][1:]-extrap[.125][1:])/np.linalg.norm(extrap[.0625][1:])))
    with (EL/'refined_steps/convergence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=refinement[0]);w.writeheader();w.writerows(refinement)
    with (EL/'refined_steps/richardson_couplings.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['component','row','column','real_eV_rad','imag_eV_rad'])
        for a,name in enumerate(scalar_names):
            for i in range(8):
                for j in range(8):
                    value=extrap[.0625][a,i,j];w.writerow([name,i,j,value.real,value.imag])
    with (EL/'spectrum_convergence.csv').open() as f:
        spectral=list(csv.DictReader(f))
    full={int(r['scalar_orbital']):r for r in spectral if r['orbitals']=='690'}
    spin_error=max(abs(float(r[key])-float(full[int(r['scalar_orbital'])][key]))
        for r in spectral if r['orbitals']=='384' for key in ['physical_spin_min','physical_spin_max'])
    quantum=[json.loads((NUC/f'gfn2/{n}/summary.json').read_text()) for n in [1,2]]
    for r in quantum:
        with (NUC/f"gfn2/{r['repeats']}/frequencies.csv").open() as f:
            lowest=next(csv.DictReader(f))
        r['lowest_mode_relative_step_change']=abs(float(lowest['step_change_cm-1'])/float(lowest['frequency_cm-1']))
    reorganization=json.loads((NUC/'gfn2/1/hole_reorganization/summary.json').read_text())
    hole_couplings=json.loads((NUC/'gfn2/1/hole_phonon_summary.json').read_text())
    hopping=json.loads((NUC/'gfn2/1/hopping_kernel_summary.json').read_text())
    linearity=json.loads((NUC/'gfn2/1/thermal_linearity_summary.json').read_text())
    dynamics=[json.loads((NUC/f'md_4_{step}fs.json').read_text()) for step in ['0.25','0.125']]
    carbonyl=json.loads((NUC/'carbonyl_validation.json').read_text())
    summary=dict(refinement=refinement,richardson=richardson,physical_spin_max_384_to_690_difference=spin_error,
        quantum_modes=quantum,hole_reorganization=reorganization,hole_couplings=hole_couplings,hopping_kernel=hopping,thermal_linearity=linearity,md=dynamics,
        conclusions=['Static projection and derivative discretization have separate convergence checks.',
                     'MMFF carbonyl frequencies fail a public Raman benchmark; quantum tight binding is a cross-check, not DFT validation.',
                     'No same-geometry complete spin-phonon vertices, packed-film bath or calibrated device amplitude have been calculated.',
                     'The mechanism is not yet established or generally excluded for Sun\'s material.'])
    (NUC/'combined_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['Projection and polymer dynamics: calculated results','==================================================','',
        'Bottom line: these calculations do not yet determine whether the mechanism',
        'explains Sun\'s spin signal and relaxation. They remove specific numerical',
        'ambiguities and test structural approximations; no material T1 is claimed.','',
        'Electronic calculations (original capped-repeat geometry):',
        '- Static SOC Hamiltonian tested through all 690 scalar orbitals.',
        f'- Physical-spin doublet singular values: maximum 384-to-690 change {spin_error:.3g}.',
        '- Central torsional derivatives under full-AO polar transport:']
    for r in refinement:
        lines.append(f"  step {r['step_deg']} deg: scalar change {100*r['scalar_relative_change']:.4g}%, SOC change {100*r['soc_relative_change']:.4g}%.")
    lines.extend([f"- Successive nominal fourth-order Richardson estimates differ in Frobenius norm by {100*richardson['scalar_relative_change']:.4g}% (scalar) and {100*richardson['soc_relative_change']:.4g}% (SOC).",
        '  This is a discretization check, not a complete error bound or a rate.',
        '- These are eV/radian torsional derivatives, not quantized mode couplings.','',
        'Generated nuclear structures and normal modes:'])
    for r in quantum:
        lines.append(f"- GFN2 {r['repeats']}-repeat: {r['imaginary_modes']} imaginary modes; lowest {r['lowest_cm1']:.5g} cm^-1; largest Hessian-step frequency change {r['max_step_change_cm1']:.4g} cm^-1; carbonyl stretch {r['carbonyl_dominant_min_cm1']:.1f}-{r['carbonyl_dominant_max_cm1']:.1f} cm^-1.")
        lines.append(f"  Lowest-mode relative step change: {100*r['lowest_mode_relative_step_change']:.3g}%; small absolute changes do not establish relative convergence of soft modes.")
    lines.extend(['- Public PII-2T carbonyl Raman bands: approximately 1696-1704 cm^-1,',
        '  in different films, not Sun\'s spin devices. MMFF predicts about 1895 cm^-1.',
        '  The quantum method is semiempirical; agreement on one band does not',
        '  validate low-frequency torsions, packing or damping.',
        f"- Single-repeat inner-sphere hole reorganization: {reorganization['inner_sphere_hole_reorganization_eV']:.5g} eV (GFN2 four-point estimate).",
        f"  The same method gives a vertical hole-creation energy of {(reorganization['cation_at_neutral_Eh']-reorganization['neutral_at_neutral_Eh'])*27.211386245981:.5g} eV, not calibrated to experiment or DFT delta-SCF.",
        '  Absolute GFN2 energies must not be used here to assign contact alignment.',
        f"- 198 diagonal scalar hole-mode couplings calculated from charge-state force differences; largest |g|={hole_couplings['largest_absolute_coupling_eV']:.5g} eV.",
        f"  One-surface harmonic relaxation energy={hole_couplings['one_surface_linear_reorganization_eV']:.5g} eV; multiply by two for the equal-curvature four-point estimate.",
        f"  {100*hole_couplings['reorganization_fraction_phonon_energy_above_kBT_300K']:.4g}% of this harmonic reorganization is carried by modes above kBT at 300 K.",
        '  No transfer integral, external reorganization or mobility follows from this alone.',
        f"- The conditional equal-energy quantum hopping kernel is {hopping['quantum_to_classical_kernel_ratio']:.4g} times its classical Gaussian limit.",
        '  This uses independent harmonic sites, no disorder or external reorganization.',
        '  Under the published in-plane mobility converted with the Einstein relation:'])
    for r in hopping['diffusion_controls']:
        lines.append(f"  assumed spacing {r['spacing_nm']} nm: required scalar transfer {r['required_transfer_meV']:.4g} meV; spin loss per event {100*r['conditional_spin_loss_per_event_if_T1_70ps']:.4g}% IF microscopic T1=70 ps.")
    lines.extend(['  These are conditional requirements, not calculated transfer amplitudes,',
        '  a cross-plane transport prediction, or an identification of Hanle time with T1.',
        '  IMPORTANT: a subsequent thermal-amplitude test fails for the softest',
        '  Cartesian modes (about 0.70 eV direct energy vs 0.013 eV harmonic).',
        '  The hopping numbers above are therefore NOT accepted material predictions.',
        '  Curvilinear torsional or anharmonic sampling is required; the mismatch',
        '  does not measure the actual relaxed torsional barrier.',
        '- 20 ps unthermostatted four-repeat trajectories were completed at two timesteps.'])
    for r in dynamics:
        lines.append(f"  dt={r['dt_fs']} fs: energy span {r['energy_peak_to_peak_kcal_mol']:.5g} kcal/mol, drift {r['energy_drift_kcal_mol']:.5g} kcal/mol, mean temperature {r['mean_temperature_K']:.4g} K.")
    lines.extend(['  These test integration, not ensemble convergence or a spin lifetime.',
        '- Isolated MMFF tetramer harmonic thermal displacements are too large',
        '  for an unqualified small-amplitude room-temperature treatment.','',
        'Remaining work before a material claim:',
        '1. Validate charged and neutral conformations, packing and force surfaces',
        '   against DFT and public structural/vibrational constraints.',
        '2. Calculate scalar and SOC mode derivatives on those same geometries,',
        '   including consistent relativistic representation and projection terms.',
        '3. Derive the bath spectrum and charge/spin transport together, retaining',
        '   interference or other specified spin-generation processes.',
        '4. Compare a device response with explicit thickness, injection, contact',
        '   and detection uncertainties. Do not identify Hanle-fit times with T1.',
        '', 'Derivations, assumptions and source references: PROJECTION_AND_VIBRATIONS.txt.',
        'Current manuscript and original experimental source cells are unchanged.'])
    (ROOT/'SUN_VIBRATION_RESULTS.txt').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.5),layout='constrained')
    for key,color,label in [('scalar_relative_change','#176a79','Scalar'),('soc_relative_change','#b04b3c','SOC')]:
        axes[0].loglog([r['step_deg'] for r in refinement],[r[key] for r in refinement],'o-',color=color,label=label)
    axes[0].set(xlabel='Displacement step (degree)',ylabel='Successive relative change');axes[0].legend(frameon=False)
    axes[0].set_xticks([.0625,.125,.25,.5],['0.0625','0.125','0.25','0.5'])
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    low_mode_count=0
    for n,color in [(1,'#176a79'),(2,'#b04b3c')]:
        with (NUC/f'gfn2/{n}/frequencies.csv').open() as f:
            frequencies=np.array([float(r['frequency_cm-1']) for r in csv.DictReader(f)])
        axes[1].step(frequencies,np.arange(1,len(frequencies)+1),where='post',color=color,label=f'{n} repeat(s)')
        low_mode_count=max(low_mode_count,int(np.count_nonzero(frequencies<=100)))
    axes[1].set(xlim=(0,100),ylim=(0,low_mode_count+2),xlabel='GFN2 frequency (cm$^{-1}$)',ylabel='Cumulative mode count');axes[1].legend(frameon=False)
    axes[2].axhspan(1695.6,1704,color='#929292',alpha=.3,label='Published films')
    for i,r in enumerate(quantum):
        axes[2].plot([i,i],[r['carbonyl_dominant_min_cm1'],r['carbonyl_dominant_max_cm1']],'o-',color='#176a79')
    axes[2].plot([2,2],[min(r['carbonyl_dominant_mode_min_cm1'] for r in carbonyl['models']),
                           max(r['carbonyl_dominant_mode_max_cm1'] for r in carbonyl['models'])],'o-',color='#b04b3c')
    axes[2].set(xticks=[0,1,2],xticklabels=['GFN2: 1','GFN2: 2','MMFF'],ylabel='Carbonyl stretch (cm$^{-1}$)')
    axes[2].legend(frameon=False,loc='center right')
    for ax in axes: ax.spines[['top','right']].set_visible(False)
    fig.savefig(NUC/'quantum_validation.png',dpi=180)
    print('\n'.join(lines))


if __name__=='__main__':
    main()
