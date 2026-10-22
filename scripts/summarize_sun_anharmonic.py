"""Report calculated dynamics, transfer controls and explicit material gaps."""
import csv
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sun_intersite_transport import ROOT,SIGMA


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    geometry_labels={'equilibrium':'Optimized intrachain dimer','stack3p6':'Interchain pair',
                     'thermal_final':'Intrachain thermal snapshot'}
    base=ROOT/'data/sun_material';out=base/'anharmonic';md=out/'dimer_0.5fs_seed20261012'
    dynamics=json.loads((md/'summary.json').read_text());step=json.loads((md/'half_step_summary.json').read_text())
    rotor=json.loads((out/'rigid_rotor/summary.json').read_text());band=json.loads((out/'rigid_rotor/band_convergence.json').read_text())
    transfer=json.loads((base/'intersite/transport_controls/summary.json').read_text())
    coherent=json.loads((base/'intersite/coherent_control/summary.json').read_text())
    coherent_geometries={'equilibrium':coherent}
    coherent_geometries.update({p.parent.name:json.loads(p.read_text())
                               for p in sorted((base/'intersite/coherent_control').glob('*/summary.json'))})
    downfold=json.loads((base/'intersite/equilibrium/downfold_summary.json').read_text())
    localization={p.parent.name:dict(convergence=read_csv(p),sensitivity=read_csv(p.parent/'threshold_sensitivity.csv'))
                  for p in sorted((base/'intersite').glob('*/threshold_localization.csv'))}
    scf_diagnostics={}
    for geometry in localization:
        directory=base/'intersite'/geometry
        log=directory/('warm_scf.log' if geometry=='thermal_final' else 'electronic.log')
        gradients=re.findall(r'\|g\|=\s*([\d.eE+-]+)',log.read_text())
        if not gradients:raise RuntimeError('SCF residual missing: '+str(log))
        scf_diagnostics[geometry]=dict(final_logged_gradient_norm=float(gradients[-1]),
                                      scalar_converged=json.loads((directory/'electronic.json').read_text())['converged'])
    spin=[]
    for path in sorted((base/'intersite').glob('*/physical_spin_window*.npy')):
        operators=np.load(path)
        for site in [0,1]:
            indices=[site,site+2]
            blocks=operators[:,indices,:][:,:,indices]
            tensor=np.array([[np.trace(a@b).real/2 for b in SIGMA] for a in blocks])
            sv=np.linalg.svd(tensor,compute_uv=False)
            spin.append(dict(geometry=path.parent.name,window=int(path.stem.replace('physical_spin_window','')),site=site,
                             minimum_singular_value=float(min(sv)),maximum_singular_value=float(max(sv)),
                             identity_spin_trace=float(max(abs(np.trace(a)) for a in blocks))))
    if not spin:raise RuntimeError('physical-spin projection missing')
    trajectory=read_csv(md/'trajectory.csv');time=np.array([float(r['time_fs']) for r in trajectory])
    angles=np.unwrap(np.array([[float(r[f'torsion_{k}_rad']) for k in range(len(dynamics['torsion_atoms']))] for r in trajectory]),axis=0)
    angle_ranges=np.rad2deg(np.ptp(angles,axis=0)).tolist()
    summary=dict(dynamics=dynamics,step_check=step,rigid_rotor=rotor,rotor_basis_check=band,transfer_controls=transfer,
                 coherent_control=coherent,coherent_geometries=coherent_geometries,downfold=downfold,localization=localization,scf_diagnostics=scf_diagnostics,physical_spin=spin,torsion_observed_ranges_deg=angle_ranges,
                 material_mobility_predicted=False,material_T1_predicted=False,Sun_voltage_explained=False)
    (out/'combined_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    gap=band['checks'][-1]['first_gap_eV']
    lines=['ANHARMONIC DYNAMICS AND INTERSITE TRANSPORT: RESULTS','',
           'Conclusion: no validated simultaneous prediction of Sun\'s mobility, spin',
           'relaxation and inverse voltage has been obtained. The calculations below',
           'test actual generated molecular structures, not a fitted electronic T1.','',
           'DIRECT STRUCTURAL DYNAMICS',
           f"GFN2-xTB isolated neutral dimer: {dynamics['atoms']} atoms; preparation {dynamics['arguments']['preparation_fs']:g} fs; NVE production {dynamics['arguments']['production_fs']:g} fs.",
           f"Mean kinetic temperature {dynamics['mean_temperature_K']:.4g} K; sampled total-energy span {dynamics['energy_span_eV']:.5g} eV; drift {dynamics['energy_drift_eV']:.5g} eV (saved every 5 fs).",
           f"Same-state 200 fs check: energy span {step['coarse_energy_span_eV']:.5g} eV at 0.5 fs versus {step['fine_energy_span_eV']:.5g} eV at 0.25 fs.",
           f"Independent cold electronic restart changes the initial total energy by {step['initial_cold_restart_energy_difference_eV']:.3g} eV.",
           'Observed backbone torsional ranges (degrees): '+', '.join(f'{v:.3g}' for v in angle_ranges)+'.',
           'These are finite-trajectory ranges, not equilibrium confidence intervals.',
           'No production thermostat or harmonic force approximation is used.',
           'The nuclei are classical; this is not a quantum or packed-film ensemble.','',
           'CONDITIONAL INTER-REPEAT ROTOR',
           f"Clamped rigid-fragment barrier: {rotor['conditional_rigid_barrier_eV']:.5g} eV. This is not a relaxed free-energy barrier.",
           f"Lowest excitation about {1000*gap:.4g} meV, with a corresponding oscillation period about {2*np.pi*.00065821195695/gap:.4g} ps.",
           f"Plane-wave thermal energy at 300 K: {band['checks'][-1]['thermal_energy_eV']:.6g} eV; classical value {band['classical_thermal_energy_eV']:.6g} eV.",
           'No damping or bath linewidth is inferred from this isolated rotor.','',
           'CALCULATED TRANSFER AND MATCHED TRANSPORT CONTROLS']
    final_transfers=[r for r in transfer['records'] if r['window']==max(s['window'] for s in transfer['records'] if s['geometry']==r['geometry'])]
    for r in final_transfers:
        lines.append(f"{r['geometry']}, localization window {r['window']}: t={r['transfer_meV']:.5g} meV; |b|={r['soc_meV']:.5g} meV; spin-rotation fraction={r['spin_rotation_fraction']:.5g}.")
        if r['geometry'] in scf_diagnostics:
            lines.append(f"  Final logged scalar-SCF orbital-gradient norm (atomic units): {scf_diagnostics[r['geometry']]['final_logged_gradient_norm']:.3g}. The solver's final extra cycle uses a relaxed convergence check.")
        lines.append(f"  Conditional classical-chain mobility={r['classical_closure_mobility_cm2_Vs']:.5g} cm^2/(V s); uniform-mode fast decay time={r['classical_closure_fast_spin_time_ps']:.5g} ps; t_eff/sqrt(lambda kBT)={r['transfer_over_sqrt_lambda_kBT']:.4g}.")
        lines.append(f"  At assumed mu=0.60 cm^2/(V s), rate-cancelled fast spin time={r['fastest_spin_time_if_mu_0p60_ps']:.5g} ps; mobility needed for 70 ps={r['mobility_required_for_70ps_cm2_Vs']:.5g} cm^2/(V s).")
        lines.append(f"  Nominal sqrt(D*tau_uniform)={r['nominal_sqrt_D_tau_uniform_nm']:.5g} nm; NOT a spatial attenuation length for the fixed-axis 1D chain.")
        if r['geometry'] in localization:
            loc=localization[r['geometry']];last=loc['convergence'][-1]
            bvalues=[float(v['soc_norm_eV']) for v in loc['sensitivity']]
            lines.append(f"  Full occupied-space repeat-1 populations: {float(last['site0_population_on_repeat1']):.5g}, {float(last['site1_population_on_repeat1']):.5g}; population-cutoff 0.4-0.6 SOC range: {1000*min(bvalues):.5g}-{1000*max(bvalues):.5g} meV.")
    lines.extend(['The absolute Marcus numbers are conditional controls, NOT accepted material',
                  'predictions. A large transfer/sqrt(lambda kBT) ratio especially undermines',
                  'the weak-coupling reduction. The assumed periodic chain is not Sun\'s film.',
                  'All closures reuse the monomer inner-sphere reorganization energy;',
                  'packing-dependent and external reorganization have not been calculated.',
                  'The static-transfer (Condon) assumption excludes distinct nuclear',
                  'modulation of scalar and SOC amplitudes; its rate ratio is not a bound',
                  'on every spin-relaxation process in this polymer.',
                  'The reported time is the spatially uniform spin-mode decay. Static 1D',
                  'links also support an exact spin helix; return hops undo spin rotation.',
                  'Do not interpret this time as irreversible spin-lattice equilibration.',
                  'Full occupied-space convergence at a fixed population partition does not',
                  'define a unique physical polaron basis or establish basis-set convergence.',
                  'Physical spin was picture-changed in the initial 2/4/8/16-orbital',
                  'projections, not in every extended localized basis. The uniform-mode',
                  'controls use doublet coordinates, not a calibrated physical-spin T1.',
                  'The thermal endpoint is one distorted structure, not a transfer spectrum.',
                  'The stack is a frozen generated pair with a boundary minimum in the',
                  'coarse slip grid, not optimized packing or an assigned film handedness.',
                  'The static downfolding CSV checks omitted occupied/empty orbitals; it does',
                  'not replace the missing geometry-dependent spin-phonon collision operator.','',
                  'INTRINSIC CHARGE-SPIN CONVERSION',
                  'The independent single-doublet hopping model gives exactly zero direct',
                  'polarization and zero intrinsic inverse charge conversion, regardless of',
                  'the scalar bath rate. This is the previously identified model limitation,',
                  'not a rejection of CISS or of a driven angular-momentum bath.',
                  'The coherence-retaining elastic calculation uses the molecular SOC matrix',
                  'but assumes wide-band contacts and scans their broadening/alignment.'])
    for geometry,control in coherent_geometries.items():
        lines.append('  Geometry: '+geometry)
        for r in control['maxima']:
            if r['orbitals']<32:continue
            lines.append(f"  {r['orbitals']} orbitals, gamma={1000*r['contact_broadening_eV']:g} meV: largest sampled |P|={100*r['polarization_norm']:.5g}% at E-HOMO={r['energy_from_scalar_HOMO_eV']:.4g} eV, transmission={r['transmission']:.5g}.")
    lines.extend(['These are ideal lead-channel polarizations, not bulk spin populations or',
                  'Sun\'s inverse voltage. No resonance maximum is certified by the 1 meV grid.','',
                  'WHAT REMAINS UNRESOLVED',
                  'A current-generated angular-momentum bias has not been obtained from the',
                  'undriven nuclear trajectory. A matched quantum dissipative multiorbital',
                  'calculation, including electronic back reaction, packing and detector',
                  'conversion, is still required for the proposed mechanism.',
                  'The 70-350 ps ISHE and 0.4-3.5 ns ICISS fit times must remain distinct.',
                  'No fitted 70 ps lifetime or target polarization was inserted into a bath.',
                  'Original experimental source cells and the current manuscript are unchanged.',
                  '', 'Definitions, operators, assumptions: ANHARMONIC_TRANSPORT_DERIVATION.txt.'])
    (ROOT/'ANHARMONIC_TRANSPORT_RESULTS.txt').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    energy=np.array([float(r['energy_eV']) for r in trajectory]);axes[0,0].plot(time/1000,1000*(energy-energy[0]),color='#176a79')
    axes[0,0].set(xlabel='Production time (ps)',ylabel='Total energy change (meV)')
    for k in range(angles.shape[1]):axes[0,1].plot(time/1000,np.rad2deg(angles[:,k]-angles[0,k]),label=str(k))
    axes[0,1].set(xlabel='Production time (ps)',ylabel='Torsion change (degree)');axes[0,1].legend(title='Bond',ncol=3,frameon=False)
    potential=read_csv(out/'rigid_rotor/potential.csv');q=np.array([float(r['angle_rad']) for r in potential]);u=np.array([float(r['energy_eV']) for r in potential]);u-=min(u)
    axes[1,0].plot(np.rad2deg(q),u,color='#b04b3c');axes[1,0].set(xlabel='Inter-repeat torsion (degree)',ylabel='Clamped energy (eV)')
    for geometry in sorted(set(r['geometry'] for r in transfer['records'])):
        records=[r for r in transfer['records'] if r['geometry']==geometry]
        axes[1,1].semilogy([r['window'] for r in records],[r['fastest_spin_time_if_mu_0p60_ps'] for r in records],'o-',label=geometry_labels.get(geometry,geometry))
    axes[1,1].axhline(70,color='#777777',linestyle='--',label='70 ps reference')
    axes[1,1].set(xlabel='Localization window (orbitals)',ylabel='Uniform-mode decay time (ps)',
                  title='Assumed mobility: 0.60 cm$^2$/(V s)')
    axes[1,1].legend(frameon=False,loc='center right',bbox_to_anchor=(1,.58),fontsize=9)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'dynamics_transport.png',dpi=180);fig.savefig(out/'dynamics_transport.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig,axes=plt.subplots(len(coherent_geometries),2,figsize=(9,3.7*len(coherent_geometries)),layout='constrained',squeeze=False)
    for row,geometry in enumerate(coherent_geometries):
        directory=base/'intersite/coherent_control'
        if geometry!='equilibrium':directory=directory/geometry
        raw=read_csv(directory/'transmission.csv')
        largest_window=max(int(r['orbitals']) for r in raw)
        for gamma,color in [(.001,'#176a79'),(.01,'#b04b3c'),(.1,'#694b84')]:
            selected=[r for r in raw if int(r['orbitals'])==largest_window and float(r['contact_broadening_eV'])==gamma]
            energies=[float(r['energy_from_scalar_HOMO_eV']) for r in selected]
            axes[row,0].semilogy(energies,[float(r['transmission']) for r in selected],color=color,label=f'{1000*gamma:g} meV')
            axes[row,1].plot(energies,[100*float(r['polarization_norm']) for r in selected],color=color)
        axes[row,0].set(xlabel='Energy relative to scalar HOMO (eV)',ylabel='Transmission',title=geometry_labels.get(geometry,geometry))
        axes[row,1].set(xlabel='Energy relative to scalar HOMO (eV)',ylabel='Ideal-channel polarization (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,title='Assumed contact broadening',frameon=False)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'coherent_control.png',dpi=180);fig.savefig(out/'coherent_control.pdf',metadata={'CreationDate':None,'ModDate':None})
    print('\n'.join(lines))


if __name__=='__main__':main()
