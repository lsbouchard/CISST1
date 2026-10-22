"""Regenerate the driven-model report and figures from saved calculation outputs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem
from sun_intersite_transport import ROOT


def main():
    base = ROOT / 'data/sun_material/driven'
    rows, responses = [], []
    for tag in ['equilibrium', 'stack3p6']:
        geometry = {'equilibrium':'oligomer_modes/gfn2/2_internal/optimized.sdf',
                    'stack3p6':'stack/stack_3.6.sdf'}[tag]
        mol = Chem.SDMolSupplier(str(base.parent / geometry), removeHs=False)[0]
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]
        coordinates = mol.GetConformer().GetPositions()
        # Match the ordered heavy-atom repeat partition of the electronic producer.
        centers = [coordinates[part].mean(axis=0) for part in np.array_split(heavy, 2)]
        direction = centers[1]-centers[0]; direction /= np.linalg.norm(direction)
        for path in sorted((base / tag).glob('*/summary.json')):
            record = json.loads(path.read_text())
            if record.get('status') != 'converged':
                continue
            args = record['arguments']
            if args['label'] in {'driven_8_d4', 'equilibrium_8_d4'}:
                continue
            if 'result' in record and abs(args['bias']) > 0:
                r = record['result']
                p = r['outgoing_lead_polarization']
                rows.append(dict(tag=tag, label=args['label'], orbitals=args['orbitals'],
                                 energy_spacing_eV=args['spacing'], gamma_eV=args['gamma'],
                                 energy_tail_eV=args['tail'],
                                 retarded_form=args.get('retarded_form','hilbert'),
                                 bias_eV=args['bias'], particle_current_ps_inverse=r['particle_into_device_per_ps'][0],
                                 polarization_norm_percent=100 * float(np.linalg.norm(p)),
                                 polarization_along_pair_percent=100 * float(np.dot(p, direction)),
                                 polarization_x=p[0], polarization_y=p[1], polarization_z=p[2],
                                 charge_balance_ps_inverse=r['charge_balance_per_ps'],
                                 energy_balance_eV_ps=r['energy_balance_eV_ps'],
                                 spectral_weight_error=r['spectral_weight_error']))
            if 'inverse' in record:
                responses.append(record)
    if not rows:
        raise RuntimeError('No completed driven calculations')
    rows.sort(key=lambda r:(r['tag']=='stack3p6',r['orbitals'],-r['energy_spacing_eV'],r['energy_tail_eV']))
    with (base / 'driven_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    lines = ['DRIVEN MULTIORBITAL RESULTS', '==========================', '',
             'These are conditional molecular-pair calculations, not validated predictions',
             "of Sun's film mobility, intrinsic spin relaxation, or absolute inverse voltage.", '',
             'Driven Fock-SCBA plus kinetic phonon occupations:',
             'tag / run: current (ps^-1), outgoing polarization magnitude (%)']
    for r in rows:
        lines.append(f"{r['tag']} / {r['label']}: {r['particle_current_ps_inverse']:.10g}, {r['polarization_norm_percent']:.10g}; longitudinal {r['polarization_along_pair_percent']:.10g}%.")
    indexed = {(r['tag'],r['label']):r for r in rows}
    if ('stack3p6','driven_16_d2_tight') in indexed:
        suffix='conserving' if ('stack3p6','driven_16_d2_conserving') in indexed else 'tight'
        a=indexed[('stack3p6','driven_8_d2_'+suffix)];b=indexed[('stack3p6','driven_16_d2_'+suffix)]
        lines += ['', 'Orbital-space convergence warning:',
                  f"N=8 to N=16 ({suffix} runs): charge-current change {100*(b['particle_current_ps_inverse']/a['particle_current_ps_inverse']-1):.5g}%; polarization-magnitude ratio {b['polarization_norm_percent']/a['polarization_norm_percent']:.6g}.",
                  'The spin observable is not orbital-space converged. The N=8 inverse',
                  'coefficients below are pilot molecular responses, not converged material',
                  'conversion coefficients. Converged charge current would not establish',
                  'converged spin transport.']
    lines += ['', 'The polarization percentages above include a factor of 100. They are',
              'not polarization fractions and are not measured experimental values.', '',
             'Longitudinal denotes the generated repeat-center displacement, not an assigned',
             'macroscopic chiral or film transport axis.', '',
              'Matched linear responses:']
    for r in responses:
        a = r['arguments']
        lines += [f"{a['tag']} / {a['label']}: G = {r['conductance_S']:.9g} S; C = {r['compressibility_per_eV']:.9g} eV^-1."]
        for inv in r['inverse']:
            lines.append(f"  spin axis {inv['axis']}: open-circuit chemical-potential ratio = {inv['open_circuit_electrochemical_voltage_per_spin_splitting']:.9g}; Onsager residual = {inv['onsager_residual_per_ps_eV']:.4g} ps^-1 eV^-1.")
        for ac in r['spin_response']:
            if ac['phase_time_ps'] is not None:
                lines.append(f"  probe hbar*omega = {ac['probe_energy_eV']:.6g} eV: contacted phase ratio = {ac['phase_time_ps']:.8g} ps; continuity norm = {ac['continuity_norm']:.3g}.")
    lines += ['', 'Interpretation and remaining requirements', '-----------------------------------------',
              'The Hamiltonians are calculated for generated finite geometries. The current',
              'electron-phonon operator is a declared site-potential extension of monomer',
              'diagonal hole-energy derivatives. It is not the full multiorbital coupling.',
              'The chemical potential and wide-band contact broadening are assumed inputs.',
              'The side-chain-truncated geometries do not assign experimental film handedness',
              'or packing. Their small spin signal is not a bound on the experimental film.',
              'No experimental enantiomer pair is assigned, so the computed signal is not',
              'presented as a demonstrated chirality-odd material response.',
              'The high-frequency mode selection excludes anharmonic soft modes.',
              '', 'Occupation feedback does not establish a directed vibrational angular',
              'momentum: real-mode populations alone omit the required cross-mode correlations.',
              'This does not require the electronic helical-frame mechanism to have circulating',
              'phonons. Its material test instead requires chiral packing and the actual',
              'momentum-resolved electron-phonon couplings and sampled-bath affinity.',
              'The interchain sliding derivatives provide independent electronic operators,',
              'but do not supply film mode frequencies, damping, or a packing distribution.',
              '', 'A contacted spin susceptibility is not an intrinsic T1. The AC calculation',
              'holds phonon occupations fixed during the probe; DC can include their response.',
              'A pair conductance does not establish bulk mobility. The code labels the',
              'formal diffusion conversion as conditional, not a material prediction.',
              '', "Sun's inverse voltage additionally requires the spin-pumping boundary source,",
              'sample/contact geometry, resistance and excitation-area calibration. No fitted',
              'relaxation time or invented experimental voltage is supplied here.',
              'In particular, interface spin injection through the film thickness and lateral',
              'voltage detection are not represented by this two-terminal molecular pair.',
              '', 'See DRIVEN_MULTIORBITAL_DERIVATION.txt and per-run JSON provenance.']
    curvature = base / 'sliding/gfn2_curvature.json'
    if curvature.exists():
        c = json.loads(curvature.read_text())
        lines += ['', 'GFN2 rigid-slide diagnostic:', f"Reference gradient (eV/A): {c['reference_gradient_eV_A']}"]
        for r in c['curvatures']:
            lines.append(f"step {r['step_A']} A; curvature eigenvalues (eV/A^2): {r['eigenvalues_eV_A2']}")
    forces = base / 'sliding/force_operators.json'
    if forces.exists():
        c = json.loads(forces.read_text())
        lines += ['', 'PBE/X2C sliding derivatives:']
        for r in c['records']:
            lines.append(f"N={r['orbitals']} axis {r['axis']}: scalar norm {r['scalar_operator_norm_eV_A']:.7g} eV/A, spin-dependent norm {r['spin_operator_norm_eV_A']:.7g} eV/A, minimum AO overlap {r['minimum_AO_overlap']:.9g}.")
    control = base / 'stack3p6/spinfree_control.json'
    if control.exists():
        c = json.loads(control.read_text())
        lines += ['', 'SOC-off control of the apparent response time:']
        for r in c['rows']:
            lines.append(f"{r['model']}: phase ratio {r['phase_time_ps']:.10g} ps; spin commutator norm {r['closed_electronic_spin_commutator_eV']:.8g} eV.")
        lines += ['The finite phase survives without spin-orbit coupling and therefore cannot',
                  'be identified with intrinsic spin-lattice relaxation. Tuning the contact',
                  'broadening to reproduce a measured time would not derive a material T1.']
    window = base / 'stack3p6/ac_window_check/check.json'
    if window.exists():
        lines += ['', 'AC energy-window/grid checks:']
        for r in json.loads(window.read_text())['rows']:
            lines.append(f"dE={r['spacing_eV']} eV, tail={r['tail_eV']} eV, probe={r['probe_energy_eV']} eV: phase {r['phase_time_ps']:.8g} ps, continuity norm {r['continuity_norm']:.4g}.")
    torque = base / 'spin_balance.json'
    if torque.exists():
        c = json.loads(torque.read_text())
        lines += ['', 'Stationary spin-torque audit:',
                  f"Total spin-balance residual: {c['max_spin_residual_ps_inverse']:.6g} ps^-1."]
        if 'max_bare_spin_phonon_ward_residual_ps_inverse' in c:
            lines += [f"Maximum bare-spin phonon Ward residual across ALL historical controls: {c['max_bare_spin_phonon_ward_residual_ps_inverse']:.6g} ps^-1.",
                      'The scalar bath should conserve total bare spin. This second residual is',
                      'a numerical consistency diagnostic, not physical spin transfer. Small',
                      'polarization values require both energy-window and orbital-space checks.']
        for name, value in c.get('per_run',{}).items():
            if name.endswith('conserving'):
                lines.append(f"Preferred {name}: rectangle Ward residual {value['max_phonon_ward_rectangle_ps_inverse']:.6g} ps^-1; trapezoid residual {value['max_phonon_ward_trapezoid_ps_inverse']:.6g} ps^-1.")
    orbital = base / 'electronic_angular_momentum.csv'
    if orbital.exists():
        lines += ['', 'Electronic orbital angular momentum about the pair centroid:']
        with orbital.open() as stream:
            for r in csv.DictReader(stream):
                vector = [float(r[f'L_{a}_over_hbar']) for a in 'xyz']
                lines.append(f"{r['tag']} / {r['label']}: <L>/hbar = {vector}.")
        lines += ['This is a leading nonrelativistic orbital diagnostic, not a mechanical',
                  'rotation rate or a phonon angular momentum. Its nonzero value does not',
                  'alone specify a spin affinity or a Barnett field.']
    lines += ['', 'Requirements for the requested joint material prediction',
              '-------------------------------------------------------',
              '1. A relaxed chiral packing ensemble constrained by public structural data,',
              '   including the collective interchain restoring forces absent from a free pair.',
              '2. Full matrix derivatives in its stable vibrational coordinates, retaining',
              '   spatial/momentum correlations and SOC modulation without fitting a target T1.',
              '3. A connected transport network with interface spin injection and lateral',
              '   voltage probes, jointly checked against charge transport and spin dynamics.',
              'The present output supplies molecular operators and controlled response tests,',
              'but has not completed these material-level requirements.']
    (ROOT / 'DRIVEN_MULTIORBITAL_RESULTS.txt').write_text('\n'.join(lines) + '\n')
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    preferred=[('equilibrium','driven_8_d2_conserving'),('stack3p6','driven_8_d2_tight'),
               ('stack3p6','driven_8_d2_conserving'),('stack3p6','driven_16_d2_tight'),('stack3p6','driven_16_d2_conserving')]
    plot_rows=[indexed[k] for k in preferred] if all(k in indexed for k in preferred) else rows
    labels = [f"{'interchain' if r['tag']=='stack3p6' else 'intrachain'}\nN={r['orbitals']}, {1000*r['energy_spacing_eV']:g} meV\n{'explicit Fock' if r['retarded_form']=='explicit' else 'spectral PV'}" for r in plot_rows]
    colors = ['#247a67' if r['tag']=='stack3p6' else '#b54c5b' for r in plot_rows]
    x = np.arange(len(plot_rows))
    axes[0].bar(x, [r['particle_current_ps_inverse'] for r in plot_rows], color=colors)
    axes[0].set_ylabel('Particle current (ps$^{-1}$)')
    polarizations = np.array([r['polarization_norm_percent'] for r in plot_rows])
    axes[1].scatter(x, polarizations, c=colors, s=40)
    axes[1].set_yscale('log'); axes[1].set_ylabel('Outgoing polarization magnitude (%)')
    positive = polarizations[polarizations>0]
    axes[1].set_ylim(10**np.floor(np.log10(positive.min()/2)),
                     10**np.ceil(np.log10(positive.max()*2)))
    axes[1].grid(axis='y', alpha=.2)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=35, ha='right', fontsize=7)
    fig.suptitle('Conditional molecular-pair model; 50 meV bias, 300 K')
    fig.savefig(base / 'driven_comparison.png', dpi=180)
    fig.savefig(base / 'driven_comparison.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    selected = sorted([r for r in responses if r['arguments']['tag']=='stack3p6' and r['arguments'].get('retarded_form','hilbert')=='hilbert'],
                      key=lambda r:r['arguments']['gamma'])
    if selected:
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), constrained_layout=True)
        widths = np.array([r['arguments']['gamma'] for r in selected])
        phases = [r['spin_response'][1]['phase_time_ps']*1000 for r in selected]
        inverse = [np.linalg.norm([i['open_circuit_electrochemical_voltage_per_spin_splitting'] for i in r['inverse']]) for r in selected]
        ax[0].loglog(widths*1000, phases, 'o-', color='#247a67', label='Contacted spin phase')
        from sun_intersite_transport import HBAR
        ax[0].loglog(widths*1000, HBAR/widths*1000, '--', color='#b54c5b', label=r'$\hbar/\Gamma$')
        ax[0].set_ylabel('Time (fs)'); ax[0].legend(frameon=False, fontsize=8)
        ax[1].loglog(widths*1000, inverse, 'o-', color='#785295')
        ax[1].set_ylabel('Inverse chemical-potential ratio (norm)')
        for r in responses:
            if r['arguments']['tag']=='stack3p6' and r['arguments']['label'].endswith('conserving'):
                width=1000*r['arguments']['gamma']
                ax[0].scatter([width],[1000*r['spin_response'][1]['phase_time_ps']],marker='D',color='black',s=25,label='Explicit Fock check',zorder=4)
                ax[1].scatter([width],[np.linalg.norm([i['open_circuit_electrochemical_voltage_per_spin_splitting'] for i in r['inverse']])],marker='D',color='black',s=25,zorder=4)
        ax[0].legend(frameon=False,fontsize=8)
        for a in ax:
            a.set_xlabel('Assumed contact broadening (meV)'); a.grid(alpha=.2)
        fig.suptitle('Interchain pair: contact dependence, not bulk relaxation')
        fig.savefig(base / 'contact_response.png', dpi=180)
        fig.savefig(base / 'contact_response.pdf', metadata={'CreationDate':None, 'ModDate':None})
        plt.close(fig)
    files=[base/tag/'driven_8_d2_conserving/phonons.csv' for tag in ['equilibrium','stack3p6']]
    if all(p.exists() for p in files):
        fig,ax=plt.subplots(1,2,figsize=(8,3.2),constrained_layout=True)
        for a,path,title in zip(ax,files,['Intrachain pair','Interchain pair']):
            with path.open() as stream:ph=list(csv.DictReader(stream))
            for site,color in [(0,'#247a67'),(1,'#b54c5b')]:
                selected=[r for r in ph if int(r['site'])==site]
                a.plot([1000*float(r['phonon_energy_eV']) for r in selected],
                       [float(r['occupation'])-float(r['bose_300K']) for r in selected],
                       '.',color=color,label=f'Site {site+1}',markersize=4)
            a.axhline(0,color='.6',linewidth=.7);a.set_title(title)
            a.set_xlabel('Retained phonon energy (meV)');a.set_ylabel(r'$n-n_{\mathrm{B}}$ (300 K)')
            a.legend(frameon=False,fontsize=8)
        fig.suptitle('Occupation feedback at 50 meV bias; assumed site-potential coupling')
        fig.savefig(base/'phonon_occupations.png',dpi=180)
        fig.savefig(base/'phonon_occupations.pdf',metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
