"""Run a declared multiorbital molecular vibronic model, not a fitted film."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import shutil
import numpy as np
from sun_driven_scba import VibronicBath,solve
from sun_intersite_transport import ROOT,KB


def make_bath(spacing,scale=1.,cutoff=None):
    cutoff=KB*300 if cutoff is None else cutoff
    source=ROOT/'data/sun_material/oligomer_modes/gfn2/1/hole_phonon_couplings.csv'
    with source.open() as f:rows=list(csv.DictReader(f))
    chosen=[r for r in rows if float(r['phonon_energy_eV'])>=cutoff]
    offsets=np.array([max(1,round(float(r['phonon_energy_eV'])/spacing)) for r in chosen])
    weights=np.array([float(r['diagonal_hole_coupling_eV'])**2*scale**2 for r in chosen])
    unique=np.unique(offsets);grouped=np.array([weights[offsets==i].sum() for i in unique])
    bath=VibronicBath(unique,grouped,spacing)
    meta=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        original_modes=len(rows),retained_modes=len(chosen),binned_energies=len(unique),cutoff_eV=cutoff,
        max_frequency_rounding_eV=float(max(abs(float(r['phonon_energy_eV'])-o*spacing) for r,o in zip(chosen,offsets))),
        retained_single_site_reorganization_eV=float(sum(float(r['reorganization_eV']) for r in chosen)),
        all_mode_single_site_reorganization_eV=float(sum(float(r['reorganization_eV']) for r in rows)),scale=scale,
        vertex_definition='For each site and retained mode: g_h * Q_site (sign irrelevant for this site-independent Fock model). Q_site is the projected Lowdin population. Identical independent monomer baths on both repeats.',
        missing='Actual multiorbital mode derivatives; interchain phonons; explicit SOC modulation; mode coherences; anharmonic soft modes. A diagonal hole-energy derivative is extended to a site-potential operator as a declared model assumption.')
    return bath,meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',choices=['equilibrium','stack3p6'],required=True)
    p.add_argument('--orbitals',type=int,default=8)
    p.add_argument('--spacing',type=float,default=.004)
    p.add_argument('--gamma',type=float,default=.03)
    p.add_argument('--mu',type=float,default=.1)
    p.add_argument('--bias',type=float,default=.05)
    p.add_argument('--spin-bias',type=float,default=0.)
    p.add_argument('--axis',type=int,default=2)
    p.add_argument('--feedback',action='store_true')
    p.add_argument('--escape',type=float,default=0.)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--tail',type=float,default=1.)
    p.add_argument('--tolerance',type=float,default=2e-10)
    p.add_argument('--occupation-tolerance',type=float,default=2e-5)
    p.add_argument('--label',required=True)
    p.add_argument('--retarded-form',choices=['hilbert','explicit'],default='explicit')
    p.add_argument('--initial',type=Path)
    p.add_argument('--progress',action='store_true')
    p.add_argument('--occupation-mixing',type=float,default=.3)
    args=p.parse_args()
    directory=ROOT/'data/sun_material/driven'/args.tag
    inp=directory/f'operators_{args.orbitals}.npz';z=np.load(inp)
    h,q,spin=z['h'],z['q'],z['spin']
    eigen=np.linalg.eigvalsh(h)
    lo=np.floor((eigen.min()-args.tail)/args.spacing);hi=np.ceil((eigen.max()+args.tail)/args.spacing)
    energy=np.arange(lo,hi+1)*args.spacing
    bath,bmeta=make_bath(args.spacing,args.scale)
    bath.retarded_form=args.retarded_form
    initial=None
    if args.initial:
        with np.load(args.initial) as cache:initial={k:cache[k] for k in ['si','so','sr','occupation','energy']}
        if initial['si'].shape!=(len(energy),len(h),len(h)) or not np.allclose(initial['energy'],energy):
            raise ValueError('warm-start grid or orbital dimensions differ')
    out=directory/args.label;out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(Path(__file__),out/'runner_source.py')
    shutil.copy2(Path(__file__).with_name('sun_driven_scba.py'),out/'solver_source.py')
    started=time.monotonic()
    arguments=dict(vars(args));arguments['initial']=str(args.initial) if args.initial else None
    provenance=dict(arguments=arguments,operator_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
                    solver_sha256=hashlib.sha256(Path(__file__).with_name('sun_driven_scba.py').read_bytes()).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),bath=bmeta)
    if args.initial:provenance['initial_sha256']=hashlib.sha256(args.initial.read_bytes()).hexdigest()
    try:
        solution=solve(h,q,bath,energy,gamma=args.gamma,mu=(args.mu+args.bias/2,args.mu-args.bias/2),
                       spin_bias=(args.spin_bias,0),axis=args.axis,feedback=args.feedback,
                       escape_ps_inverse=args.escape,tolerance=args.tolerance,
                       occupation_tolerance=args.occupation_tolerance,initial=initial,
                       occupation_mixing=args.occupation_mixing,
                       progress=(lambda row:print(json.dumps(row),flush=True)) if args.progress else None)
    except Exception as error:
        provenance.update(status='failed',error=str(error),elapsed_s=time.monotonic()-started)
        (out/'summary.json').write_text(json.dumps(provenance,indent=2)+'\n')
        raise
    report=solution['report'];rho=solution['density']
    report['physical_spin_2S_over_hbar']=[float(np.trace(s@rho).real) for s in spin]
    drain=report['particle_into_device_per_ps'][1]
    report['outgoing_lead_polarization']=(np.array(report['lead_pauli_spin_into_device_per_ps'][1])/drain).tolist() if abs(drain)>1e-12 else None
    np.savez_compressed(out/'solution.npz',**{k:v for k,v in solution.items() if k!='report'})
    with (out/'phonons.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['site','phonon_energy_eV','weight_eV2','occupation','bose_300K','emission_coefficient_ps-1','absorption_coefficient_ps-1'])
        for site in range(2):
            w.writerows(zip([site]*len(bath.offsets),bath.energies,bath.weights_eV2,solution['occupation'][site],bath.bose,solution['emission'][site],solution['absorption'][site]))
    provenance.update(status='converged',result=report,energy_grid_points=len(energy),elapsed_s=time.monotonic()-started,
        limitations='Finite generated molecule, assumed nonmagnetic wide-band contacts and chemical potential; independent high-frequency site-potential modes; fixed phonon frequencies and clamped coherent displacement. Fock-SCBA plus kinetic occupations, not a complete retarded phonon Dyson calculation, a packed film, intrinsic T1 or absolute Sun voltage.')
    (out/'summary.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance,indent=2))


if __name__=='__main__':main()
