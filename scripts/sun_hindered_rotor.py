"""GFN2 rigid-bond torsional potential and its explicitly clamped rotor spectrum.

All intrafragment bond lengths/angles are preserved. Other coordinates are
fixed, so this is a conditional potential, not a relaxed free-energy barrier.
"""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import sys
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from sun_anharmonic_md import ROOT,BOHR,EH_EV,KB,backbone_torsions
from sun_oligomer_modes import oligomer


def bond_component(mol,start,blocked):
    seen={blocked};todo=[start];part=[]
    while todo:
        i=todo.pop()
        if i in seen:continue
        seen.add(i);part.append(i)
        todo.extend(a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors())
    return np.array(sorted(part))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyze',action='store_true',help='reuse the computed GFN2 potential')
    parser.add_argument('--refine',action='store_true',help='add half-degree-scale points near the equilibrium torsion')
    args=parser.parse_args()
    base=ROOT/'data/sun_material/oligomer_modes/gfn2/2_internal'
    out=ROOT/'data/sun_material/anharmonic/rigid_rotor';out.mkdir(parents=True,exist_ok=True)
    mol=Chem.SDMolSupplier(str(base/'optimized.sdf'),removeHs=False)[0]
    heavy=sum(a.GetAtomicNum()>1 for a in mol.GetAtoms())
    torsions=backbone_torsions(mol)
    torsion=next(q for q in torsions if (q[1]<heavy//2)!=(q[2]<heavy//2))
    left,i,j,right=torsion
    coords=np.array(mol.GetConformer().GetPositions());numbers=[a.GetAtomicNum() for a in mol.GetAtoms()]
    moving=bond_component(mol,j,i)
    axis=coords[j]-coords[i];axis/=np.linalg.norm(axis)
    mass=np.array([a.GetMass() for a in mol.GetAtoms()])
    tangent=np.cross(axis,coords[moving]-coords[j])
    inertia=float(np.sum(mass[moving,None]*tangent*tangent))*1.66053906660e-47
    q0=rdMolTransforms.GetDihedralRad(mol.GetConformer(),*torsion)
    worker=Path(__file__).with_name('sun_anharmonic_worker.py')
    process=None if args.analyze else subprocess.Popen([sys.executable,'-u',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    rows=[]
    if args.refine:
        if args.analyze:raise ValueError('choose refinement or analysis')
        with (out/'potential.csv').open() as f:
            rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    points=(q0+np.linspace(-.15,.15,61)+np.pi)%(2*np.pi)-np.pi if args.refine else np.linspace(-np.pi,np.pi,73)
    try:
        for q in ([] if args.analyze else points):
            copy=Chem.Mol(mol)
            rdMolTransforms.SetDihedralRad(copy.GetConformer(),*torsion,float(q))
            x=np.asarray(copy.GetConformer().GetPositions())
            process.stdin.write(json.dumps(dict(numbers=numbers,positions=(x/BOHR).tolist()))+'\n');process.stdin.flush()
            line=process.stdout.readline()
            if not line:raise RuntimeError('force worker exited')
            r=json.loads(line)
            # RDKit rotates the j-side fragment; verify dR/dq rather than assume sign.
            eps=1e-5;plus=Chem.Mol(copy);minus=Chem.Mol(copy)
            rdMolTransforms.SetDihedralRad(plus.GetConformer(),*torsion,float(q+eps))
            rdMolTransforms.SetDihedralRad(minus.GetConformer(),*torsion,float(q-eps))
            dx=(plus.GetConformer().GetPositions()-minus.GetConformer().GetPositions())/(2*eps)
            derivative=float(np.sum(np.asarray(r['gradient'])*EH_EV/BOHR*dx))
            rows.append(dict(angle_rad=float(q),energy_eV=float(r['energy']*EH_EV),torque_derivative_eV_rad=derivative))
            print('rotor',len(rows),q,rows[-1]['energy_eV'],flush=True)
        if args.analyze:
            with (out/'potential.csv').open() as f:
                rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        else:
            rows=sorted({r['angle_rad']:r for r in rows}.values(),key=lambda r:r['angle_rad'])
            with (out/'potential.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    finally:
        if process is not None:process.stdin.close();process.wait(timeout=60)
    q=np.array([r['angle_rad'] for r in rows]);u=np.array([r['energy_eV'] for r in rows]);u-=min(u)
    periodic_error=abs(u[-1]-u[0]);u[-1]=u[0]
    spline=CubicSpline(q,u,bc_type='periodic')
    zero=float(np.min(spline(np.linspace(-np.pi,np.pi,65536,endpoint=False))))
    # Fourier spectral Hamiltonian of a single clamped periodic coordinate.
    results=[]
    for n in [1024,2048,4096]:
        grid=np.linspace(-np.pi,np.pi,n,endpoint=False)
        difference=np.subtract.outer(np.arange(n),np.arange(n))
        denominator=2*np.sin(np.pi*difference/n)**2
        np.fill_diagonal(denominator,1)
        kinetic=(-1.)**difference/denominator
        np.fill_diagonal(kinetic,(n*n+2)/12)
        h=1.054571817e-34**2/(2*inertia)/1.602176634e-19*kinetic+np.diag(spline(grid)-zero)
        e,v=eigh(h,overwrite_a=True)
        boltz=np.exp(-(e-e[0])/(KB*300));partition=float(boltz.sum());boltz/=partition
        prob=(v*v)@boltz
        results.append(dict(grid_points=n,retained_levels=len(e),ground_energy_eV=float(e[0]),first_gap_eV=float(e[1]-e[0]),thermal_energy_eV=float(e@boltz),partition_relative_to_ground=partition,highest_retained_state_probability=float(boltz[-1])))
        print('rotor quantum grid',results[-1],flush=True)
    with (out/'quantum_density.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['angle_rad','potential_eV','quantum_probability_per_rad','classical_probability_per_rad'])
        classical=np.exp(-(spline(grid)-zero)/(KB*300));classical/=classical.sum()
        w.writerows(zip(grid,spline(grid)-zero,prob/(2*np.pi/n),classical/(2*np.pi/n)))
    with (out/'levels.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['level','energy_eV','thermal_probability_300K']);w.writerows(zip(range(len(e)),e,boltz))
    report=dict(torsion_atoms=torsion,equilibrium_angle_rad=q0,clamped_inertia_kg_m2=inertia,
        periodic_energy_error_eV=periodic_error,conditional_rigid_barrier_eV=float(np.ptp(u)),grid_checks=results,energy_zero_relative_to_lowest_sample_eV=zero,
        scope='Rigid right-side rotation with the left fragment and bond axis clamped. GFN2 conditional energy curve, not a relaxed torsional free energy, film bath, or an electronic relaxation time. No phenomenological phonon linewidth is assigned.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
