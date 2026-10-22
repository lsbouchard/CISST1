"""GFN2-xTB stationary oligomer and finite-difference vibrational Hessians.

Semiempirical electronic-structure cross-check; not a first-principles film.
"""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import time
import subprocess
import sys
import atexit
import numpy as np
from scipy.optimize import minimize,OptimizeResult
from scipy.linalg import eigh
from rdkit import Chem
from sun_oligomer_modes import vibrational_basis

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/sun_material/oligomer_modes'
BOHR=.529177210544;EH=4.3597447222060e-18;AMU=1.66053906660e-27


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--internal-start',action='store_true',help='use the independently converged geomeTRIC geometry')
    parser.add_argument('--geometry-only',action='store_true',help='verify and export the stationary geometry without Hessians')
    args=parser.parse_args();n=args.repeats
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out=BASE/'gfn2'/(f'{n}_internal_modes' if args.internal_start else str(n));out.mkdir(parents=True,exist_ok=True)
    mol=Chem.SDMolSupplier(str(BASE/f'oligomer_{n}.sdf'),removeHs=False)[0]
    numbers=np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    masses=np.array([a.GetMass() for a in mol.GetAtoms()])
    x=np.array(mol.GetConformer().GetPositions())/BOHR
    if args.internal_start:
        x=np.load(BASE/'gfn2'/f'{n}_internal'/'optimized_bohr.npy')
        if x.shape!=(len(numbers),3):raise ValueError('geometry shape mismatch')
    worker=Path(__file__).with_name('sun_tblite_worker.py')
    process=subprocess.Popen([sys.executable,'-u',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def close_worker():
        process.stdin.close()
        process.wait(timeout=60)
    atexit.register(close_worker)
    trace=[];start=time.monotonic()
    def objective(flat):
        process.stdin.write(json.dumps(dict(numbers=numbers.tolist(),positions=flat.reshape(-1,3).tolist()))+'\n')
        process.stdin.flush()
        response=process.stdout.readline()
        if not response:
            raise RuntimeError('GFN2 force worker failed')
        result=json.loads(response)
        energy=float(result['energy']);gradient=np.array(result['gradient']).ravel()
        trace.append(dict(evaluation=len(trace),energy_Eh=energy,max_gradient_Eh_bohr=float(np.max(abs(gradient)))))
        if len(trace)%50==0:
            print(n,'force evaluation',trace[-1],flush=True)
        return energy,gradient
    if args.internal_start:
        energy,gradient=objective(x.ravel())
        optimized=OptimizeResult(x=x.ravel(),fun=energy,jac=gradient,message='Imported geomeTRIC geometry; gradient independently rechecked.')
    else:
        optimized=minimize(objective,x.ravel(),method='BFGS',jac=True,options=dict(gtol=1e-6,maxiter=2000))
    x=optimized.x.reshape(-1,3)
    np.save(out/'optimized_bohr.npy',x)
    with (out/'optimization.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=trace[0]);writer.writeheader();writer.writerows(trace)
    if np.max(abs(optimized.jac))>3e-6:
        raise RuntimeError(f'geometry not stationary: {optimized.message}, gradient {np.max(abs(optimized.jac))}')
    for i,p in enumerate(x*BOHR):
        mol.GetConformer().SetAtomPosition(i,p)
    Chem.MolToXYZFile(mol,str(out/'optimized.xyz'))
    with Chem.SDWriter(str(out/'optimized.sdf')) as writer:
        writer.write(mol)
    if args.geometry_only:
        report=dict(energy_Eh=float(optimized.fun),max_gradient_Eh_bohr=float(np.max(abs(optimized.jac))),source_sha256=source_hash)
        (out/'geometry.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return
    basis,_=vibrational_basis(x,masses);freqs=[]
    for step in [.01,.005]:
        h=np.empty((x.size,x.size));flat=x.ravel()
        for i in range(x.size):
            shift=np.zeros(x.size);shift[i]=step
            _,plus=objective(flat+shift);_,minus=objective(flat-shift)
            h[:,i]=(plus-minus)/(2*step)
        asym=float(np.linalg.norm(h-h.T)/np.linalg.norm(h));h=(h+h.T)/2
        mw=h/np.sqrt(np.repeat(masses,3)[:,None]*np.repeat(masses,3)[None,:])
        ev,vec=eigh(basis.T@mw@basis)
        freq=np.sign(ev)*np.sqrt(abs(ev)*EH/(BOHR*1e-10)**2/AMU)/(2*np.pi*2.99792458e10)
        freqs.append(freq)
        np.savez_compressed(out/f'hessian_{step}.npz',hessian_Eh_bohr2=h,frequency_cm1=freq,modes=basis@vec,masses_amu=masses,coordinates_angstrom=x*BOHR)
        print(n,'hessian',step,'lowest',freq[0],'asymmetry',asym,flush=True)
    with (out/'frequencies.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['mode','frequency_cm-1','step_change_cm-1'])
        writer.writerows((i,a,a-b) for i,(a,b) in enumerate(zip(freqs[1],freqs[0])))
    e= (basis@vec).reshape(len(x),3,-1)/np.sqrt(masses)[:,None,None]
    weight=np.zeros(len(freq))
    for bond in mol.GetBonds():
        if bond.GetBondTypeAsDouble()==2 and sorted([bond.GetBeginAtom().GetAtomicNum(),bond.GetEndAtom().GetAtomicNum()])==[6,8]:
            i=bond.GetBeginAtomIdx();j=bond.GetEndAtomIdx();direction=(x[i]-x[j])/np.linalg.norm(x[i]-x[j])
            weight+=(direction@(e[i]-e[j]))**2
    dominant=np.argsort(weight)[-2*n:]
    summary=dict(repeats=n,method='GFN2-xTB / tblite 0.7.0; isolated neutral molecule; 300 K electronic occupations',
        optimizer_message=str(optimized.message),max_gradient_Eh_bohr=float(np.max(abs(optimized.jac))),
        energy_Eh=float(optimized.fun),imaginary_modes=int(np.sum(freqs[1]<0)),lowest_cm1=float(freqs[1][0]),
        max_step_change_cm1=float(np.max(abs(freqs[1]-freqs[0]))),
        carbonyl_dominant_min_cm1=float(min(freqs[1][dominant])),carbonyl_dominant_max_cm1=float(max(freqs[1][dominant])),
        elapsed_s=time.monotonic()-start,source_sha256=source_hash,
        worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
        limitations='Semiempirical, not DFT; one local conformer; no film packing, phonon damping, SOC or electronic relaxation. Carbonyl weights are not Raman intensities.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
