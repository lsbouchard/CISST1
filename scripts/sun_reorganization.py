"""Four-point GFN2 inner-sphere hole reorganization of a capped repeat."""
from pathlib import Path
import json
import csv
import subprocess
import sys
import atexit
import numpy as np
from scipy.optimize import minimize
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/sun_material/oligomer_modes/gfn2/1'
OUT=BASE/'hole_reorganization'
BOHR=.529177210544;HARTREE_EV=27.211386245981


def main():
    OUT.mkdir(exist_ok=True)
    mol=Chem.SDMolSupplier(str(BASE/'optimized.sdf'),removeHs=False)[0]
    numbers=[a.GetAtomicNum() for a in mol.GetAtoms()]
    x0=np.load(BASE/'optimized_bohr.npy')
    processes={q:subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('sun_charged_force_worker.py')),str(q)],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) for q in [0,1]}
    def close():
        for p in processes.values():
            p.stdin.close();p.wait(timeout=60)
    atexit.register(close)
    trace=[]
    def point(x,q):
        p=processes[q]
        p.stdin.write(json.dumps(dict(numbers=numbers,positions=x.reshape(-1,3).tolist()))+'\n');p.stdin.flush()
        line=p.stdout.readline()
        if not line:
            raise RuntimeError('force worker failed')
        r=json.loads(line)
        return r['energy'],np.array(r['gradient']).ravel()
    def objective(x):
        energy,gradient=point(x,1)
        trace.append(dict(evaluation=len(trace),energy_Eh=energy,max_gradient_Eh_bohr=float(np.max(abs(gradient)))))
        if len(trace)%100==0:
            print(trace[-1],flush=True)
        return energy,gradient
    e00,g00=point(x0,0);e10,_=point(x0,1)
    result=minimize(objective,x0.ravel(),method='BFGS',jac=True,options=dict(gtol=1e-6,maxiter=2000))
    if np.max(abs(result.jac))>3e-6:
        raise RuntimeError('cation optimization not converged')
    e11=float(result.fun);e01,_=point(result.x,0)
    for i,p in enumerate(result.x.reshape(-1,3)*BOHR):
        mol.GetConformer().SetAtomPosition(i,p)
    Chem.MolToXYZFile(mol,str(OUT/'cation.xyz'))
    with (OUT/'optimization.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=trace[0]);writer.writeheader();writer.writerows(trace)
    summary=dict(neutral_at_neutral_Eh=e00,cation_at_neutral_Eh=e10,cation_at_cation_Eh=e11,neutral_at_cation_Eh=e01,
        hole_relaxation_eV=(e10-e11)*HARTREE_EV,neutral_distortion_eV=(e01-e00)*HARTREE_EV,
        inner_sphere_hole_reorganization_eV=(e10-e11+e01-e00)*HARTREE_EV,
        max_cation_gradient_Eh_bohr=float(np.max(abs(result.jac))),
        scope='Single capped repeat, gas-phase GFN2-xTB, charge +1 and uhf=1, standard method without added spin-polarization correction; 300 K electronic occupations.',
        caveats='No environment reorganization, transfer integral, rate, mobility or T1 is determined. Cation Hessian not evaluated; optimized point has not been checked for all unstable directions.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
