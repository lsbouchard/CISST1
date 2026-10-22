"""Internal-coordinate GFN2 optimization using geomeTRIC and isolated forces."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import atexit
import numpy as np
from geometric.engine import Engine
from geometric.molecule import Molecule
from geometric.optimize import run_optimizer
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/sun_material/oligomer_modes'
BOHR=.529177210544


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args();n=args.repeats
    out=BASE/'gfn2'/f'{n}_internal';out.mkdir(parents=True,exist_ok=True)
    rd=Chem.SDMolSupplier(str(BASE/f'oligomer_{n}.sdf'),removeHs=False)[0]
    initial=Molecule(str(BASE/f'oligomer_{n}.xyz'))
    numbers=[a.GetAtomicNum() for a in rd.GetAtoms()]
    worker=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('sun_tblite_worker.py'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def close():
        worker.stdin.close();worker.wait(timeout=60)
    atexit.register(close)
    class ForceEngine(Engine):
        def calc_new(self,coords,dirname):
            worker.stdin.write(json.dumps(dict(numbers=numbers,positions=coords.reshape(-1,3).tolist()))+'\n');worker.stdin.flush()
            line=worker.stdout.readline()
            if not line: raise RuntimeError('force worker failed')
            result=json.loads(line)
            return dict(energy=result['energy'],gradient=np.array(result['gradient']).ravel())
    engine=ForceEngine(initial)
    trajectory=run_optimizer(customengine=engine,input=str(BASE/f'oligomer_{n}.xyz'),prefix=str(out/'optimization'),
        maxiter=300,convergence_grms=3e-7,convergence_gmax=1e-6,convergence_energy=1e-10,
        convergence_drms=1e-5,convergence_dmax=3e-5)
    coordinates=trajectory.xyzs[-1]/BOHR
    result=engine.calc_new(coordinates.ravel(),str(out))
    if max(abs(result['gradient']))>3e-6: raise RuntimeError('geometry not stationary')
    np.save(out/'optimized_bohr.npy',coordinates)
    for i,p in enumerate(coordinates*BOHR):rd.GetConformer().SetAtomPosition(i,p)
    Chem.MolToXYZFile(rd,str(out/'optimized.xyz'))
    with Chem.SDWriter(str(out/'optimized.sdf')) as writer:writer.write(rd)
    summary=dict(energy_Eh=result['energy'],max_gradient_Eh_bohr=float(max(abs(result['gradient']))),optimizer='geomeTRIC 1.1.1',
                 scope='Generated isolated GFN2-xTB oligomer; local geometry optimization, not experimental film structure.')
    (out/'geometry.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
