"""Generated pi-stacked pair with fixed spacing and GFN2-ranked lateral slips.

3.6 and 4.4 angstrom are structural sensitivity constraints from Park 2022,
not assignments of the packing in Sun's spin-pumping devices.
"""
from pathlib import Path
import csv
import json
import subprocess
import sys
import numpy as np
from rdkit import Chem
from sun_anharmonic_md import ROOT,BOHR,EH_EV


def main():
    out=ROOT/'data/sun_material/stack';out.mkdir(parents=True,exist_ok=True)
    mono=Chem.SDMolSupplier(str(ROOT/'data/sun_material/oligomer_modes/gfn2/1/optimized.sdf'),removeHs=False)[0]
    x=mono.GetConformer().GetPositions();aromatic=np.array([a.GetIsAromatic() for a in mono.GetAtoms()])
    center=x[aromatic].mean(axis=0);_,_,axes=np.linalg.svd(x[aromatic]-center,full_matrices=False)
    if np.linalg.det(axes)<0:axes[-1]*=-1
    x=(x-center)@axes.T
    pair=Chem.CombineMols(mono,mono);conf=Chem.Conformer(pair.GetNumAtoms());pair.RemoveAllConformers();pair.AddConformer(conf)
    numbers=[a.GetAtomicNum() for a in pair.GetAtoms()];heavy=np.array([a.GetAtomicNum()>1 for a in mono.GetAtoms()])
    worker=Path(__file__).with_name('sun_anharmonic_worker.py')
    process=subprocess.Popen([sys.executable,'-u',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    rows=[];best={}
    try:
        for spacing in [3.6,4.4]:
            for sx in [-3.,-1.5,0.,1.5,3.]:
                for sy in [-3.,-1.5,0.,1.5,3.]:
                    y=x+np.array([sx,sy,spacing]);dist=np.linalg.norm(x[:,None]-y[None,:],axis=2)
                    min_all=float(dist.min());min_heavy=float(dist[heavy][:,heavy].min())
                    if min_all<1.1 or min_heavy<2.:
                        rows.append(dict(spacing_angstrom=spacing,slip_x_angstrom=sx,slip_y_angstrom=sy,min_interatomic_angstrom=min_all,min_heavy_angstrom=min_heavy,energy_eV='',status='steric_screen_reject'))
                        continue
                    positions=np.vstack([x,y]);process.stdin.write(json.dumps(dict(numbers=numbers,positions=(positions/BOHR).tolist()))+'\n');process.stdin.flush()
                    line=process.stdout.readline()
                    if not line:raise RuntimeError('GFN2 worker stopped')
                    energy=json.loads(line)['energy']*EH_EV
                    row=dict(spacing_angstrom=spacing,slip_x_angstrom=sx,slip_y_angstrom=sy,min_interatomic_angstrom=min_all,min_heavy_angstrom=min_heavy,energy_eV=energy,status='evaluated')
                    rows.append(row)
                    if spacing not in best or energy<best[spacing][0]:best[spacing]=(energy,positions,row)
                    print(json.dumps(row),flush=True)
        for spacing,(energy,positions,row) in best.items():
            for i,q in enumerate(positions):pair.GetConformer().SetAtomPosition(i,q)
            with Chem.SDWriter(str(out/f'stack_{spacing:g}.sdf')) as w:w.write(pair)
            Chem.MolToXYZFile(pair,str(out/f'stack_{spacing:g}.xyz'))
        with (out/'slip_scan.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        report=dict(candidates=[r[2] for r in best.values()],
                    structural_source='Park et al. 2022 doi:10.1038/s41467-022-30420-6: about 3.6 A freeze-dried GIWAXS spacing and about 4.4 A inferred solution-fibril stacking. These do not identify Sun device packing.',
                    construction='Two identical neutral butyl-truncated capped repeats, parallel aromatic best-fit planes; frozen intramolecular structures; 5x5 lateral slip grid; GFN2 lowest sampled energy at each fixed plane separation.',
                    limitations='Coarse conditional slip search, not geometry optimization, equilibrium film sampling, experimentally assigned packing, handedness, full side chains or a transport network.')
        (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:process.stdin.close();process.wait(timeout=60)


if __name__=='__main__':main()
