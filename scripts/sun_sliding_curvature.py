"""Check forces and rigid-slide curvatures before assigning interchain phonons."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from rdkit import Chem
from sun_anharmonic_md import BOHR, EH_EV
from sun_intersite_transport import ROOT


def main():
    source = ROOT / 'data/sun_material/stack/stack_3.6.sdf'
    mol = Chem.SDMolSupplier(str(source), removeHs=False)[0]
    xyz = mol.GetConformer().GetPositions()
    indices = list(Chem.GetMolFrags(mol)[1])
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    worker = Path(__file__).with_name('sun_anharmonic_worker.py')
    process = subprocess.Popen([sys.executable, '-u', str(worker)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    rows = []
    try:
        for axis, shift in [(-1, 0.)] + [(a, s) for a in [0, 1] for s in [-.02, -.01, .01, .02]]:
            x = xyz.copy()
            if axis >= 0:
                x[indices, axis] += shift
            process.stdin.write(json.dumps(dict(numbers=numbers, positions=(x / BOHR).tolist())) + '\n')
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError('GFN2 force worker failed')
            result = json.loads(line)
            gradient = np.array(result['gradient'])[indices].sum(axis=0) * EH_EV / BOHR
            rows.append(dict(axis=axis, displacement_A=shift, energy_eV=result['energy'] * EH_EV,
                             gradient_x_eV_A=gradient[0], gradient_y_eV_A=gradient[1]))
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError(f'GFN2 worker exit {code}')
    curvatures = []
    for step in [.02, .01]:
        columns = []
        for axis in [0, 1]:
            pair = [next(r for r in rows if r['axis'] == axis and r['displacement_A'] == s * step)
                    for s in [-1, 1]]
            columns.append([(pair[1][f'gradient_{a}_eV_A'] - pair[0][f'gradient_{a}_eV_A']) / (2 * step)
                            for a in ['x', 'y']])
        raw = np.array(columns).T
        curvature = (raw + raw.T) / 2
        curvatures.append(dict(step_A=step, matrix_eV_A2=curvature.tolist(),
                               antisymmetry_norm_eV_A2=float(np.linalg.norm(raw - raw.T)),
                               eigenvalues_eV_A2=np.linalg.eigvalsh(curvature).tolist()))
    out = ROOT / 'data/sun_material/driven/sliding'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'gfn2_curvature.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    report = dict(reference_gradient_eV_A=[rows[0]['gradient_x_eV_A'], rows[0]['gradient_y_eV_A']],
                  curvatures=curvatures, geometry_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
                  limitations='GFN2 local rigid-slide diagnostic, not a PBE film Hessian. The reference is not relaxed in these coordinates. Curvature alone does not define thermal normal modes at a nonstationary geometry; no phonon frequency or lifetime assigned.')
    (out / 'gfn2_curvature.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
