#!/usr/bin/env python3
"""Check that a cached rerun preserves SCF logs, caches and matrix entries."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/electronic/def2-svp_grid2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrices():
    with (OUT/'coupling_matrices.csv').open() as stream:
        return np.array([[float(r[k]) for k in ['real_eV_per_rad','imag_eV_per_rad']] for r in csv.DictReader(stream)])


def main():
    before={p.name:digest(p) for p in OUT.iterdir() if p.suffix in {'.log','.npz','.chk'}}
    values=matrices()
    result=subprocess.run([sys.executable,str(ROOT/'scripts/run_sun_fragment.py'),'--resume'],cwd=ROOT,capture_output=True,text=True)
    (ROOT/'build').mkdir(exist_ok=True)
    (ROOT/'build/sun_restart.log').write_text(result.stdout+result.stderr)
    result.check_returncode()
    assert all(digest(OUT/name)==value for name,value in before.items())
    np.testing.assert_allclose(matrices(),values,rtol=1e-10,atol=1e-11)
    record=dict(logs_and_binary_caches_preserved=True,coupling_matrices_reproduced=True,
                maximum_absolute_difference=float(np.max(abs(matrices()-values))),
                preserved_sha256=before,runner_sha256=digest(ROOT/'scripts/run_sun_fragment.py'))
    (ROOT/'data/sun_material/restart_verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='preserved_sha256'},indent=2))


if __name__=='__main__':
    main()
