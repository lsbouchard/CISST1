#!/usr/bin/env python3
"""Small relativistic finite-displacement engine pilot, not a CISS calculation."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', type=Path, required=True, help='Directory containing pam and dirac.x')
    parser.add_argument('--output', type=Path, default=ROOT/'data/dirac_pilot')
    args = parser.parse_args()
    install, output_root = args.install.resolve(), args.output.resolve()
    for required in ('pam', 'dirac.x'):
        if not (install/required).is_file():
            parser.error(f'Missing DIRAC installation file: {install/required}')
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for spinfree in (False, True):
        for displacement in (-0.01, 0.0, 0.01):
            tag = ('sf' if spinfree else 'soc') + f'_{displacement:+.2f}'.replace('+', 'p').replace('-', 'm')
            folder = output_root / tag
            folder.mkdir(parents=True, exist_ok=True)
            inp = '**DIRAC\n.WAVE FUNCTION\n**HAMILTONIAN\n.X2C\n'
            if spinfree:
                inp += '.SPINFREE\n'
            inp += '**INTEGRALS\n*READIN\n.UNCONTRACT\n**WAVE FUNCTION\n.SCF\n*SCF\n.CLOSED SHELL\n18\n.EVCCNV\n1.0D-8\n.MAXITR\n100\n**END OF\n'
            # A chosen achiral sulfur-containing engine test. Geometry is not a measured polymer structure.
            radius = 1.336 + displacement
            angle = math.radians(92.1) / 2
            x, z = radius * math.sin(angle) / 0.529177210903, radius * math.cos(angle) / 0.529177210903
            mol = f'INTGRL\nAchiral H2S engine pilot\nChosen geometry, coordinates in bohr\nC   2\n       16.    1\nS      0.0 0.0 0.0\nLARGE BASIS cc-pVDZ\n        1.    2\nH1 {x:.12f} 0.0 {z:.12f}\nH2 {-x:.12f} 0.0 {z:.12f}\nLARGE BASIS cc-pVDZ\nFINISH\n'
            (folder/'pilot.inp').write_text(inp)
            (folder/'pilot.mol').write_text(mol)
            environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            started = time.monotonic()
            # Private work/scratch paths prevent reuse of another run's output.
            with tempfile.TemporaryDirectory(prefix='ciss_dirac_'+tag+'_') as temporary:
                run_folder = Path(temporary)
                shutil.copy2(folder/'pilot.inp', run_folder/'pilot.inp')
                shutil.copy2(folder/'pilot.mol', run_folder/'pilot.mol')
                command = [sys.executable, str(install/'pam'), '--inp=pilot.inp', '--mol=pilot.mol',
                           '--noarch', '--scratch='+str(run_folder/'scratch'), '--timeout=300', '--mb=512']
                result = subprocess.run(command, cwd=run_folder, env=environment,
                                        capture_output=True, text=True, timeout=360)
                (folder/'launcher.log').write_text(result.stdout+result.stderr)
                outputs = sorted(run_folder.glob('*.out'))
                for output_path in outputs:
                    shutil.copy2(output_path, folder/output_path.name)
                result.check_returncode()
                if len(outputs) != 1:
                    raise RuntimeError(f'Expected one fresh DIRAC output, found {outputs}')
                output_path = folder/outputs[0].name
            output = output_path.read_text(errors='replace')
            if 'SCF not converged' in output or 'SEVERE ERROR' in output:
                raise RuntimeError('SCF failed: '+str(output_path))
            matches = re.findall(r'Total energy\s*:\s*([-+\d.EeDd]+)', output)
            if not matches:
                matches = re.findall(r'Final.*?energy\s*[:=]?\s*([-+\d.EeDd]+)', output, re.I)
            if not matches:
                raise RuntimeError('SCF energy not found: '+str(output_path))
            energy = float(matches[-1].replace('D', 'E').replace('d', 'e'))
            records.append(dict(model='spinfree-X2C' if spinfree else 'X2C-AMFI',
                                symmetric_bond_displacement_A=displacement, energy_Eh=energy,
                                elapsed_s=time.monotonic()-started,
                                input_sha256=hashlib.sha256((inp+mol).encode()).hexdigest(),
                                output_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest()))
            print(records[-1], flush=True)
    with (output_root/'energies.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    summary = dict(status='engine and finite-displacement validation only; no polymer T1 or CISS prediction',
                   basis='uncontracted cc-pVDZ', radius_A=1.336, angle_deg=92.1,
                   scf_error_vector_threshold=1e-8, executable=str(install/'dirac.x'),
                   executable_sha256=hashlib.sha256((install/'dirac.x').read_bytes()).hexdigest(),
                   samples=records)
    energies = {(r['model'], r['symmetric_bond_displacement_A']): r['energy_Eh'] for r in records}
    correction = lambda q: energies['X2C-AMFI', q]-energies['spinfree-X2C', q]
    summary['relativistic_minus_spinfree_energy_Eh'] = correction(0.)
    summary['central_derivative_of_energy_difference_Eh_per_A'] = (correction(.01)-correction(-.01))/.02
    summary['central_curvature_of_energy_difference_Eh_per_A2'] = (correction(.01)-2*correction(0.)+correction(-.01))/.01**2
    summary['derivative_scope'] = 'Total-energy control only, not a spin-phonon matrix element or relaxation rate.'
    (output_root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
