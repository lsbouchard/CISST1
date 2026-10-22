"""Energy-window and grid checks for the contacted physical-spin response."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from run_sun_driven import make_bath
from sun_driven_scba import solve, spin_response
from sun_intersite_transport import ROOT, HBAR


def main():
    base = ROOT / 'data/sun_material/driven/stack3p6'
    inp = base / 'operators_8.npz'
    z = np.load(inp); h, q, spin = z['h'], z['q'], z['spin']
    eigen = np.linalg.eigvalsh(h)
    rows = []
    for spacing, tail in [(.002, 2.), (.001, 2.)]:
        energy = np.arange(np.floor((eigen.min()-tail)/spacing),
                           np.ceil((eigen.max()+tail)/spacing)+1)*spacing
        bath, _ = make_bath(spacing)
        eq = solve(h, q, bath, energy, gamma=.03, mu=(.1, .1), tolerance=1e-12)
        for omega in [spacing, 2*spacing]:
            r = spin_response(eq, h, q, spin[2], bath, .03, (.1, .1), omega, tolerance=1e-11)
            r['phonon_charge_response_abs'] = abs(r.pop('phonon_charge_response'))
            r.update(spacing_eV=spacing, tail_eV=tail,
                     phase_time_ps=HBAR*r['susceptibility_imag_per_eV']/(omega*r['susceptibility_real_per_eV']),
                     spectral_weight_error=eq['report']['spectral_weight_error'])
            rows.append(r)
            print(json.dumps(r), flush=True)
    out = base / 'ac_window_check'; out.mkdir(exist_ok=True)
    with (out / 'response.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    summary = dict(rows=rows, operator_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
                   producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   solver_sha256=hashlib.sha256(Path(__file__).with_name('sun_driven_scba.py').read_bytes()).hexdigest(),
                   limitation='Contacted response with fixed phonon occupations during the probe; not intrinsic T1.')
    (out / 'check.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
