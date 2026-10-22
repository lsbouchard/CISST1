"""Resolve stationary physical-spin torque without inventing a nuclear reservoir."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sun_driven_scba import lead_terms
from sun_intersite_transport import ROOT, HBAR, SIGMA


def main():
    base = ROOT / 'data/sun_material/driven'
    rows = []
    for tag in ['equilibrium', 'stack3p6']:
        for path in sorted((base / tag).glob('*/solution.npz')):
            if not path.with_name('summary.json').exists():
                continue
            meta = json.loads(path.with_name('summary.json').read_text())
            if meta.get('status') != 'converged':
                continue
            args = meta['arguments']
            if args['label'] in {'driven_8_d4', 'equilibrium_8_d4'}:
                continue
            z = np.load(path); operators = np.load(base / tag / f"operators_{args['orbitals']}.npz")
            h, q, spin = operators['h'], operators['q'], operators['spin']
            energy = z['energy']; gr, gn = z['gr'], z['gn']
            ga = gr.conj().transpose(0, 2, 1)
            li, _, width = lead_terms(energy, q, args['gamma'],
                                      (args['mu']+args['bias']/2, args['mu']-args['bias']/2),
                                      (args['spin_bias'], 0.), args['axis'])
            integrate = lambda a: np.trapezoid(a, energy, axis=0)/(2*np.pi*HBAR)
            collision = lambda r, i: integrate(-1j*(r@gn-gn@np.swapaxes(r.conj(), -1, -2)+i@ga-gr@i))
            contacts = [collision(-.5j*w, i) for w, i in zip(width, li)]
            phonon = collision(z['sr'], z['si'])
            pc=-1j*(z['sr']@gn-gn@z['sr'].conj().transpose(0,2,1)+z['si']@ga-gr@z['si'])
            phonon_rectangle=pc.sum(0)*(energy[1]-energy[0])/(2*np.pi*HBAR)
            coherent = -1j*(h@z['density']-z['density']@h)/HBAR
            residual = coherent + phonon + sum(contacts)
            for kind, observable in [('physical_2S_hbar', spin),
                                     ('bare_Pauli', np.array([np.kron(s, np.eye(len(h)//2)) for s in SIGMA]))]:
                for axis, s in enumerate(observable):
                    trace = lambda a: float(np.trace(s@a).real)
                    rows.append(dict(tag=tag, label=args['label'], operator=kind, axis=axis,
                                     coherent_torque_ps_inverse=trace(coherent),
                                     phonon_torque_ps_inverse=trace(phonon),
                                     phonon_ward_rectangle_ps_inverse=trace(phonon_rectangle),
                                     left_contact_ps_inverse=trace(contacts[0]),
                                     right_contact_ps_inverse=trace(contacts[1]),
                                     total_residual_ps_inverse=trace(residual),
                                     full_matrix_residual_ps_inverse=float(np.linalg.norm(residual))))
    if not rows:
        raise RuntimeError('Regenerate solution.npz caches before the torque audit')
    with (base / 'spin_balance.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    per_run={}
    for r in rows:
        if r['operator']!='bare_Pauli':continue
        key=r['tag']+'/'+r['label']
        record=per_run.setdefault(key,dict(max_phonon_ward_trapezoid_ps_inverse=0.,max_phonon_ward_rectangle_ps_inverse=0.))
        record['max_phonon_ward_trapezoid_ps_inverse']=max(record['max_phonon_ward_trapezoid_ps_inverse'],abs(r['phonon_torque_ps_inverse']))
        record['max_phonon_ward_rectangle_ps_inverse']=max(record['max_phonon_ward_rectangle_ps_inverse'],abs(r['phonon_ward_rectangle_ps_inverse']))
    report = dict(per_run=per_run,max_spin_residual_ps_inverse=max(abs(r['total_residual_ps_inverse']) for r in rows),
                  max_bare_spin_phonon_ward_residual_ps_inverse=max(abs(r['phonon_torque_ps_inverse']) for r in rows if r['operator']=='bare_Pauli'),
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  interpretation='Rates of dimensionless 2S/hbar or Pauli expectation. Multiply by hbar/2 for angular momentum per time. The coherent term includes SOC torque. No nuclear angular-momentum expectation or total electron-plus-lattice conservation is inferred from this reduced model.',
                  limitations='Uses finite-energy-window stationary Green functions. Scalar electron-phonon vertices commute with total bare Pauli spin, so their integrated bare-spin torque should vanish in a conserving continuum calculation. A nonzero value is a separate Ward-identity diagnostic, not physical spin transfer. Closing the total stationary matrix equation does not by itself establish this identity. Projected physical spin need not commute exactly with population/contact operators.')
    (base / 'spin_balance.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
