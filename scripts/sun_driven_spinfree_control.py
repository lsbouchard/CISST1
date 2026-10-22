"""Test whether the contacted spin phase persists with all SOC switched off."""
import json
from pathlib import Path
import hashlib
import numpy as np
from run_sun_driven import make_bath
from sun_driven_scba import solve, spin_response
from sun_intersite_transport import ROOT, HBAR, SIGMA


def main():
    base = ROOT / 'data/sun_material/driven/stack3p6'
    z = np.load(base / 'operators_8.npz'); n = len(z['h']) // 2
    scalar = (z['h'][:n, :n] + z['h'][n:, n:]) / 2
    bath, _ = make_bath(.002)
    spin = np.kron(SIGMA[2], np.eye(n)); rows = []
    eigen = np.linalg.eigvalsh(z['h'])
    energy = np.arange(np.floor((eigen.min()-2)/.002), np.ceil((eigen.max()+2)/.002)+1)*.002
    for label, h in [('SOC', z['h']), ('spin_free', np.kron(np.eye(2), scalar))]:
        eq = solve(h, z['q'], bath, energy, gamma=.03, mu=(.1, .1), tolerance=1e-12)
        r = spin_response(eq, h, z['q'], spin, bath, .03, (.1, .1), .002, tolerance=1e-11)
        r['phonon_charge_response_abs'] = abs(r.pop('phonon_charge_response'))
        r.update(model=label, phase_time_ps=HBAR*r['susceptibility_imag_per_eV']/(.002*r['susceptibility_real_per_eV']),
                 closed_electronic_spin_commutator_eV=float(np.linalg.norm(h@spin-spin@h)))
        rows.append(r); print(json.dumps(r), flush=True)
    result = dict(rows=rows, contact_escape_time_ps=HBAR/.03,
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  interpretation='Bare Pauli spin used for a matched SOC on/off control. Spin-independent electron-phonon vertices conserve total bare spin when SOC is absent. A finite response phase in that limit is not intrinsic spin-lattice relaxation.')
    (base / 'spinfree_control.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
