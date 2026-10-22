"""Leading nonrelativistic electronic orbital angular momentum in the driven pair."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from rdkit import Chem
from pyscf import gto, lib
from sun_intersite_transport import ROOT


def angular(mol, origin_bohr):
    with mol.with_common_orig(origin_bohr):
        return -1j * mol.intor('int1e_cg_irxp', comp=3, hermi=2)


def main():
    lib.num_threads(2)
    test = gto.M(atom='C 0 0 0', basis='sto-3g', spin=0, verbose=0)
    labels = test.ao_labels()
    px = next(i for i, s in enumerate(labels) if '2px' in s)
    py = next(i for i, s in enumerate(labels) if '2py' in s)
    np.testing.assert_allclose(angular(test, np.zeros(3))[2, py, px], 1j, atol=1e-12)
    base = ROOT / 'data/sun_material'; rows = []; provenance = []
    for tag, geom in [('equilibrium', 'oligomer_modes/gfn2/2_internal/optimized.sdf'),
                      ('stack3p6', 'stack/stack_3.6.sdf')]:
        sdf = Chem.SDMolSupplier(str(base / geom), removeHs=False)[0]
        xyz = sdf.GetConformer().GetPositions()
        heavy = [a.GetIdx() for a in sdf.GetAtoms() if a.GetAtomicNum()>1]
        origin = xyz[heavy].mean(axis=0) / lib.param.BOHR
        mol = gto.M(atom=[(a.GetSymbol(), xyz[a.GetIdx()]) for a in sdf.GetAtoms()],
                    basis='def2-svp', verbose=0)
        orbital = angular(mol, origin)
        momentum = 1j * mol.intor('int1e_ipovlp', comp=3)
        displacement = np.array([.31, -.27, .19])
        shifted = angular(mol, origin + displacement)
        correction = np.cross(displacement, momentum.transpose(1, 2, 0)).transpose(2, 0, 1)
        origin_error = float(np.linalg.norm(shifted - orbital + correction))
        if origin_error > 1e-8:
            raise RuntimeError(f'Angular-momentum origin identity failed: {origin_error}')
        electronic = np.load(base / 'intersite' / tag / 'electronic.npz')
        meta = json.loads((base / 'intersite' / tag / 'electronic.json').read_text())
        nocc = meta['electrons'] // 2
        for n in [4, 8, 16, 32]:
            c = electronic['coeff'][:, nocc-n//2:nocc+n//2]
            ell = np.array([np.kron(np.eye(2), c.T @ a @ c) for a in orbital])
            p = np.array([np.kron(np.eye(2), c.T @ a @ c) for a in momentum])
            np.savez_compressed(base / 'driven' / tag / f'operators_orbital_{n}.npz',
                                orbital_L_over_hbar=ell, momentum_atomic_units=p)
            for cache in sorted((base / 'driven' / tag).glob('*/solution.npz')):
                if not cache.with_name('summary.json').exists():
                    continue
                record = json.loads(cache.with_name('summary.json').read_text())
                if record.get('status') != 'converged':
                    continue
                args = record['arguments']
                if args['orbitals'] != n or args['label'] in {'driven_8_d4', 'equilibrium_8_d4'}:
                    continue
                density = np.load(cache)['density']
                angular_mean = np.einsum('aij,ji->a', ell, density).real
                p_mean = np.einsum('aij,ji->a', p, density).real
                rows.append(dict(tag=tag, label=args['label'], orbitals=n,
                                 **{f'L_{axis}_over_hbar':value for axis, value in zip('xyz', angular_mean)},
                                 **{f'p_{axis}_atomic_units':value for axis, value in zip('xyz', p_mean)}))
        provenance.append(dict(tag=tag, origin_bohr=origin.tolist(), origin_translation_error=origin_error,
                               geometry_sha256=hashlib.sha256((base / geom).read_bytes()).hexdigest()))
    with (base / 'driven/electronic_angular_momentum.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    result = dict(provenance=provenance, sign_test='L_z acting on p_x gives +i hbar p_y',
                  producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  definitions='L/hbar about the heavy-atom centroid; p in hbar/Bohr. Three Hermitian 2N-by-2N electronic operators, spin independent before projection.',
                  limitations='Leading nonrelativistic canonical orbital observable evaluated in scalar X2C orbitals; no relativistic picture change for L. Origin dependent when momentum is nonzero and can include extrinsic transport angular momentum, not only internal circulation. This is electronic orbital angular momentum, not molecular rigid-body rotation or phonon angular momentum. A mean L alone does not define a rotation frequency, spin affinity, or thermal Barnett field.')
    (base / 'driven/electronic_angular_momentum.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(metadata=result, rows=rows), indent=2))


if __name__ == '__main__':
    main()
