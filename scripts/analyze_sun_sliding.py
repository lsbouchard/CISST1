"""Gauge-align finite-displacement interchain electronic force operators."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import svd
from rdkit import Chem
from pyscf import gto, lib
from sun_intersite_transport import ROOT, SIGMA


def molecule(path, basis):
    sdf = Chem.SDMolSupplier(str(path), removeHs=False)[0]
    xyz = sdf.GetConformer().GetPositions()
    return gto.M(atom=[(a.GetSymbol(), xyz[a.GetIdx()]) for a in sdf.GetAtoms()],
                 basis=basis, verbose=0)


def main():
    lib.num_threads(2)
    base = ROOT / 'data/sun_material'
    reference = base / 'intersite/stack3p6'
    meta = json.loads((reference / 'electronic.json').read_text())
    z0 = np.load(reference / 'electronic.npz')
    mol0 = molecule(base / 'stack/stack_3.6.sdf', meta['basis'])
    nocc = meta['electrons'] // 2
    out = base / 'driven/sliding'
    records, provenance, independence = [], {}, []
    frontier = z0['X'].T @ z0['overlap'] @ z0['coeff'][:, nocc-16:nocc+16]
    full_derivatives, raw_derivatives, ao_overlaps = [], [], []
    for axis in ['x', 'y']:
        matrices, overlaps = [], []
        for sign in ['minus', 'plus']:
            name = f'slide_{axis}_{sign}'
            directory = base / 'intersite' / name
            m = json.loads((directory / 'electronic.json').read_text())
            geometry = out / f'{name}.sdf'
            digest = hashlib.sha256(geometry.read_bytes()).hexdigest()
            if not m['converged'] or digest != m['geometry_sha256']:
                raise ValueError(f'Invalid electronic cache: {name}')
            provenance[name] = m
            z = np.load(directory / 'electronic.npz')
            mol = molecule(geometry, m['basis'])
            x = z['X']
            cross = z0['X'].T @ gto.intor_cross('int1e_ovlp', mol0, mol) @ x
            u, singular, vh = svd(cross, full_matrices=False)
            rotation = u @ vh
            overlaps.append(float(singular.min()))
            # Align the complete AO frame once, then take nested frontier blocks.
            c = x @ rotation.T @ frontier
            matrices.append(np.array([c.T @ a @ c for a in z['components']]) * 27.211386245981)
        raw = (matrices[1]-matrices[0])/.04
        derivative = (raw + raw.conj().transpose(0, 2, 1))/2
        derivative[0] = derivative[0].real
        derivative[1:] = 1j*derivative[1:].imag
        raw_derivatives.append(raw)
        full_derivatives.append(derivative)
        ao_overlaps.append(min(overlaps))
    for n in [4, 8, 16, 32]:
        indices = slice(16-n//2, 16+n//2)
        derivatives = []
        for axis, entire, overlap in zip(['x', 'y'], full_derivatives, ao_overlaps):
            derivative = entire[:, indices, indices]
            derivatives.append(derivative)
            records.append(dict(orbitals=n, axis=axis, displacement_A=.02,
                                minimum_AO_overlap=overlap,
                                removed_symmetry_error_eV_A=float(np.linalg.norm(
                                    derivative-raw_derivatives[['x','y'].index(axis)][:,indices,indices])),
                                scalar_operator_norm_eV_A=float(np.linalg.norm(derivative[0], 2)),
                                spin_operator_norm_eV_A=float(np.linalg.norm(
                                    sum(np.kron(s, a) for s, a in zip(SIGMA, derivative[1:])), 2))))
        np.savez_compressed(out / f'force_operators_{n}.npz',
                            derivative_components_eV_A=np.array(derivatives),
                            raw_derivative_components_eV_A=np.array([d[:,indices,indices] for d in raw_derivatives]))
        full = [np.kron(np.eye(2), d[0]) + sum(np.kron(s, a) for s, a in zip(SIGMA, d[1:]))
                for d in derivatives]
        traceless = [a - np.trace(a)*np.eye(2*n)/(2*n) for a in full]
        gram = np.array([[np.vdot(a, b).real for b in traceless] for a in traceless])
        independence.append(dict(orbitals=n, traceless_gram_eigenvalues_eV2_A2=np.linalg.eigvalsh(gram).tolist(),
                                 commutator_norm_eV2_A2=float(np.linalg.norm(full[0]@full[1]-full[1]@full[0], 2))))
    with (out / 'force_operators.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader(); writer.writerows(records)
    summary = dict(records=records, electronic_provenance=provenance, independence=independence,
                   definition='Central difference of scalar and three Pauli Hamiltonian components in the polar-overlap-aligned full Lowdin AO frame. Hermiticity and zero-field time reversal are enforced with the removed norm reported and raw matrices retained. Frontier windows are nested projections of this common derivative. Units eV/Angstrom. Force is minus this derivative.',
                   limitations='Rigid relative translations of a generated pair, not film normal modes. No displacement half-step or AO-basis convergence. Covariant finite-basis derivative, not an infinite-basis force operator. These are not quantized electron-phonon vertices until a dynamical mode and normalization are established.',
                   producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / 'force_operators.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
