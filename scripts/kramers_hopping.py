#!/usr/bin/env python3
"""Zero-field, single-doublet, incoherent hopping consistency checks."""
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
# Doublet coordinates must not be identified with physical spin without projection.
TAU = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def quaternion(amplitude, vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(amplitude) or np.any(~np.isfinite(vector)):
        raise ValueError('Require a finite scalar and real 3-vector.')
    return amplitude * np.eye(2) + 1j * np.einsum('a,aij->ij', vector, TAU)


def kernel(energies, amplitudes, beta):
    """Classical-site quantum-doublet generator; energy and time units are synthetic.

    amplitudes[i,j] maps source j to destination i and reverse blocks are adjoints.
    Detailed-balanced scalar hopping factors multiply each operator channel.
    """
    energies = np.asarray(energies, dtype=float)
    operators = np.asarray(amplitudes, dtype=complex)
    n = len(energies)
    if operators.shape != (n, n, 2, 2) or not np.isfinite(beta) or beta <= 0:
        raise ValueError('Invalid block shape or inverse temperature.')
    if np.any(~np.isfinite(energies)) or np.any(~np.isfinite(operators)):
        raise ValueError('Parameters must be finite.')
    size = 2*n
    generator = np.zeros((size**2, size**2), dtype=complex)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            block = operators[i, j]
            if not np.allclose(block, TAU[1] @ block.conj() @ TAU[1], atol=1e-13, rtol=0):
                raise ValueError('Hop block is not time-reversal invariant in the chosen Kramers bases.')
            if not np.allclose(block, operators[j, i].conj().T, atol=1e-13, rtol=0):
                raise ValueError('Reverse block must be the adjoint.')
            exponent = -beta*(energies[i]-energies[j])/4
            if abs(exponent) > 300:
                raise ValueError('Rate exponent outside tested numerical range.')
            jump = np.zeros((size, size), dtype=complex)
            jump[2*i:2*i+2, 2*j:2*j+2] = np.exp(exponent)*block
            product = jump.conj().T @ jump
            generator += np.kron(jump.conj(), jump)
            generator -= (np.kron(np.eye(size), product)+np.kron(product.T, np.eye(size)))/2
    return generator


def polarization(state):
    """Dimensionless doublet Bloch coordinates, not a physical-spin calibration."""
    n = state.shape[0]//2
    return np.array([np.trace(np.kron(np.eye(n), s) @ state).real for s in TAU])


def generate():
    rng = np.random.default_rng(20260930)
    rows = []
    for case in range(40):
        n = 3
        energies = rng.uniform(-1, 1, n)
        blocks = np.zeros((n, n, 2, 2), dtype=complex)
        for i in range(n):
            for j in range(i):
                blocks[i, j] = quaternion(rng.normal(), rng.normal(size=3))
                blocks[j, i] = blocks[i, j].conj().T
        generator = kernel(energies, blocks, 2)
        rho = np.zeros((2*n, 2*n), dtype=complex)
        rho[:2, :2] = np.eye(2)/2
        for time in (0, 0.01, 0.1, 1, 10):
            result = (expm(time*generator) @ rho.reshape(-1, order='F')).reshape(2*n, 2*n, order='F')
            spin = polarization(result)
            rows.append((case, time, *spin, np.trace(result).real, np.linalg.eigvalsh(result).min()))
    with (ROOT/'data/kramers_hopping_controls.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['case', 'time_reference_units', 'doublet_x', 'doublet_y', 'doublet_z', 'trace', 'minimum_eigenvalue'])
        writer.writerows(rows)
    assert max(abs(value) for row in rows for value in row[2:5]) < 1e-12
    print('Verified 200 finite-time samples: no polarization from an unpolarized single-doublet hopping input.')


if __name__ == '__main__':
    generate()
