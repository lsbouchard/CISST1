"""Picture-changed Dirac spin for the contracted nuclear one-electron X2C model.

Output is dimensionless 2S/hbar in the reference scalar-MO basis.
"""
from pathlib import Path
import json
import numpy as np
from pyscf import gto,lib
from pyscf.x2c.x2c import SpinOrbitalX2CHelper

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/electronic/def2-svp_grid2'
SIGMA=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)


def spin_blocks(mol):
    s=mol.intor_symmetric('int1e_ovlp');n=len(s)
    # Integration by parts gives <p_a p_b> = -<d_a d_b phi|phi>.
    p=-mol.intor('int1e_ipipovlp').reshape(3,3,n,n)
    trace=np.einsum('aamn->mn',p)
    large=np.array([np.kron(a,s) for a in SIGMA])
    small=np.array([sum(np.kron(SIGMA[b],2*p[a,b]-(trace if a==b else 0)) for b in range(3)) for a in range(3)])
    return large,small/(4*lib.param.LIGHT_SPEED**2)


def validate():
    mol=gto.M(atom='H 0 0 0; H 0 0 1',basis='def2-svp',verbose=0)
    large,small=spin_blocks(mol);transform=np.vstack(mol.sph2spinor_coeff())
    exact=mol.intor('int1e_spsigmasp_spinor')/(4*lib.param.LIGHT_SPEED**2)
    residual=float(np.linalg.norm(np.array([transform.conj().T@a@transform for a in small])-exact))
    np.testing.assert_allclose(np.array([transform.conj().T@a@transform for a in small]),exact,atol=1e-13)
    # The same X2C transformation maps the four-component identity to overlap.
    helper=SpinOrbitalX2CHelper(mol);helper.xuncontract=False
    s=np.kron(np.eye(2),mol.intor_symmetric('int1e_ovlp'))
    t=np.kron(np.eye(2),mol.intor_symmetric('int1e_kin'))/(2*lib.param.LIGHT_SPEED**2)
    np.testing.assert_allclose(helper.picture_change((s,t)),s,atol=1e-10)
    return residual


def main():
    lib.num_threads(2);residual=validate()
    geom=ROOT/'data/sun_material/fragment/torsion_p0.0.xyz'
    mol=gto.M(atom='\n'.join(geom.read_text().splitlines()[2:]),basis='def2-svp',verbose=0,max_memory=4000)
    large,small=spin_blocks(mol)
    helper=SpinOrbitalX2CHelper(mol);helper.xuncontract=False
    operators=helper.picture_change((large,small))
    with np.load(OUT/'torsion_p0.0.npz') as z:
        c=np.kron(np.eye(2),z['coeff'])
    transformed=np.array([c.T@a@c for a in operators])
    np.savez_compressed(OUT/'physical_spin.npz',operators=transformed)
    result=dict(operator='2 S_D / hbar, positive-energy picture-changed using contracted nuclear one-electron X2C',
        shape=list(transformed.shape),spinor_integral_test_residual=residual,
        hermiticity_residual=float(np.linalg.norm(transformed-transformed.conj().transpose(0,2,1))),
        limitations='Consistent with nuclear one-electron X2C representation, not a self-consistent many-electron relativistic observable or magnetic g tensor.')
    (OUT/'physical_spin.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
