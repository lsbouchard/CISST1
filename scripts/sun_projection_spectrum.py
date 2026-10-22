"""Converge SOC-mixed frontier energies in a fixed reference scalar MO basis.

This tests Hamiltonian truncation, not nuclear derivatives or physical X2C spin.
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.linalg import eigh
from spin_phonon_vertices import compose

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/electronic/def2-svp_grid2'


def main():
    with np.load(OUT/'torsion_p0.0.npz') as z:
        u=z['X'].T@z['overlap']@z['coeff']
        components=np.array([u.T@a@u for a in z['components']])*27.211386245981
    total=components.shape[-1];nocc=142
    physical_path=OUT/'physical_spin.npz'
    physical=np.load(physical_path)['operators'] if physical_path.exists() else None
    records=[];spectra={}
    for width in [8,16,24,48,96,192,384,total]:
        start=max(0,min(nocc-width//2,total-width));end=start+width
        h=compose(components[:,start:end,start:end])
        low=2*(138-start);high=2*(146-start)-1
        energies,v=eigh(h,subset_by_index=(low,high),driver='evr')
        spectra[width]=energies
        # Retained central-eight weight is invariant to rotations of each
        # Kramers pair; sum over pair, rather than choosing a spin eigenvector.
        central=np.r_[np.arange(138-start,146-start),np.arange(138-start,146-start)+width]
        weights=np.sum(abs(v[central])**2,axis=0).reshape(8,2).mean(axis=1)
        for pair in range(8):
            a=v[:width,2*pair:2*pair+2];b=v[width:,2*pair:2*pair+2]
            projected=np.array([a.conj().T@b+b.conj().T@a,
                                -1j*a.conj().T@b+1j*b.conj().T@a,
                                a.conj().T@a-b.conj().T@b])
            gram=np.einsum('aij,bji->ab',projected,projected).real/2
            singular=np.sqrt(np.maximum(np.linalg.eigvalsh(gram),0))
            records.append(dict(orbitals=width,scalar_orbital=138+pair,
                energy_eV=float(energies[2*pair:2*pair+2].mean()),
                kramers_split_eV=float(energies[2*pair+1]-energies[2*pair]),
                central8_weight=float(weights[pair]),
                pseudospin_min=float(singular[0]),pseudospin_max=float(singular[-1]),
                representation_mixing_min=float((1-singular[-1])/2)))
            if physical is not None:
                indices=np.r_[np.arange(start,end),np.arange(start,end)+total]
                pair_v=v[:,2*pair:2*pair+2]
                ops=np.array([pair_v.conj().T@op[np.ix_(indices,indices)]@pair_v for op in physical])
                gram=np.einsum('aij,bji->ab',ops,ops).real/2
                sv=np.sqrt(np.maximum(np.linalg.eigvalsh(gram),0))
                records[-1].update(physical_spin_min=float(sv[0]),physical_spin_max=float(sv[-1]))
        print(width,flush=True)
    for row in records:
        pair=row['scalar_orbital']-138
        row['error_vs_full_eV']=row['energy_eV']-float(spectra[total][2*pair:2*pair+2].mean())
    with (OUT/'spectrum_convergence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    result={str(width): dict(max_energy_error_eV=max(abs(r['error_vs_full_eV']) for r in records if r['orbitals']==width),
                            max_kramers_split_eV=max(r['kramers_split_eV'] for r in records if r['orbitals']==width)) for width in spectra}
    result['scope']='Static screened-scalar plus nuclear one-electron X2C SOC Hamiltonian; same reference basis at all windows. Not convergence of electron-phonon vertices or basis set. Physical-spin columns, when present, use the explicit contracted nuclear X2C picture change, not a magnetic g tensor.'
    (OUT/'spectrum_convergence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
