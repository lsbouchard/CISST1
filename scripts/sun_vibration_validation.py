"""Carbonyl bond-stretch projection; not a calculated Raman intensity."""
from pathlib import Path
import csv
import json
import numpy as np
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes'


def main():
    summaries=[];rows=[]
    for n in [1,2,4]:
        mol=Chem.SDMolSupplier(str(OUT/f'oligomer_{n}.sdf'),removeHs=False)[0]
        with np.load(OUT/f'modes_{n}.npz') as z:
            x=z['coordinates_angstrom'];freq=z['frequency_cm1']
            modes=z['modes'].reshape(len(x),3,-1)/np.sqrt(z['masses_amu'])[:,None,None]
        bonds=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in mol.GetBonds()
               if b.GetBondTypeAsDouble()==2 and sorted([b.GetBeginAtom().GetAtomicNum(),b.GetEndAtom().GetAtomicNum()])==[6,8]]
        assert len(bonds)==2*n
        weights=np.zeros(len(freq))
        for i,j in bonds:
            direction=(x[i]-x[j])/np.linalg.norm(x[i]-x[j])
            weights+=(direction@(modes[i]-modes[j]))**2
        weights/=weights.sum()
        selected=np.argsort(weights)[-2*n:]
        summaries.append(dict(repeats=n,carbonyl_dominant_mode_min_cm1=float(min(freq[selected])),
            carbonyl_dominant_mode_max_cm1=float(max(freq[selected])),
            total_stretch_weight_in_selected_modes=float(weights[selected].sum())))
        rows.extend(dict(repeats=n,mode=i,frequency_cm1=f,carbonyl_stretch_weight=w) for i,(f,w) in enumerate(zip(freq,weights)))
    with (OUT/'carbonyl_projection.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    result=dict(models=summaries,
        experimental_reference=dict(doi='10.1021/acs.langmuir.2c00570',
            url='https://schroeder.scs.illinois.edu/wp-content/uploads/2022/06/acs.langmuir.2c00570.pdf',
            observable='Raman C=O stretching band in PII-2T films, not the Sun spin device',
            thick_film_value_cm1=1695.6,monolayer_SiO2_cm1=1697.5,monolayer_graphene_cm1=1701.0),
        conclusion='The force field has not passed quantitative vibrational validation. Bond-stretch projection weights are not Raman intensities; do not rescale all modes to fit this band.')
    (OUT/'carbonyl_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
