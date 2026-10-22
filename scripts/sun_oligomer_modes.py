"""Generated PII-2T oligomers and MMFF94 molecular vibrations, not film phonons."""
from pathlib import Path
import json
import csv
import numpy as np
from scipy.linalg import null_space, eigh
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/sun_material/oligomer_modes'
UNIT = r'CCCCN1C(=O)/C(=C2/C(=O)N(CCCC)c3cc(-c4ccc(-c5ccc([*:2])s5)s4)ccc32)c2cc([*:1])ccc21'
AMU = 1.66053906660e-27
HESSIAN_SI = 4184/6.02214076e23/1e-20


def oligomer(n):
    if n < 1:
        raise ValueError('positive repeat count required')
    unit = Chem.MolFromSmiles(UNIT)
    mol = Chem.Mol(unit)
    for _ in range(n-1):
        mol = Chem.CombineMols(mol, unit)
    rw = Chem.RWMol(mol)
    size = unit.GetNumAtoms()
    ends = {a.GetAtomMapNum(): a.GetIdx() for a in unit.GetAtoms() if a.GetAtomicNum()==0}
    neighbors = {k: unit.GetAtomWithIdx(v).GetNeighbors()[0].GetIdx() for k,v in ends.items()}
    for i in range(n-1):
        rw.AddBond(i*size+neighbors[2], (i+1)*size+neighbors[1], Chem.BondType.SINGLE)
    for i in sorted([i*size+j for i in range(n) for j in ends.values()], reverse=True):
        rw.RemoveAtom(i)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.AddHs(mol)


def vibrational_basis(x, masses):
    x = x-np.average(x, axis=0, weights=masses)
    vectors = []
    for axis in np.eye(3):
        vectors.append((np.ones_like(x)*axis*np.sqrt(masses[:,None])).ravel())
        vectors.append((np.cross(axis,x)*np.sqrt(masses[:,None])).ravel())
    rigid = np.array(vectors).T
    return null_space(rigid.T), rigid


def hessian(ff, x, step):
    flat = x.ravel()
    h = np.empty((len(flat),len(flat)))
    for i in range(len(flat)):
        shift = np.zeros_like(flat); shift[i] = step
        # RDKit caches pair distances. Refresh them at each displaced geometry
        # before asking for its gradient.
        plus=tuple(flat+shift);minus=tuple(flat-shift)
        ff.CalcEnergy(plus);gp=np.array(ff.CalcGrad(plus))
        ff.CalcEnergy(minus);gm=np.array(ff.CalcGrad(minus))
        h[:,i] = (gp-gm)/(2*step)
    return (h+h.T)/2


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for n in [1,2,4]:
        mol=oligomer(n)
        settings=AllChem.ETKDGv3();settings.randomSeed=20261011
        settings.useRandomCoords=True
        if AllChem.EmbedMolecule(mol,settings)!=0:
            raise RuntimeError('embedding failed')
        props=AllChem.MMFFGetMoleculeProperties(mol)
        if props is None:
            raise RuntimeError('missing MMFF parameters')
        ff=AllChem.MMFFGetMoleculeForceField(mol,props)
        status=ff.Minimize(maxIts=20000,forceTol=1e-7,energyTol=1e-10)
        x=np.array(mol.GetConformer().GetPositions())
        masses=np.array([a.GetMass() for a in mol.GetAtoms()])
        basis,rigid=vibrational_basis(x,masses)
        values=[]
        for step in [.001,.0005]:
            h=hessian(ff,x,step)
            mw=h/np.sqrt(np.repeat(masses,3)[:,None]*np.repeat(masses,3)[None,:])
            eigenvalues,modes=eigh(basis.T@mw@basis)
            frequencies=np.sign(eigenvalues)*np.sqrt(abs(eigenvalues)*HESSIAN_SI/AMU)/(2*np.pi*2.99792458e10)
            values.append(frequencies)
        Chem.MolToXYZFile(mol,str(OUT/f'oligomer_{n}.xyz'))
        with Chem.SDWriter(str(OUT/f'oligomer_{n}.sdf')) as writer:
            writer.write(mol)
        with (OUT/f'modes_{n}.csv').open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['mode','frequency_cm-1','step_change_cm-1','period_ps'])
            for i,(f,old) in enumerate(zip(values[1],values[0])):
                writer.writerow([i,f,f-old,1/(.0299792458*f) if f>0 else ''])
        np.savez_compressed(OUT/f'modes_{n}.npz',modes=basis@modes,masses_amu=masses,coordinates_angstrom=x,frequency_cm1=values[1])
        ff.CalcEnergy(tuple(x.ravel()))
        record=dict(repeats=n,atoms=len(masses),optimization_status=status,
                    gradient_max_kcal_mol_angstrom=float(np.max(np.abs(ff.CalcGrad(tuple(x.ravel()))))),
                    imaginary_modes=int(np.sum(values[1]<0)),lowest_cm1=float(values[1][0]),
                    max_step_change_cm1=float(np.max(abs(values[1]-values[0]))),
                    vibrational_modes=len(values[1]),smiles=Chem.MolToSmiles(Chem.RemoveHs(mol)))
        summaries.append(record); print(json.dumps(record),flush=True)
    (OUT/'summary.json').write_text(json.dumps(dict(models=summaries,
        source='Backbone: Sun 2024 doi:10.1038/s41563-024-01838-8; butyl truncation precedent: Park 2022 doi:10.1038/s41467-022-30420-6.',
        scope='Generated hydrogen-capped, butyl-substituted oligomers. MMFF94 exploratory Hessians, not GAFF or DFT and not measured film structures.',
        limitations=['One local conformer per length; no conformational ensemble.', 'No packing, solvent, full sidechains, charge or electronic back reaction.', 'Harmonic isolated-molecule spectra supply neither damping nor irreversible T1.', 'Old electronic derivatives at 30 degrees cannot be combined with these different equilibrium geometries.']),indent=2)+'\n')


if __name__=='__main__':
    main()
