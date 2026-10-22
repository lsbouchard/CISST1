#!/usr/bin/env python3
"""Generate a capped PII-2T repeat model, not an experimental film structure."""
from pathlib import Path
import hashlib
import json
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdMolDescriptors, rdMolTransforms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/sun_material/fragment'
# Isoindigo 6-bithiophene backbone; H terminal caps; both N-sidechains shortened
# to butyl as in the 2022 assembly-model truncation. This is one capped repeat.
SMILES = r'CCCCN1C(=O)/C(=C2/C(=O)N(CCCC)c3cc(-c4ccc(-c5cccs5)s4)ccc32)c2ccccc21'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mol = Chem.MolFromSmiles(SMILES)
    if mol is None:
        raise ValueError('invalid structure')
    drawing = Chem.Mol(mol)
    AllChem.Compute2DCoords(drawing)
    Draw.MolToFile(drawing, str(OUT/'connectivity.png'), size=(1100, 650))
    mol = Chem.AddHs(mol)
    settings = AllChem.ETKDGv3()
    settings.randomSeed = 20261010
    if AllChem.EmbedMolecule(mol, settings) != 0:
        raise RuntimeError('embedding failed')
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise RuntimeError('MMFF parameters missing')
    status = AllChem.MMFFOptimizeMolecule(mol, maxIters=3000)
    if status != 0:
        raise RuntimeError('MMFF optimization did not converge')
    # Locate the phenyl-thiophene bond by ring sizes, not a fragile atom number.
    rings = mol.GetRingInfo().AtomRings()
    six = set(a for r in rings if len(r)==6 for a in r)
    sulfur_five = set(a for r in rings if len(r)==5 and any(mol.GetAtomWithIdx(i).GetSymbol()=='S' for i in r) for a in r)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
             if not b.IsInRing() and {b.GetBeginAtomIdx(),b.GetEndAtomIdx()} & six
             and {b.GetBeginAtomIdx(),b.GetEndAtomIdx()} & sulfur_five]
    if len(bonds) != 1:
        raise RuntimeError(f'unexpected torsion bonds {bonds}')
    j,k=bonds[0]
    if j not in six:
        j,k=k,j
    i=min(a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors() if a.GetIdx()!=k and a.GetIdx() in six)
    l=min(a.GetIdx() for a in mol.GetAtomWithIdx(k).GetNeighbors() if a.GetIdx()!=j and a.GetIdx() in sulfur_five)
    torsion=(i,j,k,l)
    initial=rdMolTransforms.GetDihedralDeg(mol.GetConformer(),*torsion)
    # The chosen +30 degree conformer is a model point, not a DFT stationary point.
    rdMolTransforms.SetDihedralDeg(mol.GetConformer(),*torsion,30.)
    with Chem.SDWriter(str(OUT/'reference.sdf')) as writer:
        writer.write(mol)
    for degrees in [-1.,-.5,0.,.5,1.]:
        displaced=Chem.Mol(mol)
        rdMolTransforms.SetDihedralDeg(displaced.GetConformer(),*torsion,30.+degrees)
        name=f'torsion_{degrees:+.1f}'.replace('+','p').replace('-','m')
        Chem.MolToXYZFile(displaced,str(OUT/(name+'.xyz')))
    metadata=dict(status='generated isolated capped-repeat conformer, not an experimental assembly',
                  smiles=SMILES,canonical_smiles=Chem.MolToSmiles(Chem.RemoveHs(mol)),
                  formula=rdMolDescriptors.CalcMolFormula(mol),atoms=mol.GetNumAtoms(),
                  sidechain='C4H9 replaces the experimental CH2CH2CH2CH(C10H21)2',
                  end_groups='hydrogen caps at polymer linking sites',
                  torsion_atom_indices_zero_based=torsion,reference_torsion_deg=30.,
                  relaxed_MMFF_torsion_deg=initial,embedding_seed=20261010,
                  source_chemistry='Sun et al. 2024, Fig. 1b, DOI 10.1038/s41563-024-01838-8',
                  truncation_precedent='Park et al. 2022, DOI 10.1038/s41467-022-30420-6',
                  limitations=['No packing, disorder, solvent, full sidechains, normal modes or measured coordinates.',
                               'The torsional derivative is not a quantized normal-mode coupling.'],
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':
    main()
