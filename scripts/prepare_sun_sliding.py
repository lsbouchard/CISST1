"""Define two independent rigid interchain displacements in the saved stack frame."""
import json
from rdkit import Chem
from sun_intersite_transport import ROOT


def main():
    source=ROOT/'data/sun_material/stack/stack_3.6.sdf'
    original=Chem.SDMolSupplier(str(source),removeHs=False)[0]
    fragments=Chem.GetMolFrags(original)
    if len(fragments)!=2:raise ValueError('two disconnected fragments required')
    out=ROOT/'data/sun_material/driven/sliding';out.mkdir(parents=True,exist_ok=True)
    records=[]
    for axis in [0,1]:
        for sign in [-1,1]:
            label=f"slide_{'xy'[axis]}_{'minus' if sign<0 else 'plus'}"
            mol=Chem.Mol(original);x=mol.GetConformer().GetPositions()
            x[list(fragments[1]),axis]+=sign*.02
            for i,r in enumerate(x):mol.GetConformer().SetAtomPosition(i,r)
            with Chem.SDWriter(str(out/f'{label}.sdf')) as w:w.write(mol)
            records.append(dict(label=label,axis=axis,displacement_angstrom=sign*.02))
    (out/'coordinates.json').write_text(json.dumps(dict(records=records,
        definition='Translate every atom of fragment 1 along x or y of the stored stack frame; fragment 0 and the 3.6 A plane spacing are fixed.',
        limitation='Derivatives at the previously generated stack, not optimized film coordinates or a normal-mode assignment.'),indent=2)+'\n')


if __name__=='__main__':main()
