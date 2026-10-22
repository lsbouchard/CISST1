"""Report geometry integrity without assigning an experimental packing structure."""
import json
import numpy as np
from rdkit import Chem
from sun_intersite_transport import ROOT


def bonds(mol):
    return [(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),str(b.GetBondType())) for b in mol.GetBonds()]


def main():
    base=ROOT/'data/sun_material'
    md=base/'anharmonic/dimer_0.5fs_seed20261012'
    reference=Chem.SDMolSupplier(str(base/'oligomer_modes/gfn2/2_internal/optimized.sdf'),removeHs=False)[0]
    end=Chem.SDMolSupplier(str(md/'final.sdf'),removeHs=False)[0]
    if bonds(reference)!=bonds(end):raise RuntimeError('bond graph changed')
    if [a.GetAtomicNum() for a in reference.GetAtoms()]!=[a.GetAtomicNum() for a in end.GetAtoms()]:
        raise RuntimeError('atom order changed')
    trajectory=np.load(md/'trajectory.npz')
    xyz=trajectory['positions_angstrom']
    pairs=np.array([(i,j) for i,j,_ in bonds(reference)])
    length=np.linalg.norm(xyz[:,pairs[:,0]]-xyz[:,pairs[:,1]],axis=2)
    positions=reference.GetConformer().GetPositions()
    reference_length=np.linalg.norm(positions[pairs[:,0]]-positions[pairs[:,1]],axis=1)
    report=dict(atom_order_and_bond_graph_preserved=True,frames=int(len(xyz)),
                minimum_bond_length_A=float(length.min()),maximum_bond_length_A=float(length.max()),
                maximum_fractional_bond_change_from_optimized=float(np.max(abs(length/reference_length-1))),
                limitation='Coordinate checks, not bond-order dynamics or an experimental structural assignment.')
    stacks=[]
    for path in sorted((base/'stack').glob('stack_*.sdf')):
        mol=Chem.SDMolSupplier(str(path),removeHs=False)[0]
        fragments=Chem.GetMolFrags(mol)
        if len(fragments)!=2:raise RuntimeError('stack must contain two disconnected molecules')
        x=mol.GetConformer().GetPositions()
        left,right=map(np.array,fragments)
        heavy=np.array([a.GetAtomicNum()>1 for a in mol.GetAtoms()])
        distance=np.linalg.norm(x[left,None]-x[right],axis=2)
        hd=distance[heavy[left]][:,heavy[right]]
        stacks.append(dict(file=path.name,atoms=mol.GetNumAtoms(),fragments=2,
                           minimum_interchain_distance_A=float(distance.min()),
                           minimum_heavy_interchain_distance_A=float(hd.min())))
    report['stacks']=stacks
    (base/'anharmonic/structural_integrity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
