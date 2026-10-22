"""Reproducible connectivity drawings; preserve the 3D calculation coordinates."""
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw,AllChem

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes'


def main():
    molecules=[]
    for n in [1,2,4]:
        mol=Chem.RemoveHs(Chem.SDMolSupplier(str(OUT/f'oligomer_{n}.sdf'),removeHs=False)[0])
        AllChem.Compute2DCoords(mol)
        molecules.append(mol)
    Draw.MolsToGridImage(molecules,molsPerRow=1,subImgSize=(1600,440),
        legends=['Generated capped repeat','Generated two-repeat oligomer','Generated four-repeat oligomer']).save(str(OUT/'connectivity_series.png'))


if __name__=='__main__':main()
