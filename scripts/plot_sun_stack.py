"""Inspect generated stacked coordinates without inventing interchain bonds."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem
from sun_anharmonic_md import ROOT


def main():
    base=ROOT/'data/sun_material/stack'
    mol=Chem.SDMolSupplier(str(base/'stack_3.6.sdf'),removeHs=False)[0]
    x=np.array(mol.GetConformer().GetPositions())
    colors={1:'#bbbbbb',6:'#434343',7:'#2469aa',8:'#bb3434',16:'#b69220'}
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,dims,label in zip(axes,[(0,1),(0,2)],['Top view','Side view']):
        for b in mol.GetBonds():
            ids=[b.GetBeginAtomIdx(),b.GetEndAtomIdx()]
            ax.plot(x[ids,dims[0]],x[ids,dims[1]],color='#888888',linewidth=.7,zorder=1)
        for a in mol.GetAtoms():
            i=a.GetIdx();z=a.GetAtomicNum()
            ax.scatter(x[i,dims[0]],x[i,dims[1]],s=10 if z==1 else 26,c=colors[z],zorder=2)
        ax.set_aspect('equal',adjustable='datalim');ax.set(xlabel='x (angstrom)',ylabel=('y' if dims[1]==1 else 'z')+' (angstrom)',title=label)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Generated slipped stack: fixed 3.6 angstrom plane separation',fontsize=12)
    fig.savefig(base/'structure_check.png',dpi=180)


if __name__=='__main__':main()
