"""Separate repeat-localization sensitivity from static omitted-orbital mixing."""
import argparse
import csv
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from rdkit import Chem
from sun_intersite_transport import ROOT
HARTREE_EV=27.211386245981


def threshold_localize(coeff,energy,s,x,labels,nocc,window,threshold=.5):
    c=coeff[:,nocc-window:nocc];orth=x.T@s@c
    pop=orth[labels==1].T@orth[labels==1];values,u=eigh(pop)
    vectors=[];purity=[];ranks=[]
    for mask in [values<threshold,values>=threshold]:
        if not np.any(mask):raise ValueError('window does not resolve both repeats')
        basis=u[:,mask];_,r=eigh(basis.T@np.diag(energy[nocc-window:nocc])@basis)
        state=basis@r[:,-1];vectors.append(c@state);purity.append(float(state@pop@state));ranks.append(int(mask.sum()))
    return np.array(vectors).T,purity,ranks,float(np.min(abs(values-threshold)))


def main():
    from pyscf import gto,lib
    from sun_intersite import atom_sites,localize_frontier
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tag',default='equilibrium');p.add_argument('--sdf',default='data/sun_material/oligomer_modes/gfn2/2_internal/optimized.sdf');args=p.parse_args()
    lib.num_threads(1);out=ROOT/'data/sun_material/intersite'/args.tag
    z=np.load(out/'electronic.npz');meta=json.loads((out/'electronic.json').read_text())
    if hashlib.sha256((ROOT/args.sdf).read_bytes()).hexdigest()!=meta['geometry_sha256']:
        raise ValueError('geometry does not match electronic cache')
    sdf=Chem.SDMolSupplier(str(ROOT/args.sdf),removeHs=False)[0];x=sdf.GetConformer().GetPositions();sites=atom_sites(sdf)
    mol=gto.M(atom=[(a.GetSymbol(),x[a.GetIdx()]) for a in sdf.GetAtoms()],basis=meta['basis'],verbose=0)
    labels=np.empty(mol.nao_nr(),int)
    for i,(_,_,lo,hi) in enumerate(mol.aoslice_by_atom()):labels[lo:hi]=sites[i]
    nocc=meta['electrons']//2;rows=[];threshold_rows=[]
    for window in sorted(set([2,4,8,16,32,64,128,256,nocc-nocc%2])):
        if window>nocc:continue
        v,purity=localize_frontier(z['coeff'],z['energies'],z['overlap'],z['X'],labels,nocc,window)
        h=np.array([v.T@a@v for a in z['components']])*HARTREE_EV
        np.save(out/f'extended_components_window{window}.npy',h)
        row=dict(window=window,site0_population_on_repeat1=purity[0],site1_population_on_repeat1=purity[1],
            transfer_eV=float(h[0,0,1].real),soc_norm_eV=float(np.linalg.norm(h[1:,0,1])),
            site_offset_eV=float((h[0,1,1]-h[0,0,0]).real))
        rows.append(row)
        v,purity,ranks,gap=threshold_localize(z['coeff'],z['energies'],z['overlap'],z['X'],labels,nocc,window)
        h=np.array([v.T@a@v for a in z['components']])*HARTREE_EV
        np.save(out/f'threshold_components_window{window}.npy',h)
        threshold_rows.append(dict(window=window,rank0=ranks[0],rank1=ranks[1],population_threshold_gap=gap,
            site0_population_on_repeat1=purity[0],site1_population_on_repeat1=purity[1],transfer_eV=float(h[0,0,1].real),
            soc_norm_eV=float(np.linalg.norm(h[1:,0,1])),site_offset_eV=float((h[0,1,1]-h[0,0,0]).real)))
    with (out/'localization_convergence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    if nocc%2:
        v,purity,ranks,gap=threshold_localize(z['coeff'],z['energies'],z['overlap'],z['X'],labels,nocc,nocc)
        h=np.array([v.T@a@v for a in z['components']])*HARTREE_EV
        np.save(out/f'threshold_components_window{nocc}.npy',h)
        threshold_rows.append(dict(window=nocc,rank0=ranks[0],rank1=ranks[1],population_threshold_gap=gap,
            site0_population_on_repeat1=purity[0],site1_population_on_repeat1=purity[1],transfer_eV=float(h[0,0,1].real),
            soc_norm_eV=float(np.linalg.norm(h[1:,0,1])),site_offset_eV=float((h[0,1,1]-h[0,0,0]).real)))
    with (out/'threshold_localization.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=threshold_rows[0]);w.writeheader();w.writerows(threshold_rows)
    sensitivity=[]
    for cutoff in [.4,.45,.5,.55,.6]:
        v,purity,ranks,gap=threshold_localize(z['coeff'],z['energies'],z['overlap'],z['X'],labels,nocc,nocc,cutoff)
        h=np.array([v.T@a@v for a in z['components']])*HARTREE_EV
        sensitivity.append(dict(population_cutoff=cutoff,rank0=ranks[0],rank1=ranks[1],population_threshold_gap=gap,
                               transfer_eV=float(h[0,0,1].real),soc_norm_eV=float(np.linalg.norm(h[1:,0,1]))))
    with (out/'threshold_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sensitivity[0]);w.writeheader();w.writerows(sensitivity)
    print(json.dumps(dict(equal_rank=rows,population_threshold=threshold_rows),indent=2))


if __name__=='__main__':main()
