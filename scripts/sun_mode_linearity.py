"""Test harmonic and linear carrier coupling at actual thermal displacements."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import numpy as np
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes/gfn2/1'
HBAR=1.054571817e-34;KB=1.380649e-23;EH=4.3597447222060e-18;EV=1.602176634e-19;BOHR=.529177210544e-10


def main():
    mol=Chem.SDMolSupplier(str(OUT/'optimized.sdf'),removeHs=False)[0]
    numbers=[a.GetAtomicNum() for a in mol.GetAtoms()];x=np.load(OUT/'optimized_bohr.npy')
    with np.load(OUT/'hessian_0.005.npz') as z:
        freq=z['frequency_cm1'];e=z['modes'];m=z['masses_amu']*1.66053906660e-27
    with (OUT/'hole_phonon_couplings.csv').open() as f:
        couplings=list(csv.DictReader(f))
    indices=sorted({0,1,2,int(np.argmax([abs(float(r['diagonal_hole_coupling_eV'])) for r in couplings]))})
    coordinates=[x];labels=[]
    for i in indices:
        omega=2*np.pi*2.99792458e10*freq[i]
        qstd=np.sqrt(HBAR/(2*omega)/np.tanh(HBAR*omega/(2*KB*300)))
        displacement=(e[:,i]/np.sqrt(np.repeat(m,3))*qstd/BOHR).reshape(-1,3)
        harmonic=.5*omega**2*qstd**2/EV
        gradient=json.loads((OUT/'hole_phonon_summary.json').read_text())['force_inputs']
        slope=np.sum((np.array(gradient[1]['gradient'])-np.array(gradient[0]['gradient']))*displacement)*EH/EV
        for scale in [-1.,-.5,-.25,.25,.5,1.]:
            coordinates.append(x+scale*displacement)
            labels.append(dict(mode=i,frequency_cm1=freq[i],thermal_sigma_multiple=scale,
                harmonic_neutral_energy_eV=harmonic*scale**2,linear_hole_energy_change_eV=slope*scale,
                largest_atom_displacement_angstrom=float(np.max(np.linalg.norm(scale*displacement,axis=1))*BOHR/1e-10)))
    energies=[]
    for charge in [0,1]:
        request='\n'.join(json.dumps(dict(numbers=numbers,positions=coords.tolist())) for coords in coordinates)+'\n'
        process=subprocess.run([sys.executable,str(Path(__file__).with_name('sun_charged_force_worker.py')),str(charge)],
            input=request,text=True,capture_output=True,check=True)
        energies.append(np.array([json.loads(line)['energy'] for line in process.stdout.splitlines()])*EH/EV)
    for j,r in enumerate(labels,1):
        r['actual_neutral_energy_change_eV']=float(energies[0][j]-energies[0][0])
        r['actual_hole_energy_change_eV']=float(energies[1][j]-energies[0][j]-energies[1][0]+energies[0][0])
        r['neutral_relative_harmonic_error']=(r['actual_neutral_energy_change_eV']-r['harmonic_neutral_energy_eV'])/r['harmonic_neutral_energy_eV']
    with (OUT/'thermal_linearity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=labels[0]);writer.writeheader();writer.writerows(labels)
    summary=dict(scope='Single-mode displacements along straight Cartesian normal coordinates; no relaxation of other coordinates. Deviations test the local harmonic expansion, not a full anharmonic free energy.',
        full_sigma_results=[r for r in labels if abs(r['thermal_sigma_multiple'])==1])
    (OUT/'thermal_linearity_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
