"""Diagonal hole-energy phonon couplings on the neutral GFN2 repeat minimum.

The scalar carrier energy is E_cation(R)-E_neutral(R). These are diagonal
Holstein-type couplings, not intersite hopping vertices or SOC couplings.
"""
from pathlib import Path
import subprocess
import sys
import json
import csv
import numpy as np
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes/gfn2/1'
HBAR=1.054571817e-34;KB=1.380649e-23;EV=1.602176634e-19
EH=4.3597447222060e-18;BOHR=.529177210544e-10;AMU=1.66053906660e-27


def main():
    mol=Chem.SDMolSupplier(str(OUT/'optimized.sdf'),removeHs=False)[0]
    numbers=[a.GetAtomicNum() for a in mol.GetAtoms()]
    coordinates=np.load(OUT/'optimized_bohr.npy')
    results=[]
    for charge in [0,1]:
        response=subprocess.run([sys.executable,str(Path(__file__).with_name('sun_charged_force_worker.py')),str(charge)],
            input=json.dumps(dict(numbers=numbers,positions=coordinates.tolist()))+'\n',text=True,capture_output=True,check=True)
        results.append(json.loads(response.stdout))
    derivative=(np.array(results[1]['gradient'])-np.array(results[0]['gradient'])).ravel()*EH/BOHR
    with np.load(OUT/'hessian_0.005.npz') as z:
        e=z['modes'];masses=z['masses_amu']*AMU;frequency=z['frequency_cm1']
    if np.any(frequency<=0):
        raise RuntimeError('stable normal modes required')
    omega=2*np.pi*2.99792458e10*frequency
    g=(e.T@(derivative/np.sqrt(np.repeat(masses,3))))*np.sqrt(HBAR/(2*omega))
    reorg=g*g/(HBAR*omega);huang_rhys=(g/(HBAR*omega))**2
    selected=sorted({0,int(np.argmax(abs(g))),int(np.argmax(reorg))})
    displacements=[];directions=[];step=.005
    for i in selected:
        direction=e[:,i]/np.sqrt(np.repeat(masses/AMU,3))
        direction/=np.linalg.norm(direction);directions.append(direction)
        displacements.extend([coordinates-step*direction.reshape(-1,3),coordinates+step*direction.reshape(-1,3)])
    energies=[]
    for charge in [0,1]:
        requests='\n'.join(json.dumps(dict(numbers=numbers,positions=x.tolist())) for x in displacements)+'\n'
        response=subprocess.run([sys.executable,str(Path(__file__).with_name('sun_charged_force_worker.py')),str(charge)],
            input=requests,text=True,capture_output=True,check=True)
        energies.append(np.array([json.loads(line)['energy'] for line in response.stdout.splitlines()]))
    hole_energy=energies[1]-energies[0];validation=[]
    for j,i in enumerate(selected):
        numerical=(hole_energy[2*j+1]-hole_energy[2*j])/(2*step)
        analytic=float(derivative@directions[j]*BOHR/EH)
        validation.append(dict(mode=i,gradient_Eh_bohr=analytic,finite_difference_Eh_bohr=float(numerical),
                               relative_error=float(abs(numerical-analytic)/max(abs(analytic),1e-12))))
    with (OUT/'hole_phonon_couplings.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['mode','frequency_cm-1','phonon_energy_eV','diagonal_hole_coupling_eV','huang_rhys','reorganization_eV'])
        writer.writerows((i,frequency[i],HBAR*omega[i]/EV,g[i]/EV,huang_rhys[i],reorg[i]/EV) for i in range(len(omega)))
    summary=dict(geometry='neutral single capped repeat GFN2 minimum',
        definition='epsilon_h(R)=E_cation(R)-E_neutral(R); g_nu=sqrt(hbar/(2 omega_nu))*sum_a e_a,nu dot grad_a(epsilon_h)/sqrt(M_a)',
        dimensions='198 diagonal scalar couplings in eV for H_ep=sum_nu g_nu n_h (b_nu+b_nu^dagger); real mass-weighted neutral modes.',
        one_surface_linear_reorganization_eV=float(reorg.sum()/EV),
        equal_curvature_four_point_reorganization_eV=float(2*reorg.sum()/EV),
        reorganization_fraction_phonon_energy_above_kBT_300K=float(reorg[HBAR*omega>KB*300].sum()/reorg.sum()),
        largest_absolute_coupling_eV=float(max(abs(g))/EV),
        energy_derivative_validation=validation,
        limitations='GFN2 semiempirical isolated repeat, charge-state force difference on neutral modes. No off-diagonal transfer, SOC modulation, bath damping, film disorder, or spin relaxation rate.',
        force_inputs=results)
    (OUT/'hole_phonon_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='force_inputs'},indent=2))


if __name__=='__main__':
    main()
