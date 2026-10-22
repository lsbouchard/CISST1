"""Classical MMFF thermalization followed by unthermostatted oligomer dynamics.

This is a model-validation trajectory, not a measured bath or electronic T1.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes'
ACCEL=4.184e-4  # (angstrom/fs)^2 per (kcal/mol) per atomic mass unit
R=1.380649e-23*6.02214076e23/4184


def remove_rigid_velocity(x,v,m):
    v=v-np.average(v,axis=0,weights=m)
    y=x-np.average(x,axis=0,weights=m)
    inertia=np.eye(3)*np.sum(m*np.sum(y*y,axis=1))-np.einsum('a,ai,aj->ij',m,y,y)
    angular=np.sum(m[:,None]*np.cross(y,v),axis=0)
    return v-np.cross(np.linalg.solve(inertia,angular),y)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=4)
    parser.add_argument('--duration-ps',type=float,default=20)
    parser.add_argument('--dt-fs',type=float,default=.25)
    args=parser.parse_args()
    n=args.repeats;dt=args.dt_fs
    if args.duration_ps<=0 or dt<=0:
        raise ValueError('positive duration and step required')
    mol=Chem.SDMolSupplier(str(OUT/f'oligomer_{n}.sdf'),removeHs=False)[0]
    ff=AllChem.MMFFGetMoleculeForceField(mol,AllChem.MMFFGetMoleculeProperties(mol))
    x=np.array(mol.GetConformer().GetPositions());x0=x.copy()
    m=np.array([a.GetMass() for a in mol.GetAtoms()]);dof=3*len(m)-6
    rng=np.random.default_rng(20261011)
    v=rng.normal(size=x.shape)*np.sqrt(ACCEL*R*300/m[:,None])
    v=remove_rigid_velocity(x,v,m)
    def force(coords):
        e=ff.CalcEnergy(tuple(coords.ravel()))
        return e,-np.array(ff.CalcGrad(tuple(coords.ravel()))).reshape(-1,3)
    e,f=force(x);thermal_steps=round(2000/dt);production_steps=round(args.duration_ps*1000/dt)
    decay=np.exp(-dt/100)  # 0.1 ps thermostat only during preparation
    noise=np.sqrt((1-decay**2)*ACCEL*R*300/m[:,None])
    rows=[];frames=[];energies=[]
    for step in range(thermal_steps+production_steps+1):
        if step>=thermal_steps and (step-thermal_steps)%20==0:
            ke=.5*np.sum(m[:,None]*v*v)/ACCEL
            y=x-np.average(x,axis=0,weights=m)
            rg=np.sqrt(np.sum(m*np.sum(y*y,axis=1))/m.sum())
            rows.append(dict(time_ps=(step-thermal_steps)*dt/1000,potential_kcal_mol=e,
                kinetic_kcal_mol=ke,total_kcal_mol=e+ke,temperature_K=2*ke/(dof*R),radius_gyration_angstrom=rg))
            frames.append(x.copy());energies.append(e+ke)
        if step==thermal_steps+production_steps:
            break
        v+=.5*dt*ACCEL*f/m[:,None]
        x+=.5*dt*v
        if step<thermal_steps:
            v=decay*v+noise*rng.normal(size=x.shape)
            v=remove_rigid_velocity(x,v,m)
        x+=.5*dt*v
        e,f=force(x)
        v+=.5*dt*ACCEL*f/m[:,None]
        if not np.isfinite(e) or abs(e)>1e7:
            raise RuntimeError('unstable integrator')
    tag=f'md_{n}_{dt:g}fs'
    with (OUT/(tag+'.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/(tag+'.npz'),positions_angstrom=np.array(frames),masses_amu=m,time_ps=[r['time_ps'] for r in rows])
    record=dict(repeats=n,dt_fs=dt,production_ps=args.duration_ps,thermalization_ps=2,
        preparation_thermostat_ps=.1,production_thermostat='none',
        mean_temperature_K=float(np.mean([r['temperature_K'] for r in rows])),
        energy_peak_to_peak_kcal_mol=float(np.ptp(energies)),
        energy_drift_kcal_mol=float(energies[-1]-energies[0]),
        radius_gyration_min_angstrom=min(r['radius_gyration_angstrom'] for r in rows),
        radius_gyration_max_angstrom=max(r['radius_gyration_angstrom'] for r in rows),
        scope='One classical MMFF94 isolated oligomer trajectory. No solvent, packing, electrons, calibrated damping, or inferred spin lifetime.')
    (OUT/(tag+'.json')).write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
