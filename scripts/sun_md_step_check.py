"""Replay a saved production state at half the time step, without thermostat."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import numpy as np
from sun_anharmonic_md import ROOT,BOHR,EH_EV,ACCEL,KB


def main():
    base=ROOT/'data/sun_material/anharmonic/dimer_0.5fs_seed20261012'
    z=np.load(base/'trajectory.npz');x=z['positions_angstrom'][0].copy();v=z['velocities_angstrom_fs'][0].copy()
    m=z['masses_amu'];numbers=z['numbers'].tolist();dt=.25;steps=800
    worker=Path(__file__).with_name('sun_anharmonic_worker.py')
    process=subprocess.Popen([sys.executable,'-u',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def force(q):
        process.stdin.write(json.dumps(dict(numbers=numbers,positions=(q/BOHR).tolist()))+'\n');process.stdin.flush()
        line=process.stdout.readline()
        if not line:raise RuntimeError('worker stopped')
        r=json.loads(line);return r['energy']*EH_EV,-np.array(r['gradient'])*EH_EV/BOHR
    rows=[]
    try:
        e,f=force(x)
        for step in range(steps+1):
            if step%20==0:
                ke=.5*np.sum(m[:,None]*v*v)/ACCEL
                rows.append(dict(time_fs=step*dt,total_energy_eV=e+ke,temperature_K=2*ke/((x.size-6)*KB)))
            if step==steps:break
            v+=.5*dt*ACCEL*f/m[:,None];x+=dt*v;e,f=force(x);v+=.5*dt*ACCEL*f/m[:,None]
            if step%100==0:print('half-step replay',step,flush=True)
    finally:
        process.stdin.close();process.wait(timeout=60)
    with (base/'half_step.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (base/'trajectory.csv').open() as stream:
        old=[r for r in csv.DictReader(stream) if float(r['time_fs'])<=steps*dt]
    report=dict(duration_fs=steps*dt,coarse_dt_fs=.5,fine_dt_fs=dt,
                coarse_energy_span_eV=float(np.ptp([float(r['energy_eV']) for r in old])),
                fine_energy_span_eV=float(np.ptp([r['total_energy_eV'] for r in rows])),
                initial_cold_restart_energy_difference_eV=rows[0]['total_energy_eV']-float(old[0]['energy_eV']),
                fine_energy_drift_eV=rows[-1]['total_energy_eV']-rows[0]['total_energy_eV'],
                scope='Identical saved initial coordinates/velocities, NVE. Integration check, not a second equilibrated ensemble.')
    (base/'half_step_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
