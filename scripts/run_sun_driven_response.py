"""Matched DC inverse response and contacted spin susceptibility of the same model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from run_sun_driven import make_bath
from sun_driven_scba import solve,dc_response,spin_response
from sun_intersite_transport import ROOT,HBAR,KB


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',choices=['equilibrium','stack3p6'],required=True)
    p.add_argument('--orbitals',type=int,default=8);p.add_argument('--spacing',type=float,default=.002)
    p.add_argument('--gamma',type=float,default=.03);p.add_argument('--mu',type=float,default=.1)
    p.add_argument('--tail',type=float,default=1.);p.add_argument('--feedback',action='store_true')
    p.add_argument('--retarded-form',choices=['hilbert','explicit'],default='explicit')
    p.add_argument('--label',required=True);args=p.parse_args();started=time.monotonic()
    directory=ROOT/'data/sun_material/driven'/args.tag;inp=directory/f'operators_{args.orbitals}.npz';z=np.load(inp)
    h,q,spin=z['h'],z['q'],z['spin'];eigen=np.linalg.eigvalsh(h)
    energy=np.arange(np.floor((eigen.min()-args.tail)/args.spacing),np.ceil((eigen.max()+args.tail)/args.spacing)+1)*args.spacing
    bath,bmeta=make_bath(args.spacing);bath.retarded_form=args.retarded_form;mu=(args.mu,args.mu)
    out=directory/args.label;out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(Path(__file__),out/'runner_source.py');shutil.copy2(Path(__file__).with_name('sun_driven_scba.py'),out/'solver_source.py')
    summary=dict(arguments=vars(args),bath=bmeta,operator_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
                 solver_sha256=hashlib.sha256(Path(__file__).with_name('sun_driven_scba.py').read_bytes()).hexdigest())
    try:
        equilibrium=solve(h,q,bath,energy,gamma=args.gamma,mu=mu,tolerance=1e-12)
        charge=dc_response(equilibrium,h,q,bath,args.gamma,mu,feedback=args.feedback,tolerance=1e-12)
        common=dc_response(equilibrium,h,q,bath,args.gamma,mu,charge_direction=(1,1),feedback=args.feedback,tolerance=1e-12)
        inverse=[]
        for axis in range(3):
            response=dc_response(equilibrium,h,q,bath,args.gamma,mu,charge_direction=(0,0),spin_direction=(1,0),
                                 axis=axis,feedback=args.feedback,tolerance=1e-12)
            gc=charge['current_per_ps_eV'][0];gs=response['current_per_ps_eV'][0]
            voltage=-gs/gc
            inverse.append(dict(axis=axis,charge_response_per_ps_eV=gs,
                direct_left_spin_response_per_ps_eV=charge['spin_current_per_ps_eV'][0][axis],
                onsager_residual_per_ps_eV=2*gs+charge['spin_current_per_ps_eV'][0][axis],
                open_circuit_electrochemical_voltage_per_spin_splitting=voltage,
                spin_input_at_open_circuit_per_ps_eV=response['spin_current_per_ps_eV'][0][axis]+voltage*charge['spin_current_per_ps_eV'][0][axis],
                charge_balance_per_ps_eV=sum(response['current_per_ps_eV']),iterations=response['iterations'],
                vertex_residual=response['residual'],occupation_residual=response['occupation_residual']))
        ac=[]
        for omega in [0.,args.spacing,2*args.spacing,4*args.spacing]:
            record=spin_response(equilibrium,h,q,spin[2],bath,args.gamma,mu,omega,tolerance=1e-11)
            pcharge=record.pop('phonon_charge_response');record['phonon_charge_response_abs']=abs(pcharge)
            record['phase_time_ps']=HBAR*record['susceptibility_imag_per_eV']/(omega*record['susceptibility_real_per_eV']) if omega else None
            ac.append(record)
        with (out/'spin_response.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=ac[0]);w.writeheader();w.writerows(ac)
        with (out/'inverse_response.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=inverse[0]);w.writeheader();w.writerows(inverse)
        with (ROOT/'data/sun_material/intersite'/args.tag/'transfer.csv').open() as f:
            length=float(next(csv.DictReader(f))['repeat_center_distance_nm'])
        compressibility=float(np.trace(common['density']).real)
        ratio=charge['current_per_ps_eV'][0]/compressibility
        summary.update(status='converged',equilibrium=equilibrium['report'],inverse=inverse,spin_response=ac,
            particle_conductance_per_ps_eV=charge['current_per_ps_eV'][0],
            conductance_S=charge['current_per_ps_eV'][0]*1.602176634e-7,
            compressibility_per_eV=compressibility,conductance_over_compressibility_per_ps=ratio,
            pair_center_distance_nm=length,
            formal_diffusion_if_uniform_diffusive_wire_nm2_ps=length**2*ratio,
            formal_mobility_if_uniform_diffusive_wire_cm2_Vs=length**2*ratio/(100*KB*300),
            mobility_is_material_prediction=False,inverse_voltage_is_Sun_prediction=False,
            limitations='DC differentiates the same Fock functional and, when requested, the kinetic phonon occupations. AC is vertex-consistent but phonon occupations are held fixed during the probe. The phase time is a contacted-device response, not intrinsic T1. G/C converted using the pair separation assumes a uniform diffusive wire; a single molecular pair does not establish that assumption. Inverse voltage is normalized to a lead spin chemical-potential splitting, not an experimentally determined spin-pumping source.')
    except Exception as error:
        summary.update(status='failed',error=str(error));raise
    finally:
        summary['elapsed_s']=time.monotonic()-started
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
