#!/usr/bin/env python3
"""Room-temperature channel stress tests; ranges are not material-fitted inputs."""
from pathlib import Path
from dataclasses import asdict
import argparse
import csv
import hashlib
import json
import signal
import time
import numpy as np
from feasibility_transport import continuum_bath,fft_backend,observables
from momentum_transport import solve_momentum,spin_response
from junction_transport import Junction,energy_grid

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/transport_feasibility'
HBAR_EV_PS=1.054571817e-34/1.602176634e-19*1e12
KB_EV_K=1.380649e-23/1.602176634e-19


def case(label, family='compact', sites=17, noise=.05, soc=.05, contact=.7,
         hopping_eV=.1, sound_m_s=2000., bias_eV=.08, spacing=.01, response=True, mu_center=1.):
    return dict(label=label,family=family,sites=sites,noise=noise,soc=soc,contact=contact,
                hopping_eV=hopping_eV,sound_m_s=sound_m_s,bias_eV=bias_eV,
                spacing=spacing,response=response,mu_center=mu_center)


def configurations():
    rows=[]
    for family in ['compact','polymer_geometry']:
        for n in [5,9]:
            for noise in [.01,.05,.15]:
                rows.append(case(f'{family}_N{n}_noise{noise}',family,n,noise))
        for n in [17,33]:
            rows.append(case(f'{family}_N{n}_long',family,n,.05,contact=1.4,response=False))
        for contact in [.3,1.4]:
            rows.append(case(f'{family}_contact{contact}',family,sites=9,contact=contact))
        for soc in [.01,.2]:
            rows.append(case(f'{family}_soc{soc}',family,sites=9,soc=soc))
        rows.append(case(f'{family}_stress',family,sites=9,noise=.3,soc=.2,contact=1.4))
    for hopping in [.05,.2]:
        rows.append(case(f'bandwidth_{hopping}',sites=9,hopping_eV=hopping))
    for speed in [1000.,5000.]:
        rows.append(case(f'sound_{speed}',sites=9,sound_m_s=speed))
    rows.append(case('lower_bias',sites=9,bias_eV=.01))
    for mu in [-1.,-2.,-4.]:
        rows.append(case(f'dilute_{mu}',sites=9,mu_center=mu))
    return rows


def run(c):
    t=c['hopping_eV']
    if c['family']=='compact':
        axial_step_nm=.4
        pitch_nm=3.2
        radius_nm=.7*pitch_nm/(2*np.pi)
    else:
        axial_step_nm=.5
        pitch_nm=246.
        radius_nm=41.
    b=pitch_nm/(2*np.pi)
    step=axial_step_nm/b
    ratio=radius_nm/b
    length=(c['sites']-1)*axial_step_nm
    sound=HBAR_EV_PS*c['sound_m_s']*1e-3/b/t
    debye=HBAR_EV_PS*c['sound_m_s']*1e-3*np.pi/axial_step_nm/t
    cutoff=debye/6
    temperature=300*KB_EV_K/t
    bath=continuum_bath(c['spacing'],cutoff,temperature,sound,(c['sites']-1)*step)
    variance=np.dot(bath.weights,2*bath.occupations+1)
    factor=step*np.sqrt(np.cos(step/2)**2+ratio**2)/2
    model=Junction(sites=c['sites'],step=step,pitch_ratio=ratio,zeta=c['soc']/factor,
                   eta=c['noise']/(factor*np.sqrt(variance)),
                   contact_left=c['contact'],contact_right=c['contact'])
    potentials=(c['mu_center']+c['bias_eV']/t/2,c['mu_center']-c['bias_eV']/t/2)
    start=time.monotonic()
    with fft_backend():
        s=solve_momentum(model,bath,energy_grid(-4,8,c['spacing']),sound,potentials,
                         tolerance=3e-9,max_iterations=120,mixing=.5)
    result={**c,**observables(s), 'axial_length_nm':length,'pitch_nm':pitch_nm,'radius_nm':radius_nm,
            'temperature_K':300.,'bath_cutoff_meV':cutoff*t*1e3,'bath_max_meV':debye*t*1e3,
            'soc_hopping_meV':c['soc']*t*1e3,'noise_hopping_rms_meV':c['noise']*t*1e3,
            'zeta':model.zeta,'eta':model.eta,'phonon_nodes':len(bath.energies)}
    if c['response']:
        print(f"Steady solve completed for {c['label']}; solving matched response",flush=True)
        dc=spin_response(s,0,tolerance=3e-8,max_iterations=400,mixing=.5)
        low=[spin_response(s,c['spacing']*i,tolerance=3e-8,max_iterations=400,mixing=.5) for i in [1,2,3]]
        values=[r['susceptibility'].imag/r['omega'] for r in low]
        slopes=[np.polynomial.polynomial.polyfit([r['omega']**2 for r in low[:n]],values[:n],n-1)[0] for n in [2,3]]
        times=np.asarray(slopes)/dc['susceptibility'].real
        result.update(chi_dc=dc['susceptibility'].real,tau_dimensionless=float(times[1]),
                      tau_ps=float(times[1]*HBAR_EV_PS/t),
                      slope_extrapolation_relative=float(abs(times[1]-times[0])/max(abs(times[1]),1e-15)),
                      response_continuity=max(r['continuity_norm'] for r in [dc,*low]))
    result['elapsed_s']=time.monotonic()-start
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label')
    parser.add_argument('--spacing',type=float)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--no-response',action='store_true')
    parser.add_argument('--case-timeout',type=int,default=240)
    parser.add_argument('--max-sites',type=int)
    args=parser.parse_args()
    DATA.mkdir(parents=True,exist_ok=True)
    fingerprint={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
                 for name in ['feasibility_transport.py','scan_transport_feasibility.py','momentum_transport.py','junction_transport.py']}
    cases=configurations()
    if args.max_sites:
        cases=[c for c in cases if c['sites']<=args.max_sites]
    if args.label:
        cases=[c for c in cases if c['label']==args.label]
        if not cases:
            raise ValueError('unknown label')
    if args.spacing:
        cases=[dict(c,spacing=args.spacing,label=c['label']+f'_dE{args.spacing}',response=True) for c in cases]
    if args.no_response:
        cases=[dict(c,response=False,label=c['label']+'_dc') for c in cases]
    for c in cases:
        path=DATA/(c['label']+'.json')
        if args.resume and path.exists():
            previous=json.loads(path.read_text())
            if previous.get('source_hashes')==fingerprint and previous.get('inputs')==c and previous.get('status')=='success':
                continue
        try:
            def timed_out(signum,frame):
                raise TimeoutError('case exceeded configured wall-time limit; no numerical result accepted')
            signal.signal(signal.SIGALRM,timed_out)
            signal.alarm(args.case_timeout)
            result=dict(status='success',inputs=c,result=run(c),source_hashes=fingerprint)
        except (RuntimeError,ValueError,np.linalg.LinAlgError,TimeoutError) as error:
            result=dict(status='failed',inputs=c,error=str(error),source_hashes=fingerprint)
        finally:
            signal.alarm(0)
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result.get('result',result)),flush=True)
    records=[json.loads(path.read_text()) for path in sorted(DATA.glob('*.json'))]
    rows=[r['result'] for r in records if r.get('status')=='success']
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (DATA/'scan.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


if __name__=='__main__':
    main()
