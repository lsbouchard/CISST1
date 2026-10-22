#!/usr/bin/env python3
"""Constructive relaxation-matched hopping control, not a microscopic CISS fit.

Each hop applies a random SU(2) rotation to physical spin. Scalar spatial rates
can be biased or contact-limited. All spin maps remain unital, so unpolarized
injection gives exactly zero outgoing polarization at every length. Two fitted
decay rates demonstrate why lifetimes alone do not determine spin selectivity.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from hahn_transport import SX,SY,SZ

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/transport_feasibility'


def matched_map(D_nm2_ps,step_nm,tau_transverse_ps,tau_longitudinal_ps):
    rate=2*D_nm2_ps/step_nm**2
    gx,gy,gz=1/tau_transverse_ps,1/tau_transverse_ps,1/tau_longitudinal_ps
    total=(gx+gy+gz)/2
    weights=1-np.array([gx,gy,gz])/total
    if min(weights)<0 or total/rate>2:
        raise ValueError('Rates cannot be realized by this random-unitary channel')
    angle=np.arccos(1-total/rate)
    operators=[]
    for w,sigma in zip(weights,[SX,SY,SZ]):
        for sign in [-1,1]:
            u=expm(-.5j*sign*angle*sigma)
            operators.append(np.sqrt(w/2)*u)
    channel=sum(np.kron(k.conj(),k) for k in operators)
    generator=rate*(channel-np.eye(4))
    return dict(hop_rate=rate,angle=angle,weights=weights,operators=operators,
                channel=channel,generator=generator)


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    rows=[]; curves=[]
    with (ROOT/'data/sun2024/supplement_table_III.csv').open() as stream:
        for item in csv.DictReader(stream):
            tt=float(item['ISHE_ps']); tl=1000*float(item['ICISS_ns'])
            # This D follows the published ICISS length/time relation. It is
            # not an independent prediction or a new fit of the Hanle curve.
            D=float(item['lambda_ICISS_nm'])**2/tl
            fitted=matched_map(D,.5,tt,tl)
            identity=np.eye(2).reshape(-1,order='F')
            unital=np.linalg.norm(fitted['channel']@identity-identity)
            for time in [0,tt,tl,3*tl]:
                for label,sigma,lifetime in [('transverse',SX,tt),('longitudinal',SZ,tl)]:
                    density=(np.eye(2)+sigma)/2
                    result=(expm(time*fitted['generator'])@density.reshape(-1,order='F')).reshape(2,2,order='F')
                    signal=np.trace(sigma@result).real
                    assert abs(signal-np.exp(-time/lifetime))<1e-11
                    curves.append(dict(sample=item['sample'],component=label,time_ps=time,
                                       normalized_spin=signal,target_exponential=np.exp(-time/lifetime)))
            rows.append(dict(sample=item['sample'],D_inferred_nm2_ps=D,hop_distance_nm=.5,
                             total_hop_rate_per_ps=fitted['hop_rate'],rotation_angle_rad=fitted['angle'],
                             weight_x=fitted['weights'][0],weight_y=fitted['weights'][1],weight_z=fitted['weights'][2],
                             transverse_fit_ps=tt,longitudinal_fit_ps=tl,
                             unital_error=unital,predicted_polarization_unpolarized_injection=0.,
                             status='constructive fitted control, not a forward Hanle fit or SCBA limit prediction'))
    for name,values in [('matched_hopping.csv',rows),('matched_hopping_dynamics.csv',curves)]:
        with (DATA/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(values)
    print('All four sample rate pairs reproduced by completely positive unital spin maps; spin output remains zero.')


if __name__=='__main__':
    main()
