#!/usr/bin/env python3
"""Dimensional and conditional thermal-flight checks, not experimental fits."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from alignment_bounds import maximum,thermal_budget
from scan_transport_feasibility import HBAR_EV_PS,KB_EV_K

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/transport_feasibility'


def write(name,rows):
    with (DATA/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    rows=[]
    for target in [.1,.5,.6,.9]:
        budget=np.exp(brentq(lambda logc: maximum(np.exp(logc))[1]-target,-15,15))
        for time_ps in [25.,70.,100.,400.,900.]:
            turns=budget*KB_EV_K*300*time_ps/(np.pi*HBAR_EV_PS)
            rows.append(dict(target_P=target,hypothetical_matched_T1_ps=time_ps,required_C=budget,
                             active_turns=turns,axial_length_pitch3p4_nm=3.4*turns,
                             axial_length_pitch246_nm=246*turns,
                             assumptions='collective thermal flight, c=d=1, fixed matched T1, optimize speed; not finite-q bound'))
    write('thermal_required_lengths.csv',rows)
    rows=[]
    for pitch in [3.4,140.,246.]:
        for length in [10.,30.,100.,1000.]:
            for time in [25.,70.,100.,400.]:
                budget=thermal_budget(length/pitch,300.,time*1e-12)
                gap,maximum_P=maximum(budget)
                rows.append(dict(pitch_nm=pitch,length_nm=length,hypothetical_T1_ps=time,
                                 maximum_P=maximum_P,optimal_gap_over_2kT=gap))
    write('thermal_length_envelopes.csv',rows)
    rows=[]
    with (ROOT/'data/sun2024/supplement_table_III.csv').open() as stream:
        for row in csv.DictReader(stream):
            for protocol in ['ISHE','ICISS']:
                time=float(row['ISHE_ps']) if protocol=='ISHE' else 1000*float(row['ICISS_ns'])
                length=float(row['lambda_'+protocol+'_nm'])
                D=length**2/time
                rows.append(dict(sample=row['sample'],protocol=protocol,tau_fit_ps=time,
                                 lambda_nm=length,D_nm2_per_ps=D,
                                 absorbing_length_for_escape_time_nm=np.pi*length,
                                 mobility_implied_cm2_per_Vs=D*.01/(KB_EV_K*300),
                                 status='D=lambda^2/tau is inferred by the published fit, not independent measurement'))
    write('experimental_scales.csv',rows)
    rows=[]
    for n in [5,17,33,65]:
        for time in [25.,70.,100.,400.]:
            # E/t=1, k=pi/3, lead t_L=2t. Lowest-order escape of this mode.
            gamma_lead_per_g2=np.sqrt(16-1)/4
            boundary_sum=4*np.sin(np.pi/3)**2/(n+1)
            contact=np.sqrt(HBAR_EV_PS/(.1*time*gamma_lead_per_g2*boundary_sum))
            rows.append(dict(sites=n,desired_mode_escape_ps=time,t_eV=.1,contact_over_t=contact,
                             contact_meV=contact*100,
                             assumptions='weak-contact elastic mode at E/t=1; no intrinsic spin relaxation; not SCBA result'))
    write('contact_escape_estimates.csv',rows)
    print('Wrote conditional thermal, contact, and experimental-scale calculations.')


if __name__=='__main__':
    main()
