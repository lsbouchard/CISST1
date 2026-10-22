#!/usr/bin/env python3
"""Charge constraints from published tables, retaining orientation ambiguities."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/charge'
KB=1.380649e-23
E=1.602176634e-19


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # Visual transcription of SI Table I, PDF p.8 (printed p.7). The prose
    # above the table reverses the density direction labels; both are retained.
    source=[('S-A',.096,.073,3.9e12,1.5e13),('S-B',.12,.14,2.7e12,6.2e12),
            ('R-C',.28,.25,3.2e12,7.7e12),('R-D',.60,.71,9.7e9,6.7e10)]
    rows=[]
    for name,mu_perp,mu_para,n_perp,n_para in source:
        for axis,mu,n,n_other in [('perp',mu_perp,n_perp,n_para),('para',mu_para,n_para,n_perp)]:
            D=mu*1e-4*KB*300/E
            rows.append(dict(sample=name,axis_under_table_headers=axis,mobility_cm2_Vs=mu,
                             density_table_cm3=n,density_prose_cm3=n_other,
                             D_Einstein_m2_s=D,D_Einstein_nm2_ps=D*1e6,
                             conductivity_table_S_m=n*1e6*E*mu*1e-4,
                             conductivity_prose_S_m=n_other*1e6*E*mu*1e-4))
    with (OUT/'charge_constraints.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    controls=[]
    # Isotropic random-SU(2) hopping control: Gamma=4*r*beta^2/3 and
    # D_parallel=r*a^2/2 for a symmetric one-dimensional nearest-neighbor walk.
    # beta is NOT automatically Yu's spin-admixture xi or a DFT matrix norm ratio.
    for mu in [.60,.71]:
        D=mu*1e-4*KB*300/E*1e6
        for a in [.36,.46,1.]:
            hop=2*D/a**2
            for tau in [70.,400.]:
                beta=np.sqrt(3/(4*hop*tau))
                controls.append(dict(mobility_cm2_Vs=mu,D_nm2_ps=D,assumed_hop_nm=a,
                                     total_hop_rate_per_ps=hop,target_integrated_time_ps=tau,
                                     required_random_rotation_beta=beta,
                                     predicted_polarization_of_unital_control=0.))
    with (OUT/'hopping_requirements.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(controls[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(controls)
    provenance=dict(doi='10.1038/s41563-024-01838-8',table='Supplementary Table I, printed p.7',
                    temperature_K=300,constants=dict(kB=KB,e=E),
                    notes=['Mobility is apparent FET mobility measured in plane, not cross-plane diffusion.',
                           'Density was inferred by the authors from sigma/(e*mu), so reconstructed sigma is not independent evidence.',
                           'Source Figure 4a workbook reverses mobility Para/Perp labels relative to Table I.',
                           'SI prose reverses density orientations relative to Table I. No silent correction made.',
                           'Einstein relation assumes nondegenerate local-equilibrium transport.',
                           'The random-unitary hopping calculation is a requirement/control, not a material prediction.'],
                    source_values=[dict(sample=s,mu_perp=m1,mu_para=m2,n_perp=n1,n_para=n2) for s,m1,m2,n1,n2 in source],
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(rows[-2:],indent=2))


if __name__=='__main__':
    main()
