"""Conditional second-order hopping kernel from the calculated quantum modes.

Identical independent sites, equal relaxed hole energies, no external bath.
The numerical integral is a finite-time kernel, not a measured mobility.
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.integrate import cumulative_simpson
from sun_quantum_bath import correlation,HBAR,EV,KB

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes/gfn2/1'
HBAR_EV_PS=HBAR/EV*1e12


def main():
    with (OUT/'hole_phonon_couplings.csv').open() as stream:
        modes=list(csv.DictReader(stream))
    omega=np.array([float(r['phonon_energy_eV'])*EV/HBAR for r in modes])
    hr=np.array([float(r['huang_rhys']) for r in modes])
    times_to_report=[.01,.1,.5,1.,5.,20.];rows=[];last=[]
    for dt in [.0005,.00025]:
        time=np.arange(round(20/dt)+1)*dt
        c=correlation(time*1e-12,omega,hr,300)**2
        k=2*cumulative_simpson(c.real,x=time,initial=0)/HBAR_EV_PS**2
        for t in times_to_report:
            i=round(t/dt)
            rows.append(dict(step_ps=dt,cutoff_ps=t,kernel_per_eV2_ps=float(k[i])))
        last.append(k[-1])
    with (OUT/'hopping_kernel.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    # For a symmetric one-dimensional nearest-neighbor walk, rate per direction
    # w gives D=w*a^2. Total escape is 2w; do not introduce a factor of two here.
    d=.60*1e-4*(KB*300/EV)*1e6;a_values=[.5,1.,2.]
    controls=[]
    if last[-1]>0:
        controls=[dict(spacing_nm=a,assumed_D_nm2_ps=d,rate_per_direction_ps1=d/a**2,
                       required_transfer_meV=1000*np.sqrt(d/(a*a*last[-1])),
                       conditional_spin_loss_per_event_if_T1_70ps=1/(70*2*d/a**2)) for a in a_values]
    lam=2*sum(float(r['reorganization_eV']) for r in modes)
    classical=np.sqrt(np.pi)/(HBAR_EV_PS*np.sqrt(lam*KB*300/EV))*np.exp(-lam/(4*KB*300/EV))
    summary=dict(kernel_at_20ps_per_eV2_ps=last[-1],time_step_relative_change=abs(last[-1]-last[0])/abs(last[-1]),
        assumptions='Second-order scalar transfer between independent identical harmonic sites with equal relaxed energies; no disorder, SOC or external reorganization. Rate per direction = |t_ij/eV|^2 * K, in ps^-1.',
        diffusion_controls=controls,
        equal_energy_classical_kernel_per_eV2_ps=float(classical),
        quantum_to_classical_kernel_ratio=float(last[-1]/classical),
        source_D='Conditional Einstein conversion of the published 0.60 cm^2/Vs in-plane mobility at 300 K. Not a cross-plane diffusion measurement.',
        limitations='This infers transfer amplitudes under assumptions; it does not calculate them. The thermal-displacement test in thermal_linearity.csv invalidates the simple Cartesian harmonic description of the softest modes at 300 K. These values are therefore not accepted material transport predictions. A stable finite-time integral is not an exact infinite-time rate for the isolated discrete spectrum. No spin relaxation or polarization follows.')
    (OUT/'hopping_kernel_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
