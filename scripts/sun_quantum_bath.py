"""Quantum harmonic displacement correlations from computed hole-mode vertices.

No artificial linewidth or fitted electronic lifetime is inserted.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes/gfn2/1'
HBAR=1.054571817e-34;KB=1.380649e-23;EV=1.602176634e-19


def correlation(time_s,omega,huang_rhys,temperature):
    time_s=np.asarray(time_s);omega=np.asarray(omega);huang_rhys=np.asarray(huang_rhys)
    if temperature<=0 or np.any(omega<=0) or np.any(huang_rhys<0) or omega.shape!=huang_rhys.shape:
        raise ValueError('positive frequencies/temperature and nonnegative mode weights required')
    exponent=np.zeros(time_s.shape,complex)
    for w,s in zip(omega,huang_rhys):
        phase=w*time_s
        exponent-=s*((1-np.cos(phase))/np.tanh(HBAR*w/(2*KB*temperature))+1j*np.sin(phase))
    return np.exp(exponent)


def main():
    with (OUT/'hole_phonon_couplings.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    omega=np.array([float(r['phonon_energy_eV'])*EV/HBAR for r in rows])
    hr=np.array([float(r['huang_rhys']) for r in rows]);times=np.arange(0,20.00001,.0005)
    c=correlation(times*1e-12,omega,hr,300)
    with (OUT/'quantum_bath_correlation.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['time_ps','single_site_real','single_site_imag','independent_two_site_real','independent_two_site_imag'])
        writer.writerows(zip(times,c.real,c.imag,(c*c).real,(c*c).imag))
    coherent_weight=float(np.exp(-np.sum(hr/np.tanh(HBAR*omega/(2*KB*300)))))
    result=dict(temperature_K=300,huang_rhys_sum=float(hr.sum()),
        single_site_coherent_weight=coherent_weight,
        independent_identical_two_site_coherent_weight=coherent_weight**2,
        model='Thermal harmonic modes with diagonal hole-energy coupling. X is the canonical oscillator-displacement operator; C(t)=<X(t)X^dagger(0)>. Independent identical donor and acceptor modes give C(t)^2.',
        limitations='Isolated repeat; no dissipative linewidth, intermolecular phonons, transfer integral, spin-dependent coupling or transport rate. A smooth broadened spectrum would require additional physical input.')
    (OUT/'quantum_bath_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
    for ax,limit in zip(axes,[.5,20]):
        ax.plot(times,c.real,color='#176a79',lw=.8,label='Re C(t)')
        ax.plot(times,abs(c),color='#b04b3c',lw=.8,label='|C(t)|')
        ax.set(xlim=(0,limit),xlabel='Time (ps)',ylabel='Single-site bath correlation')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle('GFN2 repeat: quantum harmonic bath, no imposed damping',fontsize=11)
    fig.savefig(OUT/'quantum_bath.png',dpi=180)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
