"""Undamped harmonic thermal correlations for generated MMFF oligomers."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes'
HBAR=1.054571817e-34;KB=1.380649e-23;AMU=1.66053906660e-27


def variance(omega,temperature):
    if np.any(np.asarray(omega)<=0) or temperature<=0:
        raise ValueError('positive frequencies and temperature required')
    return HBAR/(2*omega)/np.tanh(HBAR*omega/(2*KB*temperature))


def main():
    time_ps=np.linspace(0,200,4001);rows=[];summary=[]
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for n,color in zip([1,2,4],['#166a78','#b04b3c','#5952a5']):
        with np.load(OUT/f'modes_{n}.npz') as z:
            freq=z['frequency_cm1'];masses=z['masses_amu']*AMU;modes=z['modes']
        if np.any(freq<=0):
            raise RuntimeError('unstable structure')
        omega=2*np.pi*2.99792458e10*freq
        covariance_weight=abs(modes)**2/np.repeat(masses,3)[:,None]*variance(omega,300)[None,:]
        rms=np.sqrt(covariance_weight.sum(axis=1).reshape(-1,3).sum(axis=1))/1e-10
        mol=Chem.SDMolSupplier(str(OUT/f'oligomer_{n}.sdf'),removeHs=False)[0]
        heavy=np.array([a.GetAtomicNum()>1 for a in mol.GetAtoms()])
        weight=covariance_weight.reshape(-1,3,len(freq))[heavy].sum(axis=(0,1))
        correlation=(np.cos(np.outer(time_ps*1e-12,omega))@weight)/weight.sum()
        rows.extend(dict(repeats=n,time_ps=t,normalized_displacement_correlation=c) for t,c in zip(time_ps,correlation))
        summary.append(dict(repeats=n,temperature_K=300,
            heavy_atom_rms_median_angstrom=float(np.median(rms[heavy])),
            heavy_atom_rms_max_angstrom=float(np.max(rms[heavy])),
            modes_below_10_cm1=int(np.sum(freq<10)),
            longest_period_ps=float(2*np.pi/omega[0]*1e12)))
        axes[0].plot(np.sort(freq),np.arange(1,len(freq)+1)/len(freq),label=f'{n} repeat(s)',color=color)
        axes[1].plot(time_ps,correlation,color=color,lw=.9)
        axes[2].plot(np.linspace(0,1,heavy.sum()),np.sort(rms[heavy]),color=color)
        with (OUT/f'atomic_rms_{n}.csv').open('w',newline='') as stream:
            w=csv.writer(stream);w.writerow(['atom','element','rms_displacement_angstrom'])
            w.writerows((a.GetIdx(),a.GetSymbol(),rms[a.GetIdx()]) for a in mol.GetAtoms())
    axes[0].set(xscale='log',xlabel='Frequency (cm$^{-1}$)',ylabel='Cumulative mode fraction');axes[0].legend(frameon=False)
    axes[1].set(xlabel='Time (ps)',ylabel='Displacement correlation',xlim=(0,100))
    axes[2].set(xlabel='Heavy-atom quantile',ylabel='300 K harmonic RMS ($\\AA$)')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Generated isolated oligomers: MMFF94 harmonic diagnostics',fontsize=12)
    for extension in ['pdf','png']:
        fig.savefig(OUT/f'harmonic_diagnostics.{extension}',dpi=180)
    with (OUT/'thermal_correlations.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report=dict(models=summary,scope='Symmetrized quantum harmonic displacement correlations at 300 K. No damping, bath continuum, lifetime fit or CISS prediction.',
        interpretation='Large displacements invalidate a small-amplitude interpretation of the softest modes. Finite isolated harmonic spectra cannot establish an irreversible relaxation time.')
    (OUT/'thermal_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
