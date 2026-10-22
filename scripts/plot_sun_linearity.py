"""Plot the direct finite-temperature check of the Cartesian harmonic model."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/oligomer_modes/gfn2/1'


def main():
    with (OUT/'thermal_linearity.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
    for axis,mode in zip(axes,[0,2,143]):
        data=[r for r in rows if int(r['mode'])==mode]
        x=np.r_[0.,[float(r['thermal_sigma_multiple']) for r in data]];sort=np.argsort(x)
        direct=np.r_[0.,[float(r['actual_neutral_energy_change_eV'])*1000 for r in data]]
        harmonic=np.r_[0.,[float(r['harmonic_neutral_energy_eV'])*1000 for r in data]]
        axis.plot(x[sort],direct[sort],'o-',color='#b04b3c',label='Direct GFN2 energy')
        axis.plot(x[sort],harmonic[sort],'s--',color='#176a79',label='Harmonic energy')
        axis.set(xlabel='Displacement / thermal standard deviation',ylabel='Energy change (meV)',
                 title=f"Mode {mode}: {float(data[0]['frequency_cm1']):.1f} cm$^{{-1}}$")
        axis.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Straight Cartesian mode displacements, isolated GFN2 repeat, 300 K',fontsize=11)
    fig.savefig(OUT/'thermal_linearity.png',dpi=180)


if __name__=='__main__':main()
