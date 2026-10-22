"""Independent plane-wave banded convergence check of the clamped rotor."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eig_banded
from sun_anharmonic_md import ROOT,KB


def main():
    out=ROOT/'data/sun_material/anharmonic/rigid_rotor'
    record=json.loads((out/'summary.json').read_text())
    with (out/'potential.csv').open() as f:rows=list(csv.DictReader(f))
    q=np.array([float(r['angle_rad']) for r in rows]);u=np.array([float(r['energy_eV']) for r in rows]);u-=min(u);u[-1]=u[0]
    spline=CubicSpline(q,u,bc_type='periodic');grid=np.linspace(0,2*np.pi,65536,endpoint=False)
    values=spline(grid)-record['energy_zero_relative_to_lowest_sample_eV']
    coeff=np.fft.fft(values)/len(values)
    B=1.054571817e-34**2/(2*record['clamped_inertia_kg_m2'])/1.602176634e-19
    checks=[]
    for cutoff,band in [(2048,64),(4096,64),(4096,128)]:
        m=np.arange(-cutoff,cutoff+1);n=len(m)
        h=np.zeros((band+1,n),complex);h[0]=B*m*m+coeff[0].real
        for d in range(1,band+1):h[d,:n-d]=coeff[d]
        energies=eig_banded(h,lower=True,eigvals_only=True,overwrite_a_band=True,check_finite=False)
        w=np.exp(-(energies-energies[0])/(KB*300));partition=w.sum();w/=partition
        check=dict(momentum_cutoff=cutoff,potential_fourier_band=band,ground_energy_eV=float(energies[0]),
            first_gap_eV=float(energies[1]-energies[0]),thermal_energy_eV=float(w@energies),partition_relative_to_ground=float(partition),
            discrete_potential_tail_norm_bound_eV=float(2*np.sum(abs(coeff[band+1:len(coeff)//2]))),
            highest_retained_state_probability=float(w[-1]))
        checks.append(check);print(json.dumps(check),flush=True)
    classical=np.exp(-values/(KB*300));classical/=classical.sum()
    record=dict(checks=checks,classical_thermal_energy_eV=float(classical@values+KB*300/2),
                scope='Independent plane-wave truncation of the same interpolated, clamped GFN2 rotor. Fourier-tail norm bound concerns the sampled potential, not electronic-method, geometry or interpolation errors.')
    (out/'band_convergence.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
