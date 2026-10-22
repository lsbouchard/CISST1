"""Matched charge/spin controls from calculated inter-repeat transfer matrices.

The absolute Marcus rates are a conditional classical, weak-coupling closure,
not a prediction for Sun's film. Rate-independent spin/diffusion ratios and
the absence of charge-spin conversion are exact within the specified model.
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.linalg import eigvalsh

ROOT=Path(__file__).resolve().parents[1]
HBAR=1.054571817e-34/1.602176634e-19*1e12  # eV ps
KB=1.380649e-23/1.602176634e-19  # eV/K
SIGMA=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)


def transfer(t,b):
    b=np.asarray(b,float)
    if b.shape!=(3,) or not np.all(np.isfinite(b)) or not np.isfinite(t):
        raise ValueError('finite real scalar and three-vector required')
    return t*np.eye(2)+1j*np.einsum('a,aij->ij',b,SIGMA)


def rotation(t,b):
    m=transfer(t,b);norm=t*t+np.dot(b,b)
    if norm<=0:raise ValueError('zero transfer')
    u=m/np.sqrt(norm)
    return np.array([[np.trace(a@u@c@u.conj().T).real/2 for c in SIGMA] for a in SIGMA])


def matched_uniform(t,b,spacing_nm,kernel_per_eV2_ps):
    """Equal-energy 1D chain: per-neighbor rate = K*(t^2+|b|^2)."""
    if spacing_nm<=0 or kernel_per_eV2_ps<0:raise ValueError('invalid spacing or rate kernel')
    norm=t*t+np.dot(b,b);r=rotation(t,b);w=kernel_per_eV2_ps*norm
    diffusion=w*spacing_nm**2
    gamma=w*(2*np.eye(3)-r-r.T)
    return diffusion,gamma


def marcus_kernel(delta_eV,lambda_eV,temperature_K):
    if lambda_eV<=0 or temperature_K<=0:raise ValueError('positive lambda and temperature required')
    return 2*np.pi/HBAR/np.sqrt(4*np.pi*lambda_eV*KB*temperature_K)*np.exp(-(delta_eV+lambda_eV)**2/(4*lambda_eV*KB*temperature_K))


def alternating_charge_spin(t,b,spacing_nm,forward_kernel,backward_kernel):
    """Infinite AB chain, every forward link U and reverse link U^dagger.

    A departures have per-neighbor rate alpha, B departures beta. The
    zero-wavevector 6x6 spin generator is symmetrized by equilibrium weights.
    Returns exact long-time D and its six decay eigenvalues for this closure.
    """
    norm=t*t+np.dot(b,b)
    alpha=norm*forward_kernel;beta=norm*backward_kernel
    if min(alpha,beta)<=0 or spacing_nm<=0:raise ValueError('positive rates and spacing required')
    r=rotation(t,b);cross=np.sqrt(alpha*beta)*(r+r.T)
    g=np.block([[-2*alpha*np.eye(3),cross],[cross,-2*beta*np.eye(3)]])
    return 2*spacing_nm**2*alpha*beta/(alpha+beta),eigvalsh(-g)


def block_rhs(rho,links):
    """links are (destination,source,nonnegative scalar K,2x2 amplitude)."""
    result=np.zeros_like(rho,dtype=complex)
    for i,j,k,m in links:
        if k<0:raise ValueError('negative channel weight')
        product=m.conj().T@m
        result[i]+=k*m@rho[j]@m.conj().T
        result[j]-=k*(product@rho[j]+rho[j]@product)/2
    return result


def main():
    base=ROOT/'data/sun_material/intersite'
    out=base/'transport_controls';out.mkdir(parents=True,exist_ok=True)
    reorg=json.loads((ROOT/'data/sun_material/oligomer_modes/gfn2/1/hole_reorganization/summary.json').read_text())['inner_sphere_hole_reorganization_eV']
    rows=[]
    for path in sorted(base.glob('*/transfer.csv')):
        with path.open() as f:
            source_rows=list(csv.DictReader(f))
        threshold=path.parent/'threshold_localization.csv'
        projection='equal-rank frontier localization'
        if threshold.exists():
            spacing=source_rows[0]['repeat_center_distance_nm']
            with threshold.open() as f:localized=list(csv.DictReader(f))
            source_rows=[]
            for r in localized:
                h=np.load(path.parent/f"threshold_components_window{r['window']}.npy")
                source_rows.append(dict(window=r['window'],scalar_transfer_eV=h[0,0,1].real,
                    soc_x_eV=h[1,0,1].imag,soc_y_eV=h[2,0,1].imag,soc_z_eV=h[3,0,1].imag,
                    repeat_center_distance_nm=spacing,site_energy_difference_eV=r['site_offset_eV']))
            projection='repeat-population threshold 0.5; ranks not forced equal'
        for row in source_rows:
                t=float(row['scalar_transfer_eV']);b=np.array([float(row[f'soc_{a}_eV']) for a in 'xyz'])
                a=float(row['repeat_center_distance_nm']);delta=float(row['site_energy_difference_eV'])
                k=marcus_kernel(0,reorg,300)
                diffusion,gamma=matched_uniform(t,b,a,k)
                rates=eigvalsh(gamma)
                da,ga=alternating_charge_spin(t,b,a,marcus_kernel(delta,reorg,300),marcus_kernel(-delta,reorg,300))
                fraction=np.dot(b,b)/(t*t+np.dot(b,b))
                required_D=a*a/(4*fraction*70) if fraction>0 else float('inf')
                rows.append(dict(geometry=path.parent.name,window=int(row['window']),projection=projection,
                    transfer_meV=t*1000,soc_meV=float(np.linalg.norm(b))*1000,
                    spin_rotation_fraction=fraction,spacing_nm=a,site_offset_eV=delta,
                    nominal_sqrt_D_tau_uniform_nm=a/(2*np.sqrt(fraction)) if fraction>0 else float('inf'),
                    classical_closure_D_nm2_ps=diffusion,
                    classical_closure_mobility_cm2_Vs=diffusion/(KB*300)/100,
                    classical_closure_fast_spin_time_ps=1/rates[-1] if rates[-1]>0 else float('inf'),
                    alternating_closure_D_nm2_ps=da,
                    alternating_closure_slow_transverse_ps=1/ga[1] if ga[1]>1e-15 else float('inf'),
                    fastest_spin_time_if_mu_0p60_ps=a*a/(4*(.60*100*KB*300)*fraction) if fraction>0 else float('inf'),
                    mobility_required_for_70ps_cm2_Vs=required_D/(KB*300)/100,
                    transfer_over_sqrt_lambda_kBT=np.sqrt(t*t+np.dot(b,b))/np.sqrt(reorg*KB*300),
                    independent_hop_direct_polarization=0.,independent_hop_inverse_charge_response=0.))
    if not rows:raise RuntimeError('no calculated transfer matrices found')
    with (out/'matched_controls.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report=dict(records=rows,temperature_K=300,inner_sphere_lambda_eV=reorg,
                exact_scope='Independent incoherent, time-reversal-symmetric, single-Kramers-doublet hops with a spin-independent bath and no nuclear spin back reaction: direct and inverse charge-spin conversion are zero, even for time-dependent anharmonic channels.',
                excluded='Driven angular-momentum-polarized baths; path interference; multiorbital coherence; magnetic contacts; spin-dependent nuclear back reaction. A zero result in the restricted class does not rule out these mechanisms.',
                rate_limitations='Static-transfer (Condon), classical weak-coupling control only: one common scalar bath overlap kernel. Explicit nuclear modulation of scalar and SOC transfers is absent. No validated bath spectrum, external reorganization or packing network. The equal-site and alternating-site closures are constructed infinite chains, not an observed film.',
                spin_limitations='Uniform-mode Bloch dynamics in projected doublet coordinates. A fixed rotation axis has a conserved component; a 1D static SU(2) link is removable by a site-dependent spin rotation. sqrt(D*tau_uniform) is NOT an actual spatial spin-attenuation length for that chain. No microscopic isotropic T1 or thermal alignment follows.',
                comparison_limitations='FET in-plane mobility is not cross-plane diffusion; 70 ps is an ISHE fit time, not an identified microscopic T1. Required mobilities are conditional consistency checks.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
