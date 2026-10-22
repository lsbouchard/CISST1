#!/usr/bin/env python3
"""Conditional zero-field pump-removal dynamics of the mixed-detector slab."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/hanle'


def detector_decay(times_ps, tau_ps, D_nm2_ps, d_nm, modes=2048):
    """Remove a steady prescribed injection, then reflect at BOTH surfaces.

    Density reads integral s dz; flux reads integral j dz. No Larmor field,
    backflow or residual source. t=0 is evaluated analytically.
    """
    t=np.atleast_1d(np.asarray(times_ps,float))
    if t.ndim!=1 or not np.isfinite(t).all() or not np.isfinite([tau_ps,D_nm2_ps,d_nm]).all() or np.any(t<0) or min(tau_ps,D_nm2_ps,d_nm)<=0:
        raise ValueError('invalid times or model parameters')
    if not isinstance(modes,(int,np.integer)) or modes<1:
        raise ValueError('modes must be a positive integer')
    n=2*np.arange(modes)+1
    rates=1/tau_ps+D_nm2_ps*(n*np.pi/d_nm)**2
    ell=np.sqrt(D_nm2_ps*tau_ps)
    flux0=ell*np.tanh(d_nm/(2*ell))
    flux=np.array([1. if x==0 else 4*D_nm2_ps/d_nm*np.sum(np.exp(-rates*x)/rates)/flux0 for x in t])
    return np.exp(-t/tau_ps),flux


def flux_integrated_time(tau_ps,D_nm2_ps,d_nm):
    if not np.isfinite([tau_ps,D_nm2_ps,d_nm]).all() or min(tau_ps,D_nm2_ps,d_nm)<=0:
        raise ValueError('invalid model parameters')
    x=d_nm/(2*np.sqrt(D_nm2_ps*tau_ps))
    if x<1e-3:
        return tau_ps*(x*x/3-7*x**4/45)
    if x>350:
        return .5*tau_ps
    return .5*tau_ps*(1-2*x/np.sinh(2*x))


def main():
    with (OUT/'fits.csv').open() as stream:
        fits=list(csv.DictReader(stream))
    selected=[r for r in fits if r['boundary']=='mixed' and r['shared_lifetime']=='True' and float(r['thickness_nm'])==10.]
    times=np.concatenate([[0.],np.geomspace(.001,1000.,500)])
    rows=[];summary=[]
    for fit in selected:
        tau,D,d=(float(fit[k]) for k in ['tau_ISHE_ps','D_nm2_ps','thickness_nm'])
        density,flux=detector_decay(times,tau,D,d)
        _,flux_refined=detector_decay(times,tau,D,d,modes=4096)
        np.testing.assert_allclose(flux,flux_refined,rtol=1e-9,atol=1e-12)
        rows.extend(dict(hand=fit['hand'],time_ps=t,normalized_density=a,normalized_flux=b,
                         tau_ps=tau,D_nm2_ps=D,thickness_nm=d) for t,a,b in zip(times,density,flux))
        summary.append(dict(hand=fit['hand'],tau_density_ps=tau,
                            flux_integrated_time_ps=flux_integrated_time(tau,D,d),
                            flux_slowest_mode_ps=1/(1/tau+D*(np.pi/d)**2)))
    for name,data in [('mixed_detector_decay.csv',rows),('mixed_detector_times.csv',summary)]:
        with (OUT/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(data)
    meta=dict(status='Conditional prediction from fitted Hanle parameters, not an independent microscopic T1 calculation.',
              initial='zero-field steady prescribed injection at z=0, reflecting at z=d',
              after_removal='zero-field reflecting at BOTH interfaces; no backflow or residual source',
              formula='density=exp(-t/tau); flux=(4D/d)/[ell*tanh(d/2ell)] sum_{n odd>0} exp[-(1/tau+D(n*pi/d)^2)t]/(1/tau+D(n*pi/d)^2)',
              fits_sha256=hashlib.sha256((OUT/'fits.csv').read_bytes()).hexdigest(),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              convergence='2048 vs 4096 odd modes agree at stored nonzero times to rtol=1e-9, atol=1e-12; t=0 exact')
    (OUT/'mixed_detector_dynamics_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
