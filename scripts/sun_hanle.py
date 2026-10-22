#!/usr/bin/env python3
"""Oblique spin-pumping Hanle forward model and source-data consistency tests.

Distances nm, time ps, fields T. Spin density and injected spin flux use a
common arbitrary spin unit; the flux integral has units injection*nm.
Absolute voltages additionally require conversion tensors and sheet conductance.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import numpy as np
from scipy.linalg import expm, sqrtm
from scipy.optimize import brentq, least_squares

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/sun_material/hanle'
GAMMA_E=1.76085963023e11*1e-12
GAMMA_FM=1.88e11*1e-12  # SI's stated numerical ferromagnet value, rad/(ps T).


def cross_matrix(v):
    x,y,z=np.asarray(v,float)
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def slab_response(field_T, gamma, D_nm2_ps, d_nm, injection, kappa0=0., kappad=0.):
    """Solve D s''-Gamma s+omega cross s=0 with two Robin boundaries.

    Gamma is real 3x3, in ps^-1. kappa values are nm/ps.
    j(0)=injection-kappa0*s(0), j(d)=kappad*s(d), j=-D*s'.
    H_Z=-gamma_e*S.B and gamma_e<0 give omega=-gamma_e*B=|gamma_e|*B
    in the convention ds/dt=omega cross s.
    """
    gamma=np.asarray(gamma,float)
    if gamma.shape!=(3,3) or np.linalg.eigvalsh((gamma+gamma.T)/2).min()<=0:
        raise ValueError('Gamma must have positive-definite symmetric part')
    if D_nm2_ps<=0 or d_nm<=0 or min(kappa0,kappad)<0:
        raise ValueError('invalid diffusion, thickness or contact')
    R=gamma-cross_matrix(GAMMA_E*np.asarray(field_T))
    K=np.asarray(sqrtm(R/D_nm2_ps),complex)
    I=np.eye(3);DK=D_nm2_ps*K;E=expm(-K*d_nm)
    reflection=np.linalg.solve(DK+kappad*I,DK-kappad*I)
    a=np.linalg.solve(DK@(I-E@reflection@E)+kappa0*(I+E@reflection@E),injection)
    b=reflection@E@a
    s0=a+E@b;sd=E@a+b
    j0=DK@(a-E@b);jd=DK@(E@a-b)
    integral_j=D_nm2_ps*(s0-sd)
    integral_s=np.linalg.solve(R,j0-jd)
    return {k:np.real_if_close(v,tol=1000) for k,v in dict(s0=s0,sd=sd,j0=j0,jd=jd,
                integral_j=integral_j,integral_s=integral_s).items()}


def resonance_geometry(angles_deg, meff_T, frequency_GHz=6.):
    """Stable equilibrium plus Smit-Beljers FMR for an easy-plane film.

    Angles are measured from the film plane. Solve the stable branch on [0,pi].
    The FM gyromagnetic ratio is separate from the carrier precession ratio.
    """
    wfield=2*np.pi*frequency_GHz*.001/GAMMA_FM
    def components(m):
        s2=np.sin(m)**2
        b=meff_T*(1-3*s2)
        c=-meff_T**2*np.cos(2*m)*s2-wfield**2
        parallel=(-b+np.sqrt(b*b-4*c))/2
        perpendicular=meff_T*np.sin(m)*np.cos(m)
        return parallel,perpendicular
    fields=[];mag=[]
    for deg in np.atleast_1d(angles_deg):
        theta=np.deg2rad(deg)% (2*np.pi)
        # Continuation over a full rotation; 180-degree reversal preserves |B|.
        base=theta%np.pi
        folded=min(base,np.pi-base)
        if folded<1e-13:
            m=0.
        elif abs(folded-np.pi/2)<1e-13:
            m=np.pi/2
        else:
            m=brentq(lambda x:x+np.arctan2(components(x)[1],components(x)[0])-folded,0,np.pi/2)
        a,b=components(m)
        fields.append(np.hypot(a,b))
        if base>np.pi/2:
            m=np.pi-m
        mag.append(m+(np.pi if theta>=np.pi else 0.))
    return np.asarray(fields),np.asarray(mag)


def isotropic_shape(angles_deg,tau_ps,meff_T,d_nm=30.,D_nm2_ps=1.55,boundary='truncated'):
    theta=np.deg2rad(angles_deg)
    fields,mag=resonance_geometry(angles_deg,meff_T)
    u=np.sqrt(1+1j*GAMMA_E*fields*tau_ps)
    ell=np.sqrt(D_nm2_ps*tau_ps)
    x=d_nm/ell
    if boundary=='truncated':
        ratio=(-np.expm1(-x*u)/u)/(-np.expm1(-x))
    elif boundary=='reflecting':
        ratio=np.tanh(x*u/2)/u/np.tanh(x/2)
    elif boundary=='density':
        ratio=1/u**2
    else:
        raise ValueError('unknown boundary/detector')
    return np.cos(theta)*np.cos(theta-mag)+np.sin(theta)*np.sin(theta-mag)*ratio.real


def load_curves():
    cells=list(csv.DictReader((ROOT/'data/sun2024/figure3_raw_cells.csv').open()))
    result={}
    for sheet in dict.fromkeys(r['sheet'] for r in cells):
        mapping={r['cell']:r['original_value'] for r in cells if r['sheet']==sheet}
        pairs=[(float(mapping[f'A{i}']),float(mapping[f'B{i}'])) for i in range(2,100) if f'A{i}' in mapping and f'B{i}' in mapping]
        result[sheet]=np.asarray(pairs)
    return result


def fit_pair(curves,hand,shared,d_nm,D,boundary):
    selected=[curves[f'Fig.3{p} {hand}-PII2T'] for p in ['a','b']]
    scales=[np.max(abs(r[:,1])) for r in selected]
    def evaluate(p):
        meff=p[0];taus=np.exp(p[1:2] if shared else p[1:3])
        output=[];coeffs=[]
        for i,(r,scale) in enumerate(zip(selected,scales)):
            detector=('reflecting' if i==0 else 'density') if boundary=='mixed' else boundary
            shape=isotropic_shape(r[:,0],taus[0 if shared else i],meff,d_nm,D,detector)
            design=np.column_stack([shape,np.ones(len(shape))])
            coef=np.linalg.lstsq(design,r[:,1]/scale,rcond=None)[0]
            output.append(design@coef);coeffs.append(coef*scale)
        residual=np.concatenate([(fit-r[:,1]/s) for fit,r,s in zip(output,selected,scales)])
        return residual,output,coeffs,taus
    lower=[.3]+[np.log(.1)]*(1 if shared else 2)
    upper=[1.5]+[np.log(1e5)]*(1 if shared else 2)
    starts=[[.9]+[np.log(t)]*(1 if shared else 2) for t in [30.,300.,3000.]]
    fits=[least_squares(lambda p:evaluate(p)[0],start,bounds=(lower,upper),xtol=1e-10,ftol=1e-10,gtol=1e-10) for start in starts]
    best=min(fits,key=lambda x:np.dot(x.fun,x.fun))
    residual,output,coeffs,taus=evaluate(best.x)
    row=dict(hand=hand,shared_lifetime=shared,thickness_nm=d_nm,D_nm2_ps=D,boundary=boundary,
             meff_T=float(best.x[0]),tau_ISHE_ps=float(taus[0]),tau_ICISS_ps=float(taus[0 if shared else 1]),
             normalized_RSS=float(np.dot(residual,residual)),normalized_RMSE=float(np.sqrt(np.mean(residual**2))),
             fitted_parameters=len(best.x)+4,points=len(residual),converged=bool(best.success),
             minimum_bound_distance=float(np.min(np.minimum(best.x-lower,upper-best.x))))
    for i,channel in enumerate(['ISHE','ICISS']):
        row['amplitude_'+channel]=float(coeffs[i][0])
        row['offset_'+channel]=float(coeffs[i][1])
    predictions=[]
    for i,r in enumerate(selected):
        for (angle,value),fit in zip(r,output[i]*scales[i]):
            predictions.append(dict(hand=hand,channel=['ISHE','ICISS'][i],shared_lifetime=shared,
                                    boundary=boundary,thickness_nm=d_nm,angle_deg=angle,
                                    observed=value,fitted=fit,residual=value-fit))
    return row,predictions


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    curves=load_curves();rows=[];predictions=[];shape_tests=[]
    for hand in ['S','R']:
        a,b=(curves[f'Fig.3{p} {hand}-PII2T'] for p in ['a','b'])
        assert np.array_equal(a[:,0],b[:,0])
        design=np.column_stack([a[:,1],np.ones(len(a))])
        coef=np.linalg.lstsq(design,b[:,1],rcond=None)[0]
        residual=b[:,1]-design@coef
        shape_tests.append(dict(hand=hand,affine_slope=float(coef[0]),offset=float(coef[1]),
                               normalized_RMSE=float(np.sqrt(np.mean(residual**2))/np.max(abs(b[:,1]))),
                               maximum_normalized_residual=float(np.max(abs(residual))/np.max(abs(b[:,1])))))
        for boundary in ['truncated','reflecting','mixed']:
            for thickness in [10.,30.,100.]:
                for shared in [True,False]:
                    row,pred=fit_pair(curves,hand,shared,thickness,1.55,boundary)
                    rows.append(row);predictions.extend(pred)
                    print(row,flush=True)
    for name,data in [('fits.csv',rows),('predictions.csv',predictions),('proportional_detector_test.csv',shape_tests)]:
        with (DATA/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(data)
    metadata=dict(status='Forward-model refits of actual published normalized Hanle data; NOT ab initio predictions.',
                  dataset='Sun 2024 main Figure 3, DOI 10.1038/s41563-024-01838-8; distinct from Table III batches.',
                  experimental_frequency_GHz=6.,experimental_modulation_Hz=233.,
                  assumed_D_nm2_ps=1.55,assumed_thicknesses_nm=[10,30,100],
                  nuisance_meff_bounds_T=[.3,1.5],carrier_gamma_rad_ps_T=GAMMA_E,
                  ferromagnet_gamma_rad_ps_T=GAMMA_FM,
                  boundaries={'truncated':'published exponential profile cut off at thickness, not a closed outer boundary',
                              'reflecting':'zero spin flux at outer surface, prescribed injection, no backflow',
                              'mixed':'same reflecting slab: ISHE samples integrated spin flux; ICISS samples integrated spin density. Conditional detector hypothesis, not a derived conversion mechanism.'},
                  fitted_offsets='one constant voltage offset and amplitude per detector',
                  weights='equal weights after each curve is scaled by its own maximum absolute value; no raw error bars supplied',
                  missing=['matched field-angle resonance data','absolute injection amplitude versus angle','film thickness per Figure 3 device','out-of-plane D','spin backflow','absolute detector conversion tensor and shunting'],
                  interpretation='No inferential p-values or unique microscopic T1; these are conditional least-squares fits.',
                  identifiability='With proportional local detector kernels acting on the same spin component, normalized curves must coincide even for anisotropic relaxation. Different curves require non-proportional kernels or additional populations/physics, not merely replacing one common T1 by two labels.',
                  raw_source_sha256=hashlib.sha256((ROOT/'data/sun2024/figure3_raw_cells.csv').read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (DATA/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,7),sharex=True)
    dense_angles=np.linspace(0.,180.,721)
    for col,hand in enumerate(['S','R']):
        for i,channel in enumerate(['ISHE','ICISS']):
            ax=axes[i,col]
            obs=curves[f'Fig.3{["a","b"][i]} {hand}-PII2T']
            ax.scatter(obs[:,0],obs[:,1],s=18,c='#202020',label='Published data',zorder=3)
            for shared,color in [(True,'#b85436'),(False,'#227d86')]:
                fit=next(r for r in rows if r['hand']==hand and r['shared_lifetime']==shared and r['boundary']=='truncated' and r['thickness_nm']==30.)
                y=fit['amplitude_'+channel]*isotropic_shape(dense_angles,fit['tau_'+channel+'_ps'],fit['meff_T'],30.,1.55,'truncated')+fit['offset_'+channel]
                ax.plot(dense_angles,y,c=color,
                        label='Shared lifetime' if shared else 'Separate effective lifetimes')
            ax.set_title(f'{hand}-PII2T, {channel}');ax.set_ylabel('Published voltage (a.u.)')
            if i==1: ax.set_xlabel('Field angle from film plane (deg)')
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.text(.07,.02,'Conditional fits: d = 30 nm, D = 1.55 nm²/ps; source error bars unavailable. Not a microscopic prediction.',fontsize=9)
    folder=ROOT/'figures/sun_material';folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/'hanle_source_refit.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,7),sharex=True)
    for col,hand in enumerate(['S','R']):
        for i,channel in enumerate(['ISHE','ICISS']):
            ax=axes[i,col]
            obs=curves[f'Fig.3{["a","b"][i]} {hand}-PII2T']
            ax.scatter(obs[:,0],obs[:,1],s=18,c='#202020',label='Published data',zorder=3)
            for thickness,color in [(10.,'#b85436'),(30.,'#227d86'),(100.,'#74638c')]:
                fit=next(r for r in rows if r['hand']==hand and r['shared_lifetime'] and r['boundary']=='mixed' and r['thickness_nm']==thickness)
                detector='reflecting' if i==0 else 'density'
                y=fit['amplitude_'+channel]*isotropic_shape(dense_angles,fit['tau_'+channel+'_ps'],fit['meff_T'],thickness,1.55,detector)+fit['offset_'+channel]
                ax.plot(dense_angles,y,c=color,label=f'd = {thickness:g} nm')
            ax.set_title(f'{hand}-PII2T, {channel}');ax.set_ylabel('Published voltage (a.u.)')
            if i==1: ax.set_xlabel('Field angle from film plane (deg)')
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.text(.07,.02,'One fitted lifetime per enantiomer; ISHE reads flux, ICISS reads density. D = 1.55 nm²/ps is assumed.',fontsize=9)
    fig.savefig(folder/'hanle_mixed_detector.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    main()
