"""Length, coupling and spectral comparisons for the dressed-population calculation."""
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import expm_multiply
from long_helix import Chain, Params, ROOT, run, save


def time_traces():
    rows=[]
    for g in (.7,7.):
        chain=Chain(Params(g=g),1024)
        h,beam=chain.lower,chain.beam
        start=beam*(h-beam@h)/(1-(beam@h)**2)
        t1=chain.clocks()["T1_beam_e_ps"]
        times=np.linspace(0.,3*t1,121)
        trace=expm_multiply(-chain.C,np.stack([h,chain.nz*chain.h],axis=1),
                            start=0.,stop=times[-1],num=len(times))
        contrasts=trace[:,:,0]@start
        if not np.all(np.diff(contrasts)<0) or abs(contrasts[40]-np.exp(-1))>1.e-7:
            raise ArithmeticError("population contrast crossing")
        for t,m,spin in zip(times,contrasts,trace[:,:,1]@beam):
            rows.append(dict(g=g,time_ps=t,dressed_contrast=m,unbounded_Pz=spin))
    return rows


def strain_vertex(p, mass_da=660., poisson=.5):
    """Fractional fixed-twist SOC slope, zone-edge bond strain and SOC energy."""
    chord=2*p.radius_nm*np.sin(np.pi/p.turns_bp)
    x,y=chord**2,p.rise_nm**2
    slope=1-poisson-4*(y-poisson*x)/(x+y)
    strain=2*1.054571817e-34/(p.rise_nm*1.e-9*np.sqrt(
        2*mass_da*1.66053906660e-27*p.w*1.602176634e-22))
    # t is proportional to [kappa_pi + (kappa_sigma-kappa_pi)*y/(x+y)]/(x+y).
    frac=y/(x+y)
    log_r2=2*(y-poisson*x)/(x+y)
    t_slope=-log_r2+4.05*frac*(2-log_r2)/(-.81+4.05*frac)
    return slope,strain,p.soc*slope*strain,t_slope,p.t*t_slope*strain


def table(rows,dest):
    ref=max(int(r["nk"]) for r in rows)
    lines=[r"\begin{table}[t]",r"\caption{Branch-contrast decay time $\tau_{\rm br}$ and mean transmitted flight time $\tau_R$ (ps), outgoing polarization $P(0)$, retained contrast $D_{22}$ and charge yield $T(0)$ (last three in percent). The zone-edge spin-phonon vertex $g$ is in meV.}",
           r"\label{tab:long_helix}",r"\begin{ruledtabular}",r"\begin{tabular}{rrrrrrr}",
           r"$N_{\rm bp}$ & $g$ & $\tau_{\rm br}$ & $\tau_R$ & $P(0)$ & $D_{22}$ & $T(0)$\\",r"\hline"]
    for row in rows:
        if int(row["nk"])!=ref: continue
        g,t1,tr,p,d,t=(float(row[k]) for k in ("g","T1_beam_e_ps","transit_R_ps","P0","D22","T"))
        lines.append(f"{row['bp']} & {g:g} & {t1:.3g} & {tr:.3f} & {100*p:.3f} & {100*d:.2f} & {100*t:.2f}"+r"\\")
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text("\n".join([*lines,r"\end{tabular}",r"\end{ruledtabular}",r"\end{table}",""]))


def cases(group):
    ref=Params()
    if group=="acoustic":
        for g in (.2,.7,2.,5.,7.,10.):
            yield "acoustic",replace(ref,g=g),512,48,[26,40,50,78]
    elif group=="resolution":
        for g in (.7,7.):
            for nk,nx in ((256,24),(512,48),(1024,48),(1024,96),(1536,48)):
                yield "resolution",replace(ref,g=g),nk,nx,[50,78]
    else:
        for g in (.7,7.):
            for label,changes in (
                ("mirror",dict(chi=-1)),("static_zero",dict(soc=0.)),
                ("narrow_band",dict(t=20.)),("wide_band",dict(t=80.)),
                ("low_injection",dict(window_lo=.25,window_hi=.65)),
                ("high_injection",dict(window_lo=1.5,window_hi=2.5)),
                ("upper_band",dict(window_lo=2.6,window_hi=3.4)),
                ("strain_plus",dict(g0=5.)),("strain_minus",dict(g0=-5.)),
                ("mixed_optical_50",dict(optical_fraction=.5,optical_mev=50.)),
                ("mostly_optical_50",dict(optical_fraction=.95,optical_mev=50.)),
                ("mixed_optical_100",dict(optical_fraction=.5,optical_mev=100.)),
                ("softer_acoustic",dict(w=8.)),("narrower_acoustic",dict(spread=.25))):
                yield label,replace(ref,g=g,**changes),512,36,[50,78]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=("acoustic","resolution","sensitivity","time","strain"))
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.group=="time":
        save(a.out or ROOT/"data/long_helix_time.csv",time_traces())
        raise SystemExit
    if a.group=="strain":
        ref=Params()
        slope,strain,g,t_slope,g0=strain_vertex(ref)
        rows=[]
        for scalar in (0.,g0):
            data=run(replace(ref,g=g,g0=scalar),1024,48,[50,78])
            rows.extend(dict(slope=slope,scalar_slope=t_slope,zero_point_strain=strain,**r) for r in data)
            save(a.out or ROOT/"data/long_helix_strain.csv",rows)
            print(slope,strain,g,scalar,data[-1]["T1_beam_e_ps"],data[-1]["P0"],flush=True)
        raise SystemExit
    rows=[]
    for label,par,nk,nx,lengths in cases(a.group):
        result=run(par,nk,nx,lengths)
        rows.extend(dict(case=label,**r) for r in result)
        save(a.out or ROOT/f"data/long_helix_{a.group}.csv",rows)
        print(label,par.g,nk,nx,*(round(result[-1][k],7) for k in
              ("P0","D22","T","T1_beam_e_ps","transit_R_ps")),flush=True)
    if a.group=="resolution":
        table(rows,ROOT/"tables/long_helix.tex")
