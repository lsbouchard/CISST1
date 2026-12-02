"""Recoil-resolved dressed populations and first passage in a uniform helical chain.

Energies in meV, time in ps, distance in base-pair spacings. Rows of W are
initial states. g and g0 are zone-edge zero-point SOC and scalar hopping
matrix elements for the same strain coordinate.
"""
from dataclasses import dataclass, asdict, replace
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve, gmres, LinearOperator, expm_multiply
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

HB = 1.054571817e-34 / 1.602176634e-34
KT = 1.380649e-23 * 300 / 1.602176634e-22
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Params:
    t: float = 50.
    soc: float = .7
    g: float = .7
    g0: float = 0.
    chi: int = 1
    w: float = 12.
    spread: float = .4
    temp: float = KT
    turns_bp: float = 10.5
    radius_nm: float = 1.
    rise_nm: float = .34
    window_lo: float = .6
    window_hi: float = 1.4
    optical_fraction: float = 0.
    optical_mev: float = 40.


class Chain:
    def __init__(self, par, nk):
        self.par = par
        t, chi = par.t, par.chi
        if (chi not in (-1, 1) or not 0 < par.spread < 1 or
                min(t,par.w,par.temp,par.turns_bp,par.rise_nm,par.optical_mev) <= 0 or
                not 0 <= par.optical_fraction <= 1 or nk < 12):
            raise ValueError("invalid band, thermal spectrum or grid")
        delta = 2*np.pi/par.turns_bp
        c, s = np.cos(delta/2), np.sin(delta/2)
        r = par.radius_nm*delta/par.rise_nm
        norm = np.hypot(c,r)
        u = par.soc/norm
        a = t*c+u*r*s
        by, bz = u*c, chi*(t*s-u*r*c)
        b = np.hypot(by,bz)
        rad, th = np.hypot(a,b), np.arctan2(b,a)
        self.nz = bz/b
        cuts = np.r_[0.,np.arccos((2*t-t*np.array([par.window_lo,par.window_hi]))/(2*rad)),np.pi]
        if not np.all(np.diff(cuts)>0):
            raise ValueError("beam outside band")
        ps, ws = [], []
        for lo, hi in zip(cuts[:-1],cuts[1:]):
            n = max(1,int(round(nk*(hi-lo)/np.pi)))
            width = (hi-lo)/n
            ps.extend(lo+(np.arange(n)+.5)*width)
            ws.extend([width]*n)
        p = np.tile(np.r_[ps,-np.array(ps)],2)
        self.dk = np.tile(np.tile(ws,2),2)/(2*np.pi)
        h = self.h = np.repeat([1.,-1.],len(p)//2)
        k = p+h*th
        self.E = 2*t-2*rad*np.cos(p)
        self.gap = 4*b*abs(np.sin(k))
        self.lower = h*np.sign(np.sin(k))
        self.v = 2*rad*np.sin(p)/HB
        self.pi = self.dk*np.exp(-self.E/par.temp)
        self.pi /= self.pi.sum()
        beam = self.dk*np.maximum(self.v,0)*((p>cuts[1])&(p<cuts[2]))
        self.beam = beam/beam.sum()
        # Rotated bond perturbation B = b0 I + i (dy sigma_y + dz sigma_z).
        # A scalar hopping modulation transforms with the same site rotations.
        b0 = -par.g*r*s/norm-par.g0*c
        dy, dz = par.g*c/norm, chi*(-par.g*r*c/norm+par.g0*s)
        dl = (dy*by+dz*bz)/b
        dt = (dy*bz-dz*by)/b
        rows, cols, rates = [], [], []
        for i in range(len(k)):
            qfac = abs(np.sin((k-k[i])/2))
            de = self.E[i]-self.E
            e = abs(de)
            mean = par.w*qfac
            fa = 1-par.optical_fraction
            fo = par.optical_fraction
            ma = (abs(e-mean)<par.spread*mean)&(e>0)
            mo = (abs(e-par.optical_mev)<.1*par.optical_mev)&(e>0)
            m = (ma&(fa>0))|(mo&(fo>0))
            j = np.flatnonzero(m)
            if not len(j):
                continue
            # Normalized compact parabolic density of acoustic branch energies.
            spectral = np.zeros_like(e)
            x = (e[ma]-mean[ma])/(par.spread*mean[ma])
            spectral[ma] = fa*.75*(1-x*x)/(par.spread*par.w)
            xo = (e[mo]-par.optical_mev)/(.1*par.optical_mev)
            spectral[mo] += fo*.75*(1-xo*xo)/(.1*par.optical_mev)
            bose = 1/np.expm1(e[j]/par.temp)
            mid = (k[i]+k[j])/2
            amp = np.where(h[i]==h[j],2*(b0*np.cos(mid)-h[i]*dl*np.sin(mid)),
                           2*dt*np.sin(mid))
            rate = 2*np.pi/HB*self.dk[j]*amp**2*spectral[j]*(bose+(de[j]>0))
            keep = rate>0
            rows.extend([i]*int(keep.sum()))
            cols.extend(j[keep])
            rates.extend(rate[keep])
        self.W = sparse.csr_matrix((rates,(rows,cols)),shape=(len(k),len(k)))
        self.r = np.asarray(self.W.sum(axis=1)).ravel()
        self.C = sparse.diags(self.r)-self.W

    def clocks(self):
        h, pi, b = self.lower, self.pi, self.beam
        if self.W.nnz == 0:
            return dict(T1_integral_ps=np.inf,T1_beam_initial_ps=np.inf,T1_beam_e_ps=np.inf,
                        axis_beam_e_ps=np.inf,bias_axis_initial=0.,balance=0.,T1_thermal_initial_ps=np.inf,
                        beam_max_width_meV=0.,beam_max_width_over_gap=0.)
        flow = sparse.diags(pi)@self.W
        err = np.max(abs((flow-flow.T).data),initial=0)/max(flow.data)
        # Integral of the equilibrium dressed-population autocorrelation.
        # Invert on each communicating component; a conserved spin offset
        # gives an infinite integrated lifetime, not a decaying pole.
        count,labels=connected_components(self.W,directed=False)
        z = h-pi@h
        integ = 0.
        for idx in range(count):
            inds = np.flatnonzero(labels==idx)
            if abs(pi[inds]@z[inds])/sum(pi[inds])>1.e-8:
                integ=np.inf
                break
            j=inds[1:]
            if len(j):
                y=spsolve(self.C[j][:,j].tocsc(),z[j])
                integ += (pi[j]*z[j])@y
        wf = (self.r-h*(self.W@h))/2
        rates = [(b@(wf*(h==a)))/sum(b[h==a]) for a in (1,-1)]
        total=sum(rates)
        def efolding(label):
            start=b*(label-b@label)/(1-(b@label)**2)
            def contrast(t):
                return start@expm_multiply((-t)*self.C,label)
            slope=start@(self.C@label)
            if slope<=1.e-15:
                return np.inf
            upper=1/slope
            if upper*max(self.r)>80:
                event=lambda t,y:start@y-np.exp(-1)
                event.terminal=True
                event.direction=-1
                neg=-self.C.tocsc()
                sol=solve_ivp(lambda t,y:neg@y,(0,256*upper),label,method="BDF",
                              jac=neg,events=event,atol=2.e-9,rtol=2.e-8)
                if not sol.success or not len(sol.t_events[0]):
                    raise ArithmeticError("unresolved dressed-population decay")
                return sol.t_events[0][0]
            for _ in range(8):
                if contrast(upper) <= np.exp(-1):
                    break
                upper*=2
            else:
                raise ArithmeticError("no resolved dressed-population e-folding")
            return brentq(lambda u:contrast(u)-np.exp(-1),0.,upper)
        axis_bias=-(b@(self.C@self.h))*self.nz
        axis_slope=(b*self.h)@(self.C@self.h)
        return dict(T1_integral_ps=integ/(pi@z**2),T1_thermal_initial_ps=(pi@z**2)/((pi*z)@(self.C@z)),
                    T1_beam_initial_ps=1/total,T1_beam_e_ps=efolding(h),axis_beam_e_ps=efolding(self.h),
                    bias_axis_initial=axis_bias/axis_slope if axis_slope>0 else 0.,
                    beam_max_width_meV=HB*max(self.r[b>0]),
                    beam_max_width_over_gap=HB*max(self.r[b>0]/self.gap[b>0]),
                    balance=err)

    def transmitted(self, bp, cells, clock=True):
        # Backward transport, integrated exactly along each free-flight cell.
        # A positive Laplace variable kills the trajectory at a uniform rate.
        n = len(self.h)
        forward = self.v>0
        path = (bp-1)/cells/abs(self.v)
        def sweep(y, boundary, kill=0.):
            u = path*(self.r+kill)
            decay = np.exp(-u)
            f = np.ones_like(u)
            np.divide(-np.expm1(-u),u,out=f,where=abs(u)>0)
            # Stable evaluation of (1-f)/u at small optical thickness.
            small = abs(u)<1.e-4
            hfun = np.empty_like(u)
            hfun[small] = .5-u[small]/6+u[small]**2/24
            hfun[~small]=(1-f[~small])/u[~small]
            gain = (self.W@y.T).T
            avg = np.empty((cells,n),dtype=np.result_type(u,y))
            curr = np.array(boundary,dtype=avg.dtype)
            entrance = np.zeros(n,dtype=avg.dtype)
            for sign,order in ((forward,range(cells-1,-1,-1)),(~forward,range(cells))):
                state=curr[sign]
                ff,dd,gg,aa=f[sign],decay[sign],path[sign]*f[sign],path[sign]*hfun[sign]
                for j in order:
                    g=gain[j,sign]
                    avg[j,sign]=ff*state+aa*g
                    state=dd*state+gg*g
                entrance[sign]=state
            return avg,entrance
        shape = (cells,n)
        zero=np.zeros(shape)
        bz=np.zeros(n)
        op=LinearOperator((zero.size,zero.size),
             matvec=lambda x:x-sweep(x.reshape(shape),bz)[0].ravel(),dtype=float)
        def solve(rhs):
            y,info=gmres(op,rhs.ravel(),rtol=2e-11,atol=1e-14,restart=35,maxiter=160)
            if info: raise ArithmeticError(f"transport did not converge ({info})")
            return y.reshape(shape)
        def field(b):
            y=solve(sweep(zero,b)[0])
            return y,sweep(y,b)[1]
        yr,t=field(forward.astype(float))
        _,sz=field(forward*self.h*self.nz)
        def averages(pin):
            w=self.beam*(1+pin*self.h*self.nz)
            return (w@sz)/(w@t),w@t
        p0,t0=averages(0.)
        pp,tp=averages(1.)
        pm,tm=averages(-1.)
        pos,_=averages(.22)
        neg,_=averages(-.22)
        out=dict(P0=p0,D=(pp-pm)/2,T=t0,P_plus=pp,P_minus=pm,T_plus=tp,T_minus=tm,
                 P_input_pos22=pos,P_input_neg22=neg,D22=(pos-neg)/.44,
                 ballistic_ps=self.beam@((bp-1)/abs(self.v)))
        if clock:
            # First derivative of the complete boundary-value problem, including
            # the collision gain. Weight by right-exit probability before division.
            eps=1.e-15
            da,dt=sweep(yr,forward.astype(float),1j*eps)
            dy=solve(da.imag/eps)
            derivative=dt.imag/eps+sweep(dy,bz)[1]
            out["transit_R_ps"]=-(self.beam@derivative)/t0
        return out


def save(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def run(par,nk,cells,bps):
    c=Chain(par,nk)
    clocks=c.clocks()
    return [dict(**asdict(par),nk=nk,cells=cells,bp=bp,**clocks,**c.transmitted(bp,cells)) for bp in bps]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk",type=int,default=256)
    parser.add_argument("--cells",type=int,default=24)
    parser.add_argument("--g",type=float,nargs="+",default=[.2,.7,2.,5.])
    parser.add_argument("--g0",type=float,default=0.)
    parser.add_argument("--soc",type=float,default=.7)
    parser.add_argument("--t",type=float,default=50.)
    parser.add_argument("--chi",type=int,default=1)
    parser.add_argument("--w",type=float,default=12.)
    parser.add_argument("--spread",type=float,default=.4)
    parser.add_argument("--optical-fraction",type=float,default=0.)
    parser.add_argument("--optical-mev",type=float,default=40.)
    parser.add_argument("--window",type=float,nargs=2,default=(.6,1.4))
    parser.add_argument("--bp",type=int,nargs="+",default=[26,40,50,78])
    parser.add_argument("--out",type=Path,default=ROOT/"data/long_helix.csv")
    a=parser.parse_args()
    rows=[]
    for g in a.g:
        par=Params(t=a.t,g=g,g0=a.g0,soc=a.soc,chi=a.chi,w=a.w,spread=a.spread,
                   optical_fraction=a.optical_fraction,optical_mev=a.optical_mev,
                   window_lo=a.window[0],window_hi=a.window[1])
        result=run(par,a.nk,a.cells,a.bp)
        rows.extend(result)
        for r in result:
            print(*(f"{r[k]:.7g}" for k in ("g","bp","P0","D22","T","T1_beam_e_ps","T1_integral_ps","transit_R_ps")),flush=True)
        save(a.out,rows)
