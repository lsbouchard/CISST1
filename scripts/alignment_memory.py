"""Finite-memory alignment and the polarizing fraction of a relaxation budget.

The enlarged spin + oscillator GKSL model is explicitly specified, not fitted
to PII2T. Rates use kappa=1; the resonant gap is nu=100*kappa. The oscillator
reservoir has a constant Bose occupation across its narrow resonance. This
is a resonant thermal approximation, not exact KMS at every frequency.
"""
from dataclasses import dataclass
import json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply, spsolve
from scipy.optimize import minimize_scalar
from reciprocal_device import ROOT, METADATA, plt, write_csv


def alignment_budget(gamma_b, gamma_u, target, time):
    """Collinear population model, rates [1/time], dimensionless target."""
    if not np.isfinite([gamma_b, gamma_u, target]).all() or min(gamma_b, gamma_u) < 0 or abs(target)>1:
        raise ValueError('Nonnegative finite rates and physical target required')
    time=np.asarray(time, dtype=float)
    if np.any(time<0) or not np.isfinite(time).all():
        raise ValueError('Finite nonnegative times required')
    total=gamma_b+gamma_u
    return np.zeros_like(time) if total==0 else target*gamma_b/total*(-np.expm1(-total*time))


def vec(matrix):
    return np.asarray(matrix).reshape(-1, order='F')


def lindblad(hamiltonian, jumps):
    """Column-vectorized generator, Hamiltonian/hbar and jumps in rate units."""
    h=sparse.csc_matrix(hamiltonian); identity=sparse.eye(h.shape[0], format='csc')
    result=-1j*(sparse.kron(identity,h)-sparse.kron(h.T,identity))
    for jump in jumps:
        j=sparse.csc_matrix(jump); q=j.conj().T@j
        result+=sparse.kron(j.conj(),j)-.5*(sparse.kron(identity,q)+sparse.kron(q.T,identity))
    return result.tocsc()


@dataclass(frozen=True)
class MemoryMode:
    coupling: float
    levels: int=12
    thermal_gap: float=2.
    kappa: float=1.

    def __post_init__(self):
        if not isinstance(self.levels,int) or self.levels<2:
            raise ValueError('At least two oscillator levels required')
        if not np.isfinite([self.coupling,self.thermal_gap,self.kappa]).all() or min(self.thermal_gap,self.kappa)<=0 or self.coupling<0:
            raise ValueError('Positive temperature ratio/linewidth, nonnegative coupling required')

    @property
    def target(self):
        return np.tanh(self.thermal_gap/2)

    @property
    def nbar(self):
        return 1/np.expm1(self.thermal_gap)

    @property
    def markov_rate(self):
        return 4*self.coupling**2*(2*self.nbar+1)/self.kappa

    def operators(self):
        n=self.levels
        a=np.diag(np.sqrt(np.arange(1,n)),1)
        lower=np.array([[0.,0.],[1.,0.]])
        b=np.kron(np.eye(2),a); sm=np.kron(lower,np.eye(n))
        h=self.coupling*(sm.conj().T@b+sm@b.conj().T)
        jumps=[np.sqrt(self.kappa*(self.nbar+1))*b,
               np.sqrt(self.kappa*self.nbar)*b.conj().T]
        # Positive alignment is minus dressed population difference.
        alignment=np.kron(np.diag([-1.,1.]),np.eye(n))
        bath=np.diag(np.exp(-self.thermal_gap*np.arange(n)))
        bath/=np.trace(bath)
        initial=np.kron(np.eye(2)/2,bath)
        equilibrium=np.kron(np.diag([(1-self.target)/2,(1+self.target)/2]),bath)
        return h,jumps,alignment,initial,equilibrium

    def generator(self):
        h,jumps,alignment,initial,equilibrium=self.operators()
        return lindblad(h,jumps),alignment,initial,equilibrium

    def trajectory(self, times):
        times=np.asarray(times,dtype=float)
        if len(times)<2 or times[0]!=0 or (np.diff(times)<=0).any() or not np.allclose(np.diff(times),times[-1]/(len(times)-1)):
            raise ValueError('Uniform increasing time grid beginning at zero required')
        l,a,initial,_=self.generator()
        states=expm_multiply(l,vec(initial),start=0,stop=times[-1],num=len(times),traceA=l.diagonal().sum())
        return (states@vec(a.T)).real,states

    def exit_state(self, escape):
        """Exact independent exponential-residence average, escape > 0 [rate]."""
        if not np.isfinite(escape) or escape<=0:
            raise ValueError('Positive finite escape required')
        l,a,initial,_=self.generator()
        average=spsolve(escape*sparse.eye(l.shape[0],format='csc')-l,escape*vec(initial))
        return float(np.dot(vec(a.T),average).real),average.reshape(initial.shape,order='F')

    def integrated_deficit(self):
        """Integral of 1-P(t)/P_target, not an assumed population eigenvalue."""
        l,a,initial,equilibrium=self.generator(); dimension=len(initial)
        trace=vec(np.eye(dimension)).conj()
        bordered=sparse.bmat([[-l,sparse.csc_matrix(vec(equilibrium)[:,None])],
                             [sparse.csc_matrix(trace[None,:]),None]],format='csc')
        integral=spsolve(bordered,np.r_[vec(initial-equilibrium),0.])[:-1]
        return float(-np.dot(vec(a.T),integral).real/self.target)


def main():
    # SciPy's one-norm estimator samples sign vectors for exponential actions.
    np.random.seed(20261017)
    rows=[]; exits=[]; controls=[]; convergence=[]
    couplings=[.02,.2,2.]
    for g in couplings:
        mode=MemoryMode(g)
        horizon=8/min(mode.markov_rate,1.)
        times=np.linspace(0,horizon,601)
        values,states=mode.trajectory(times)
        for time,value in zip(times,values):
            rows.append(dict(g_over_kappa=g,time_kappa=time,alignment=value,
                markov_alignment=mode.target*(-np.expm1(-mode.markov_rate*time)),target=mode.target))
        l,a,initial,equilibrium=mode.generator()
        index=int(np.argmax(values))
        evaluate=lambda t: float(np.dot(vec(a.T),expm_multiply(l*t,vec(initial),traceA=l.diagonal().sum()*t)).real)
        if index==len(times)-1:
            peak_time,peak_value=times[-1],values[-1]
        else:
            peak=minimize_scalar(lambda t:-evaluate(t),bounds=(times[max(0,index-1)],times[index+1]),method='bounded')
            peak_time,peak_value=peak.x,-peak.fun
        peak16=MemoryMode(g,levels=16)
        l16,a16,i16,_=peak16.generator()
        peak16_value=float(np.dot(vec(a16.T),expm_multiply(l16*peak_time,vec(i16),traceA=l16.diagonal().sum()*peak_time)).real)
        controls.append(dict(g_over_kappa=g,markov_rate_over_kappa=mode.markov_rate,
            integrated_deficit_kappa=mode.integrated_deficit(),
            maximum_alignment_in_window=float(peak_value),peak_time_kappa=float(peak_time),
            peak_12_to_16_difference=float(abs(peak16_value-peak_value)),
            equilibrium_residual=float(np.linalg.norm(l@vec(equilibrium))),
            trace_residual=float(np.linalg.norm(vec(np.eye(len(initial)))@l)),
            minimum_density_eigenvalue=float(min(np.linalg.eigvalsh(s.reshape(initial.shape,order='F')).min() for s in states)),
            max_hermiticity_error=float(max(np.linalg.norm(s.reshape(initial.shape,order='F')-s.reshape(initial.shape,order='F').conj().T) for s in states))))
        for escape in np.geomspace(.0001,100,81):
            value,_=mode.exit_state(escape)
            exits.append(dict(g_over_kappa=g,escape_over_kappa=escape,alignment=value,
                markov_alignment=mode.target*mode.markov_rate/(mode.markov_rate+escape)))
        for n in [8,12,16]:
            check=MemoryMode(g,levels=n)
            for escape in [.01,1.,100.]:
                value,state=check.exit_state(escape)
                convergence.append(dict(g_over_kappa=g,levels=n,escape_over_kappa=escape,
                    alignment=value,trace_error=float(abs(np.trace(state)-1)),
                    top_level_probability=float(state[n-1,n-1].real+state[-1,-1].real)))
    write_csv('alignment_memory_time.csv',rows);write_csv('alignment_memory_exit.csv',exits)
    write_csv('alignment_memory_convergence.csv',convergence)
    budget=[]
    for fraction in [0.,.1,.5,1.]:
        for exposure in np.linspace(0,6,121):
            budget.append(dict(polarizing_rate_fraction=fraction,exposure_over_T1=exposure,
                polarization=float(alignment_budget(fraction,1-fraction,.9,exposure))))
    write_csv('alignment_rate_budget.csv',budget)
    residual=max(abs(r['alignment']-next(q['alignment'] for q in convergence if q['levels']==16 and q['g_over_kappa']==r['g_over_kappa'] and q['escape_over_kappa']==r['escape_over_kappa'])) for r in convergence if r['levels']==12)
    hbar=1.054571817e-34;kb=1.380649e-23;electron_charge=1.602176634e-19
    nu=2*kb*300/hbar;kappa_si=nu/100
    scales=[dict(temperature_K=300,thermal_gap=2.,nu_s_inverse=nu,kappa_s_inverse=kappa_si,
        gap_meV=hbar*nu/electron_charge*1000,linewidth_meV=hbar*kappa_si/electron_charge*1000,
        g_over_kappa=r['g_over_kappa'],coupling_meV=hbar*r['g_over_kappa']*kappa_si/electron_charge*1000,
        integrated_deficit_ps=r['integrated_deficit_kappa']/kappa_si*1e12,
        peak_time_ps=r['peak_time_kappa']/kappa_si*1e12) for r in controls]
    write_csv('alignment_memory_physical_scales.csv',scales)
    table=['% Generated by scripts/alignment_memory.py; conditional input scales.',
           r'\begin{tabular}{ccc}',r'$g_c/\kappa$ & $\hbar g_c$ (meV) & $\tau_{\rm def}$ (ps)\\',r'\hline']
    table += [f"{r['g_over_kappa']:g} & {r['coupling_meV']:.5g} & {r['integrated_deficit_ps']:.6g}"+r'\\' for r in scales]
    table.append(r'\end{tabular}')
    (ROOT/'tables/alignment_memory_scales.tex').write_text('\n'.join(table)+'\n')
    summary=dict(status='Specified resonant spin-oscillator model, not a material fit',
        numerical_norm_estimator_seed=20261017,
        thermal_gap=2.,nu_over_kappa=100.,controls=controls,
        maximum_12_to_16_exit_difference=residual,
        approximations='Rotating-wave exchange and narrow-band constant Bose occupation; exact augmented GKSL evolution within oscillator truncation. No exact KMS or Gibbs claim for the interacting Hamiltonian; no material relaxation time assigned.',
        memory_time_over_inverse_kappa=2.,
        gibbs_preserving_alignment_bound=float(-np.expm1(-2.)),
        physical_scale_examples=scales,
        physical_spin='Pz=-n_z*alignment; longitudinal secular coupling omitted in this transverse-exchange benchmark',
        exit_protocol='Independent exponential active residence; not spin-selective escape or passive contact storage')
    (ROOT/'data/alignment_memory_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.8),layout='constrained')
    colors=['#217c70','#b64b5b','#77619e']
    for g,color in zip(couplings,colors):
        selected=[r for r in rows if r['g_over_kappa']==g]
        scale=min(MemoryMode(g).markov_rate,1.)
        axes[0].plot([r['time_kappa']*scale for r in selected],[r['alignment']/r['target'] for r in selected],color=color,label=f'{g:g}')
        selected=[r for r in exits if r['g_over_kappa']==g]
        axes[1].loglog([r['escape_over_kappa'] for r in selected],[r['alignment']/MemoryMode(g).target for r in selected],color=color)
        axes[1].loglog([r['escape_over_kappa'] for r in selected],[r['markov_alignment']/MemoryMode(g).target for r in selected],color=color,ls='--',lw=.8)
    for fraction in [.1,.5,1.]:
        selected=[r for r in budget if r['polarizing_rate_fraction']==fraction]
        axes[2].plot([r['exposure_over_T1'] for r in selected],[r['polarization']/.9 for r in selected],label=f'{fraction:g}')
    axes[0].set(xlabel=r'$t\min(\Gamma_{\rm M},\kappa)$',ylabel=r'Alignment / $P_{\rm th}$',title='(a) Resolved bath memory',xlim=(0,8))
    axes[0].legend(title=r'$g_c/\kappa$',frameon=False,fontsize=7)
    axes[0].axhline(1.,color='.6',ls='--',lw=.6,zorder=0)
    axes[0].axhline(1+np.exp(-2.),color='.4',ls=':',lw=.8,zorder=0)
    axes[0].set_ylim(0,1.18)
    axes[1].set(xlabel=r'Escape rate / $\kappa$',ylabel=r'Exit alignment / $P_{\rm th}$',title='(b) Finite active residence',xlim=(.0001,10.),ylim=(1e-6,1.3))
    axes[2].set(xlabel=r'Active exposure / $T_1$',ylabel=r'$P_z/P_{*,B}$',title='(c) Same total lifetime',xlim=(0,6),ylim=(0,1.05))
    axes[2].legend(title=r'$\Gamma_B/(\Gamma_B+\Gamma_u)$',frameon=False,
                   fontsize=7,loc='upper right',bbox_to_anchor=(1.,.86))
    fig.savefig(ROOT/'figures/fig_alignment_memory.pdf',metadata=METADATA)
    fig.savefig(ROOT/'figures/fig_alignment_memory.png',dpi=180)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
