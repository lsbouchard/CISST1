"""Coherence-retaining molecular Fock SCBA with kinetic phonon feedback.

Energy is eV and time ps. This explicitly conditional molecular model is not
a film mobility or an absolute experimental-voltage prediction.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.signal import fftconvolve
from junction_transport import adjoint,hermitian,shifted,principal_value,hermitian_convolution
from sun_intersite_transport import HBAR,KB,SIGMA
from momentum_transport import pv


@dataclass
class VibronicBath:
    offsets: np.ndarray
    weights_eV2: np.ndarray
    spacing_eV: float
    temperature_K: float=300.
    retarded_form: str='hilbert'

    def __post_init__(self):
        self.offsets=np.asarray(self.offsets,int);self.weights_eV2=np.asarray(self.weights_eV2,float)
        if self.offsets.ndim!=1 or self.offsets.shape!=self.weights_eV2.shape or not len(self.offsets):
            raise ValueError('matching nonempty mode arrays required')
        if np.any(self.offsets<=0) or np.any(self.weights_eV2<0) or self.spacing_eV<=0 or self.temperature_K<=0:
            raise ValueError('positive energies/temperature and nonnegative weights required')
        if self.retarded_form not in {'hilbert','explicit'}:raise ValueError('unknown retarded Fock form')

    def explicit_retarded(self,gr,ga,gn,q,occupation):
        """Fock retarded/advanced formula retaining the Green-function real part.

        Sigma^r=(n+1)QGr(E-eps)Q+nQGr(E+eps)Q
        +PV[Q(Gn(E+eps)-Gn(E-eps))Q]-i/2 Q(Gn(E+eps)-Gn(E-eps))Q.
        This function is complex-linear for use with two-energy variations.
        """
        retarded=np.zeros_like(gr);advanced=np.zeros_like(ga);correction=np.zeros_like(gn)
        dispersive=np.zeros_like(gn)
        size=len(gn)
        if not hasattr(self,'_pv_difference_cache'):self._pv_difference_cache={}
        if size not in self._pv_difference_cache:
            index=np.arange(-size+1,size,dtype=float)
            def xlogx(x):
                out=np.zeros_like(x);mask=x!=0;out[mask]=x[mask]*np.log(abs(x[mask]));return out
            def kernel(x):return (xlogx(x+1)-2*xlogx(x)+xlogx(x-1))/(2*np.pi)
            value=sum(w*(kernel(index+o)-kernel(index-o)) for o,w in zip(self.offsets,self.weights_eV2))
            self._pv_difference_cache[size]=(value+value[::-1])/2
        even_kernel=self._pv_difference_cache[size]
        center=int(max(self.offsets))
        difference=np.zeros(2*center+1)
        np.add.at(difference,center-self.offsets,self.weights_eV2)
        np.add.at(difference,center+self.offsets,-self.weights_eV2)
        for operator,number in zip(q,occupation):
            kernel=np.zeros(2*center+1)
            np.add.at(kernel,center+self.offsets,self.weights_eV2*(number+1))
            np.add.at(kernel,center-self.offsets,self.weights_eV2*number)
            retarded+=operator@fftconvolve(gr,kernel[:,None,None],mode='same',axes=0)@operator
            advanced+=operator@fftconvolve(ga,kernel[:,None,None],mode='same',axes=0)@operator
            correction+=operator@fftconvolve(gn,difference[:,None,None],mode='same',axes=0)@operator
            # Apply the shifted PV kernel directly; truncating an intermediate
            # shifted Gn would break the exchange symmetry of this double integral.
            dispersive+=operator@fftconvolve(gn,even_kernel[:,None,None],mode='same',axes=0)@operator
        return retarded+dispersive-.5j*correction,advanced+dispersive+.5j*correction

    @property
    def energies(self):return self.offsets*self.spacing_eV

    @property
    def bose(self):return 1/np.expm1(self.energies/(KB*self.temperature_K))

    def self_energy(self,gn,gp,q,occupation,gr=None):
        """q: site-by-D-by-D Hermitian population operators; occupations site-by-mode."""
        inside=np.zeros_like(gn);outside=np.zeros_like(gp);center=int(max(self.offsets))
        for operator,number in zip(q,occupation):
            kernel=np.zeros(2*center+1)
            np.add.at(kernel,center-self.offsets,self.weights_eV2*(number+1))
            np.add.at(kernel,center+self.offsets,self.weights_eV2*number)
            inside+=operator@hermitian_convolution(gn,kernel)@operator
            outside+=operator@hermitian_convolution(gp,kernel[::-1])@operator
        gamma=hermitian(inside+outside)
        if self.retarded_form=='explicit':
            if gr is None:raise ValueError('explicit Fock form requires retarded G')
            sr,_=self.explicit_retarded(gr,adjoint(gr),gn,q,occupation)
            return hermitian(inside),hermitian(outside),sr
        return hermitian(inside),hermitian(outside),principal_value(gamma)-.5j*gamma

    def events(self,gn,gp,q,energy):
        """Spontaneous emission A and absorption B coefficients, each in ps^-1."""
        emission=[];absorption=[]
        for operator in q:
            projected=operator@gn@operator;a=[];b=[]
            for offset,weight in zip(self.offsets,self.weights_eV2):
                aa=np.einsum('eij,eji->e',shifted(projected,int(offset)),gp).real
                bb=np.einsum('eij,eji->e',projected,shifted(gp,int(offset))).real
                a.append(weight*np.trapezoid(aa,energy)/(2*np.pi*HBAR))
                b.append(weight*np.trapezoid(bb,energy)/(2*np.pi*HBAR))
            emission.append(a);absorption.append(b)
        a=np.array(emission);b=np.array(absorption)
        if min(a.min(),b.min()) < -1e-10:raise RuntimeError('negative phonon event coefficient')
        return np.maximum(a,0),np.maximum(b,0)

    def linear_self_energy(self,dgn,dgp,q,occupation,dgr=None,dga=None):
        """Complex-linear two-energy derivative; never Hermitian-project a response."""
        inside=np.zeros_like(dgn);outside=np.zeros_like(dgp);center=int(max(self.offsets))
        for operator,number in zip(q,occupation):
            kernel=np.zeros(2*center+1)
            np.add.at(kernel,center-self.offsets,self.weights_eV2*(number+1))
            np.add.at(kernel,center+self.offsets,self.weights_eV2*number)
            inside+=operator@fftconvolve(dgn,kernel[:,None,None],mode='same',axes=0)@operator
            outside+=operator@fftconvolve(dgp,kernel[::-1,None,None],mode='same',axes=0)@operator
        broadening=inside+outside;real=pv(broadening)
        if self.retarded_form=='explicit':
            if dgr is None or dga is None:raise ValueError('explicit vertex requires both G variations')
            dr,da=self.explicit_retarded(dgr,dga,dgn,q,occupation)
            return inside,outside,dr,da
        return inside,outside,real-.5j*broadening,real+.5j*broadening

    def occupation_derivative(self,gn,gp,q,dnumber,gr=None,ga=None):
        inside=np.zeros_like(gn);outside=np.zeros_like(gp);center=int(max(self.offsets))
        dr=np.zeros_like(gn);da=np.zeros_like(gp)
        for operator,dn in zip(q,dnumber):
            kernel=np.zeros(2*center+1)
            np.add.at(kernel,center-self.offsets,self.weights_eV2*dn)
            np.add.at(kernel,center+self.offsets,self.weights_eV2*dn)
            inside+=operator@hermitian_convolution(gn,kernel)@operator
            outside+=operator@hermitian_convolution(gp,kernel)@operator
            if self.retarded_form=='explicit':
                if gr is None or ga is None:raise ValueError('explicit occupation vertex requires G')
                dr+=operator@fftconvolve(gr,kernel[:,None,None],mode='same',axes=0)@operator
                da+=operator@fftconvolve(ga,kernel[:,None,None],mode='same',axes=0)@operator
        broadening=inside+outside;real=principal_value(broadening)
        if self.retarded_form=='explicit':return inside,outside,dr,da
        return inside,outside,real-.5j*broadening,real+.5j*broadening

    def event_derivatives(self,gn,gp,dgn,dgp,q,energy):
        emission=[];absorption=[]
        for operator in q:
            projected=operator@gn@operator;dp=operator@dgn@operator;a=[];b=[]
            for offset,weight in zip(self.offsets,self.weights_eV2):
                off=int(offset)
                aa=np.einsum('eij,eji->e',shifted(dp,off),gp)+np.einsum('eij,eji->e',shifted(projected,off),dgp)
                bb=np.einsum('eij,eji->e',dp,shifted(gp,off))+np.einsum('eij,eji->e',projected,shifted(dgp,off))
                a.append(weight*np.trapezoid(aa.real,energy)/(2*np.pi*HBAR))
                b.append(weight*np.trapezoid(bb.real,energy)/(2*np.pi*HBAR))
            emission.append(a);absorption.append(b)
        return np.array(emission),np.array(absorption)


def lead_terms(energies,q,gamma,mu,spin_bias=(0.,0.),axis=2,temperature=300):
    n=q.shape[-1]//2;s=np.kron(SIGMA[axis],np.eye(n))
    plus=(np.eye(2*n)+s)/2;minus=(np.eye(2*n)-s)/2
    inside=[];outside=[];widths=[]
    for operator,m,z in zip(q,mu,spin_bias):
        width=gamma*operator
        f=(expit((m+z/2-energies)/(KB*temperature))[:,None,None]*plus+
           expit((m-z/2-energies)/(KB*temperature))[:,None,None]*minus)
        inside.append(width@f);outside.append(width@(np.eye(2*n)-f));widths.append(width)
    return np.array(inside),np.array(outside),np.array(widths)


def solve(h,q,bath,energy,gamma=.03,mu=(.1,.1),spin_bias=(0.,0.),axis=2,
          feedback=False,escape_ps_inverse=0.,tolerance=2e-9,max_iter=500,
          occupation_tolerance=2e-5,max_outer=120,initial=None,progress=None,occupation_mixing=.3):
    """Zero coherent phonon displacement is clamped; only Fock dressing retained.

    Feedback uses dn/dt=(n+1)A-nB-kappa(n-nBose). Frequencies and mode shapes
    remain fixed. It is not a full retarded-phonon Dyson calculation.
    """
    h=np.asarray(h,complex);q=np.asarray(q,complex);energy=np.asarray(energy,float)
    d=len(h);de=energy[1]-energy[0]
    if h.shape!=(d,d) or d%2 or q.shape!=(2,d,d):raise ValueError('two spin-independent contacts on an even-dimensional space required')
    if not np.allclose(h,adjoint(h)) or not np.allclose(q,adjoint(q)) or not np.allclose(q.sum(axis=0),np.eye(d)):
        raise ValueError('Hermitian H and complementary population operators required')
    if np.linalg.eigvalsh(q).min() < -1e-10 or not np.allclose(np.diff(energy),de) or not np.isclose(de,bath.spacing_eV):
        raise ValueError('positive population operators and matching uniform energy grid required')
    if gamma<=0 or escape_ps_inverse<0:raise ValueError('positive contact broadening and nonnegative phonon escape required')
    if not 0<occupation_mixing<=1:raise ValueError('occupation mixing must lie in (0,1]')
    li,lo,width=lead_terms(energy,q,gamma,mu,spin_bias,axis,bath.temperature_K)
    shape=(len(energy),d,d)
    si,so,sr=(np.zeros(shape,complex) for _ in range(3))
    number=np.tile(bath.bose,(2,1))
    if initial is not None:
        si,so,sr=(initial[k].copy() for k in ['si','so','sr'])
        if feedback:number=initial['occupation'].copy()
    history=[];total_iterations=0
    for outer in range(max_outer if feedback else 1):
        for iteration in range(max_iter):
            gr=np.linalg.inv(energy[:,None,None]*np.eye(d)-h+.5j*width.sum(axis=0)-sr)
            gn=hermitian(gr@(li.sum(axis=0)+si)@adjoint(gr))
            gp=hermitian(gr@(lo.sum(axis=0)+so)@adjoint(gr))
            ni,no,nr=bath.self_energy(gn,gp,q,number,gr=gr)
            residual=max(np.max(abs(ni-si)),np.max(abs(no-so)),np.max(abs(nr-sr)))
            if residual<tolerance:break
            si,so,sr=(old+.35*(new-old) for old,new in [(si,ni),(so,no),(sr,nr)])
        else:raise RuntimeError(f'electronic SCBA did not converge: {residual:g} eV')
        total_iterations+=iteration+1
        a,b=bath.events(gn,gp,q,energy)
        balance=(number+1)*a-number*b-escape_ps_inverse*(number-bath.bose)
        denom=b-a+escape_ps_inverse
        active=(a+b+escape_ps_inverse)>1e-12
        if feedback and np.any(denom[active]<=0):raise RuntimeError('driven phonon instability: no finite steady occupation')
        target=np.where(active,(a+escape_ps_inverse*bath.bose)/np.where(denom!=0,denom,1),bath.bose)
        error=float(np.max(abs(target-number)/(1+number))) if feedback else 0.
        history.append(dict(outer=outer,electronic_iterations=iteration+1,residual_eV=float(residual),
                            occupation_relative_change=error,phonon_balance_ps_inverse=float(np.max(abs(balance)))))
        if progress is not None:progress(dict(history[-1]))
        if not feedback or error<occupation_tolerance:break
        number+=occupation_mixing*(target-number)
    else:raise RuntimeError(f'phonon feedback did not converge: {error:g}')
    integrate=lambda x:np.trapezoid(x,energy,axis=0)/(2*np.pi)
    currents=[];spin_currents=[];energy_currents=[]
    for i in range(2):
        collision=li[i]@gp-lo[i]@gn
        currents.append(float(np.trace(integrate(collision)).real/HBAR))
        spin_currents.append([float(np.trace(np.kron(s,np.eye(d//2))@integrate(collision)).real/HBAR) for s in SIGMA])
        energy_currents.append(float(np.trapezoid(energy*np.trace(collision,axis1=1,axis2=2).real,energy)/(2*np.pi*HBAR)))
    heat=float(np.sum(bath.energies*((number+1)*a-number*b)))
    density=integrate(gn)
    report=dict(particle_into_device_per_ps=currents,lead_pauli_spin_into_device_per_ps=spin_currents,
                energy_into_device_eV_ps=energy_currents,energy_to_phonons_eV_ps=heat,
                charge_balance_per_ps=float(sum(currents)),energy_balance_eV_ps=float(sum(energy_currents)-heat),
                spectral_weight_error=float(np.linalg.norm(integrate(gn+gp)-np.eye(d),2)),
                minimum_occupied_density_eigenvalue=float(np.linalg.eigvalsh(density).min()),
                maximum_occupied_density_eigenvalue=float(np.linalg.eigvalsh(density).max()),
                electronic_iterations=total_iterations,history=history,
                occupation_max=float(number.max()),phonon_net_balance_ps_inverse=float(np.max(abs(balance))),
                occupations_unconstrained_by_electrons=int(np.count_nonzero(~active)),
                feedback=feedback,phonon_escape_ps_inverse=escape_ps_inverse)
    return dict(report=report,gr=gr,gn=gn,gp=gp,si=si,so=so,sr=sr,density=density,
                occupation=number,emission=a,absorption=b,energy=energy)


def spin_response(solution,h,q,spin,bath,gamma,mu,omega,tolerance=1e-10,max_iter=500):
    """Vertex-consistent response to delta H=-h_probe*(2S/hbar)/2.

    omega is hbar times angular frequency, in eV. Phonon occupations and
    their propagators are held fixed during this probe. No intrinsic T1 is
    identified with the contacted finite-device susceptibility.
    """
    energy=solution['energy'];de=energy[1]-energy[0];offset=int(round(omega/de));d=len(h)
    if omega<0 or not np.isclose(offset*de,omega):raise ValueError('nonnegative grid-multiple probe energy required')
    pad=lambda a:np.pad(a,((offset,offset),(0,0),(0,0)))
    grid=energy[0]+de*np.arange(-offset,len(energy)+offset)
    gn,gp=pad(solution['gn']),pad(solution['gp']);si,so=pad(solution['si']),pad(solution['so'])
    sr=pad(solution['sr']) if bath.retarded_form=='explicit' else pv(si+so)-.5j*(si+so)
    li,_,width=lead_terms(grid,q,gamma,mu,temperature=bath.temperature_K)
    lead_r=-.5j*width;gr=np.linalg.inv(grid[:,None,None]*np.eye(d)-h-lead_r.sum(axis=0)-sr);ga=adjoint(gr)
    grplus=np.linalg.inv((grid+omega)[:,None,None]*np.eye(d)-h-lead_r.sum(axis=0)-shifted(sr,offset));gaplus=adjoint(grplus)
    gnplus,gpplus=shifted(gn,offset),shifted(gp,offset)
    di,do,dr,da=(np.zeros_like(gn) for _ in range(4));drive=-spin/2
    for iteration in range(max_iter):
        vr,va=drive+dr,drive+da
        dgr=grplus@vr@gr;dga=gaplus@va@ga
        dgn=grplus@vr@gn+gnplus@va@ga+grplus@di@ga
        dgp=grplus@vr@gp+gpplus@va@ga+grplus@do@ga
        ni,no,nr,na=bath.linear_self_energy(dgn,dgp,q,solution['occupation'],dgr=dgr,dga=dga)
        residual=max(np.max(abs(new-old)) for new,old in zip((ni,no,nr,na),(di,do,dr,da)))
        if residual<tolerance:break
        di,do,dr,da=(old+.4*(new-old) for old,new in zip((di,do,dr,da),(ni,no,nr,na)))
    else:raise RuntimeError(f'spin response did not converge: {residual:g}')
    integrate=lambda a:np.trapezoid(a,grid,axis=0)/(2*np.pi)
    density=integrate(dgn);contacts=[]
    for i in range(2):
        collision=-1j*(lead_r[i]@dgn-dgn@adjoint(lead_r[i])+shifted(li[i],offset)@dga-dgr@li[i])
        contacts.append(integrate(collision))
    collision=-1j*(shifted(sr,offset)@dgn+dr@gn-dgn@adjoint(sr)-gnplus@da+
                    shifted(si,offset)@dga+di@ga-dgr@si-grplus@di)
    phonon=integrate(collision)
    commutator=-1j*(h@density-density@h+drive@solution['density']-solution['density']@drive)
    residual_matrix=-1j*omega*density-commutator-sum(contacts)-phonon
    chi=complex(np.trace(spin@density))
    return dict(probe_energy_eV=float(omega),angular_frequency_ps_inverse=float(omega/HBAR),
                susceptibility_real_per_eV=chi.real,susceptibility_imag_per_eV=chi.imag,
                continuity_norm=float(np.linalg.norm(residual_matrix)),
                phonon_charge_response=complex(np.trace(phonon)),iterations=iteration+1,residual=float(residual))


def dc_response(solution,h,q,bath,gamma,mu,charge_direction=(.5,-.5),
                spin_direction=(0.,0.),axis=2,feedback=False,escape=0.,tolerance=2e-11,max_iter=800):
    """Full DC derivative of the electronic SCBA and kinetic occupations.

    Directions are chemical-potential derivatives, dimensionless. The spin
    direction differentiates mu_up-mu_down, not half that splitting.
    """
    energy=solution['energy'];d=len(h);gr=solution['gr'];ga=adjoint(gr)
    gn,gp=solution['gn'],solution['gp'];number=solution['occupation']
    li,lo,_=lead_terms(energy,q,gamma,mu,temperature=bath.temperature_K)
    s=np.kron(SIGMA[axis],np.eye(d//2));dli=[]
    for operator,m,dc,ds in zip(q,mu,charge_direction,spin_direction):
        f=expit((m-energy)/(KB*bath.temperature_K));slope=f*(1-f)/(KB*bath.temperature_K)
        dli.append(slope[:,None,None]*(gamma*operator@(dc*np.eye(d)+ds*s/2)))
    dli=np.array(dli)
    di,do,dr,da=(np.zeros_like(gn) for _ in range(4));dn=np.zeros_like(number)
    damping=solution['absorption']-solution['emission']+escape
    active=(solution['absorption']+solution['emission']+escape)>1e-12
    if feedback and np.any(damping[active]<=0):raise RuntimeError('unstable occupation Jacobian')
    for iteration in range(max_iter):
        dgn=hermitian(gr@dr@gn+gn@da@ga+gr@(di+dli.sum(axis=0))@ga)
        dgp=hermitian(gr@dr@gp+gp@da@ga+gr@(do-dli.sum(axis=0))@ga)
        dgr=gr@dr@gr;dga=ga@da@ga
        new=bath.linear_self_energy(dgn,dgp,q,number,dgr=dgr,dga=dga)
        if feedback:
            ea,eb=bath.event_derivatives(gn,gp,dgn,dgp,q,energy)
            target=np.where(active,((number+1)*ea-number*eb)/np.where(damping!=0,damping,1),0.)
            correction=bath.occupation_derivative(gn,gp,q,target,gr=gr,ga=ga)
            new=tuple(a+b for a,b in zip(new,correction))
        else:target=np.zeros_like(dn)
        residual=max(np.max(abs(a-b)) for a,b in zip(new,(di,do,dr,da)))
        nresidual=float(np.max(abs(target-dn)))
        if residual<tolerance and nresidual<100*tolerance:break
        di,do,dr,da=(old+.3*(n-old) for old,n in zip((di,do,dr,da),new))
        dn+=.3*(target-dn)
    else:raise RuntimeError(f'DC vertex failed: electronic {residual:g}, occupation {nresidual:g}')
    integrate=lambda a:np.trapezoid(a,energy,axis=0)/(2*np.pi)
    current=[];spins=[]
    for i in range(2):
        collision=dli[i]@(gn+gp)+li[i]@dgp-lo[i]@dgn
        current.append(float(np.trace(integrate(collision)).real/HBAR))
        spins.append([float(np.trace(np.kron(a,np.eye(d//2))@integrate(collision)).real/HBAR) for a in SIGMA])
    return dict(current_per_ps_eV=current,spin_current_per_ps_eV=spins,density=integrate(dgn),
                occupation_derivative=dn,iterations=iteration+1,residual=float(residual),occupation_residual=nresidual)
