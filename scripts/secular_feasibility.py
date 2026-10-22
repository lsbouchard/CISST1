#!/usr/bin/env python3
"""Energy-resolved, single-carrier weak-contact limit of the same SOC bath.

Keep each exact Kramers pair as a 2x2 density block; secularize only between
distinct orbital energies. Spin maps, physical-spin projections, detailed
balance, and the decay matrix all follow from the channel Hamiltonian.
This is not an approximation for the broad-contact coherent benchmark.
"""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from junction_transport import Junction
from hahn_transport import SX,SY,SZ
from scan_transport_feasibility import HBAR_EV_PS,KB_EV_K

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/transport_feasibility'
PAULI=np.array([SX,SY,SZ])


def construct(sites=65,family='compact',noise=.05,soc=.05,t_eV=.1,contact=.0):
    a,pitch,radius=(.4,3.2,.7*3.2/(2*np.pi)) if family=='compact' else (.5,246.,41.)
    b=pitch/(2*np.pi); step=a/b; ratio=radius/b
    temperature=300*KB_EV_K/t_eV
    sound=HBAR_EV_PS*2/b/t_eV
    debye=HBAR_EV_PS*2*np.pi/a/t_eV
    cutoff=debye/6
    # Same integrated Ohmic covariance used in the finite-q SCBA runs.
    from feasibility_transport import continuum_bath
    bath=continuum_bath(.01,cutoff,temperature,sound,(sites-1)*step)
    variance=np.dot(bath.weights,2*bath.occupations+1)
    factor=step*np.sqrt(np.cos(step/2)**2+ratio**2)/2
    m=Junction(sites=sites,step=step,pitch_ratio=ratio,zeta=soc/factor,
               eta=noise/(factor*np.sqrt(variance)))
    H,M=m.operators()
    energies,vectors=eigh(H)
    energies=energies[::2]
    pairs=[]
    for n in range(sites):
        first=vectors[:,2*n]
        partner=(np.kron(np.eye(sites),1j*SY)@first.conj())
        pairs.append(np.column_stack([first,partner]))
    V=np.array(pairs)
    gram=V.transpose(1,0,2).reshape(2*sites,2*sites)
    assert np.linalg.norm(gram.conj().T@gram-np.eye(2*sites))<1e-10
    Vsite=V.reshape(sites,sites,2,2)
    hopping=np.array([M[2*j:2*j+2,2*j+2:2*j+4] for j in range(sites-1)])
    coordinates=(np.arange(sites-1)-(sites-2)/2)*step
    spin=np.kron(np.eye(sites),SZ)
    z=np.array([[.5*np.trace(sigma@(v.conj().T@spin@v)).real for sigma in PAULI] for v in V])
    population=np.zeros((sites,sites)); generator=np.zeros((3*sites,3*sites))
    quaternion_error=0.; rates=[]
    for lower in range(sites):
        for upper in range(lower+1,sites):
            gap=energies[upper]-energies[lower]
            if gap>debye:
                break
            va,vb=Vsite[lower],Vsite[upper]
            bonds=np.einsum('jri,jrs,jsl->jil',va[:-1].conj(),hopping,vb[1:])
            bonds+=np.einsum('jri,jrs,jsl->jil',va[1:].conj(),hopping.conj().transpose(0,2,1),vb[:-1])
            phase=gap/sound*coordinates
            blocks=[np.einsum('j,jil->il',f,bonds) for f in [np.cos(phase),np.sin(phase)]]
            n=1/np.expm1(gap/temperature)
            density=gap*np.exp(-gap/cutoff)/cutoff**2
            for dest,source,weight,matrices in [(lower,upper,density*(n+1),blocks),
                                               (upper,lower,density*n,[x.conj().T for x in blocks])]:
                strength=0.; transfer=np.zeros((3,3))
                for block in matrices:
                    norm=np.trace(block.conj().T@block).real/2
                    quaternion_error=max(quaternion_error,float(np.linalg.norm(block.conj().T@block-norm*np.eye(2))))
                    strength+=weight*norm
                    for i,si in enumerate(PAULI):
                        for j,sj in enumerate(PAULI):
                            transfer[i,j]+=weight*np.trace(si@block@sj@block.conj().T).real/2
                population[dest,source]+=strength
                population[source,source]-=strength
                generator[3*dest:3*dest+3,3*source:3*source+3]+=transfer
                generator[3*source:3*source+3,3*source:3*source+3]-=strength*np.eye(3)
                rates.append(strength)
    p=np.exp(-(energies-energies[0])/temperature);p/=p.sum()
    scale=np.repeat(np.sqrt(p),3)
    A=-generator*scale[None,:]/scale[:,None]
    symmetry=np.linalg.norm(A-A.T)
    assert symmetry<1e-10
    endpoint=np.array([np.sum(abs(v[:2])**2,axis=0).mean()+np.sum(abs(v[-2:])**2,axis=0).mean() for v in V])
    gamma=contact**2*np.sqrt(np.maximum(16-(energies-2)**2,0))/4*endpoint
    A+=np.diag(np.repeat(gamma,3))
    eig,u=eigh((A+A.T)/2)
    y=(np.sqrt(p)[:,None]*z).ravel()
    weights=(u.T@y)**2/np.dot(y,y)
    threshold=max(max(abs(eig))*1e-10,1e-16)
    zero=eig<threshold
    plateau=float(weights[zero].sum())
    finite=float(np.sum(weights[~zero]/eig[~zero])*HBAR_EV_PS/t_eV)
    tau=finite if plateau<1e-7 else None
    decay_ps=eig*t_eV/HBAR_EV_PS
    e_time=None
    if plateau<np.exp(-1):
        positive=decay_ps[~zero]
        low=np.log(1/max(positive))-20
        high=np.log(1/min(positive))+20
        e_time=float(np.exp(brentq(lambda x:np.dot(weights,np.exp(-np.maximum(decay_ps,0)*np.exp(x)))-np.exp(-1),low,high)))
    result=dict(sites=sites,family=family,axial_length_nm=(sites-1)*a,noise_rms_meV=noise*t_eV*1000,
                soc_meV=soc*t_eV*1000,contact_ratio=contact,t_eV=t_eV,
                integrated_time_ps=tau,unresolved_or_nondecaying_spin_weight=plateau,
                decay_zero_threshold=float(threshold),
                e_fold_time_ps=e_time,projected_spin_weight=float(np.dot(y,y)),
                min_orbital_gap_meV=float(min(np.diff(energies))*t_eV*1000),
                maximum_out_rate_meV=float(max(-np.diag(population))*t_eV*1000),
                max_rate_over_min_gap=float(max(-np.diag(population))/min(np.diff(energies))),
                max_contact_rate_over_min_gap=float(max(gamma)/min(np.diff(energies))),
                unital_block_error=quaternion_error,detailed_balance_error=float(np.linalg.norm(population@p)),
                symmetry_error=float(symmetry),minimum_decay_eigenvalue=float(min(eig)),
                active_directed_transitions=len(rates),predicted_dc_polarization=0.)
    return result,eig*t_eV/HBAR_EV_PS,weights


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    rows=[];curves=[];spectra=[]
    for family in ['compact','polymer_geometry']:
        for sites,soc in [(17,.05),(65,.01),(65,.05),(65,.2),(129,.01),(129,.05),(129,.2)]:
            row,eig,weights=construct(sites,family,noise=.001,soc=soc)
            rows.append(row)
            spectra.extend(dict(family=family,sites=sites,soc_meV=row['soc_meV'],rate_per_ps=float(rate),weight=float(weight)) for rate,weight in zip(eig,weights))
            print(row,flush=True)
            if row['integrated_time_ps'] is not None:
                for target in [70.,400.]:
                    factor=np.sqrt(row['integrated_time_ps']/target)
                    fitted=dict(row,target_time_ps=target,noise_needed_meV=row['noise_rms_meV']*factor,
                                fitted_max_rate_over_min_gap=row['max_rate_over_min_gap']*factor**2,
                                status='bath amplitude calibrated to an integrated decay, not a prediction of a Hanle lifetime')
                    rows.append(fitted)
                    for time in [0.,target/4,target,3*target,10*target]:
                        curves.append(dict(family=family,sites=sites,soc_meV=row['soc_meV'],target_ps=target,time_ps=time,
                                           normalized_spin=float(np.dot(weights,np.exp(-eig*factor**2*time)))))
    # Short polymer-geometry chain has no one-phonon interlevel transitions in
    # this acoustic band. Its contact-attached time can be matched analytically.
    contact_rows=[]
    reference,_,_=construct(17,'polymer_geometry',noise=.001,contact=.05)
    for target in [70.,400.]:
        contact=.05*np.sqrt(reference['integrated_time_ps']/target)
        fitted,_,_=construct(17,'polymer_geometry',noise=.001,contact=contact)
        fitted.update(target_ps=target,contact_meV=100*contact,
                      status='matched contact-attached integrated time; not a Hanle forward fit or bulk T1')
        contact_rows.append(fitted)
    with (DATA/'secular_contacts.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(contact_rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(contact_rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    for name,data,columns in [('secular_scan.csv',rows,fields),('secular_dynamics.csv',curves,list(curves[0]) if curves else []),
                              ('secular_spectra.csv',spectra,list(spectra[0]))]:
        with (DATA/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
            writer.writeheader();writer.writerows(data)
    (DATA/'secular_scope.json').write_text(json.dumps(dict(
        approximation='dilute Born-Markov, inter-orbital secular, exact intra-Kramers blocks; fixed thermal bath',
        not_claimed='No finite-bias coherent correction, forward Hanle voltage, or material fit.',
        polarization='All scalar injections and exits preserve p_a I_2/2, because each TR-even Kramers block is proportional to a unitary.',
        prepared_decay='Canonical p_a times projected physical longitudinal spin; slow-sector autocorrelation, not total local-field susceptibility.',
        amplitude_fit='Scales all phonon rates by eta^2. A small fitted rate/gap is needed for the secular approximation.',
        zero_modes='Eigenvalues below the recorded threshold are unresolved or zero. Except for gap-isolated levels, this classification does not prove an exactly conserved mode.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':
    main()
