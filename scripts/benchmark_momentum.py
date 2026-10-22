#!/usr/bin/env python3
"""Reproduce finite-q dc and matched longitudinal response, with checkpoints."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np
from momentum_transport import solve_momentum, spin_response
from junction_transport import Junction,ThermalBath,energy_grid
from reciprocal_device import ROOT, METADATA, plt

DATA = ROOT/'data/momentum'


def write_csv(name, rows):
    with (DATA/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def response_row(r):
    row = {k:v for k,v in r.items() if k != 'density' and not isinstance(v,complex)}
    for k in ['susceptibility','drain_spin_response','charge_response','particle_bath_response']:
        row[k+'_real'],row[k+'_imag'] = r[k].real,r[k].imag
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    DATA.mkdir(parents=True,exist_ok=True)
    checkpoint = ROOT/'build/momentum_checkpoint.json'
    checkpoint.parent.mkdir(exist_ok=True)
    fingerprint = {name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in
                   ['momentum_transport.py','junction_transport.py','benchmark_momentum.py']}
    cache = {}
    if args.resume and checkpoint.exists():
        old = json.loads(checkpoint.read_text())
        if old['fingerprint'] == fingerprint:
            cache = old['results']
    def record(key,value):
        cache[key] = value
        temporary = checkpoint.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(fingerprint=fingerprint,results=cache),allow_nan=False)+'\n')
        temporary.replace(checkpoint)
    base = Junction(sites=5)
    def system(model=base,sound=1.,resolution='medium',potentials=(1.4,.6)):
        step,bath_step,count = {'coarse':(.04,.2,15),'medium':(.02,.1,30),
                                'fine':(.01,.05,60),'tail':(.01,.05,80)}[resolution]
        return solve_momentum(model,ThermalBath.ohmic(bath_step,.5,count,.15),
                              energy_grid(-5,9,step),sound,potentials)
    steady = []
    for label,model,sound,potentials in [
        ('finite_q',base,1.,(1.4,.6)),('collective',base,np.inf,(1.4,.6)),
        ('short_wavelength',base,.5,(1.4,.6)),('long_wavelength',base,2.,(1.4,.6)),
        ('elastic',replace(base,eta=0),1.,(1.4,.6)),
        ('enantiomer',replace(base,chi=-1),1.,(1.4,.6)),
        ('reversed_flow',base,1.,(.6,1.4)),('equilibrium',base,1.,(1.,1.)),
        ('weak_contact',replace(base,contact_left=.7,contact_right=.7),1.,(1.4,.6)),
        ('strong_contact',replace(base,contact_left=1.4,contact_right=1.4),1.,(1.4,.6))]:
        for resolution in ['medium','fine']:
            key = label+'_'+resolution
            if key not in cache:
                start = time.monotonic()
                s = system(model,sound,resolution,potentials)
                dc = spin_response(s,0)
                spacing = s.energies[1]-s.energies[0]
                low = [spin_response(s,float(round(i*spacing,8))) for i in [1,2,3]]
                derivative = np.polynomial.polynomial.polyfit([r['omega']**2 for r in low],
                    [r['susceptibility'].imag/r['omega'] for r in low],2)[0]
                record(key,dict(check=label,resolution=resolution,sound_energy=None if np.isinf(sound) else sound,
                     sites=model.sites,eta=model.eta,contact=model.contact_left,
                     susceptibility_dc=dc['susceptibility'].real,
                     integrated_response_time=derivative/dc['susceptibility'].real,
                     low_frequency_continuity=max(r['continuity_norm'] for r in low),**s.observables()))
                print(key,cache[key]['net_spin_per_particle_right'],cache[key]['integrated_response_time'],
                      f'{time.monotonic()-start:.1f}s',flush=True)
            steady.append(cache[key])
            write_csv('steady.csv',steady)
    spectra = []
    for label,model,resolution in [('finite_q',base,'medium'),('finite_q',base,'fine'),
                                  ('elastic',replace(base,eta=0),'fine')]:
        s = system(model,1.,resolution)
        frequencies = sorted(set(np.round(np.arange(0,8.0001,.04),8))|{.02,.06})
        for i,w in enumerate(frequencies):
            key = f'{label}_{resolution}_w{w:.8f}'
            if key not in cache:
                record(key,dict(check=label,resolution=resolution,**response_row(spin_response(s,float(w)))))
            spectra.append(cache[key])
            if i%25 == 0:
                write_csv('response.csv',spectra)
                print(key,cache[key]['susceptibility_real'],flush=True)
        write_csv('response.csv',spectra)
    metadata = dict(status='synthetic finite-q Fock SCBA and consistent two-energy response; not a material fit',
                    model=asdict(base),phonon_mean='clamped to zero; Hartree diagram excluded in dc and response',
                    units='energy t; time hbar/t; particle flux t/hbar; spin flux hbar/2 times sigma flux',
                    source_hashes=fingerprint,steady_rows=len(steady),response_rows=len(spectra))
    (DATA/'parameters.json').write_text(json.dumps(metadata,indent=2)+'\n')
    render()


def render():
    from scipy.integrate import simpson
    with (DATA/'steady.csv').open() as stream:
        steady = list(csv.DictReader(stream))
    with (DATA/'response.csv').open() as stream:
        spectra = list(csv.DictReader(stream))
    step_rows,checks = [],{}
    for label,resolution in [('finite_q','medium'),('finite_q','fine'),('elastic','fine')]:
        rows = sorted([r for r in spectra if r['check']==label and r['resolution']==resolution],key=lambda r:float(r['omega']))
        w = np.array([float(r['omega']) for r in rows])
        chi = np.array([complex(float(r['susceptibility_real']),float(r['susceptibility_imag'])) for r in rows])
        dc = next(r for r in steady if r['check']==label and r['resolution']==resolution)
        slope = float(dc['integrated_response_time'])*float(dc['susceptibility_dc'])
        spectral = np.divide(chi.imag,w,out=np.full_like(w,slope),where=w>0)
        times = np.linspace(0,30,301)
        off = 2/np.pi*simpson(spectral[:,None]*np.cos(w[:,None]*times[None,:]),x=w,axis=0)
        for t,value in zip(times,off):
            step_rows.append(dict(check=label,resolution=resolution,time_hbar_over_t=t,
                                 spin_step_off_per_field=value,normalized_step_off=value/chi[0].real))
        checks[label+'_'+resolution] = dict(causal_dc_relative_error=float(abs(off[0]/chi[0].real-1)),
                                           endpoint_imaginary=float(chi[-1].imag))
    write_csv('relaxation.csv',step_rows)
    (DATA/'transform_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(2,2,figsize=(7.1,5.5),layout='constrained')
    labels = ['short_wavelength','finite_q','long_wavelength','collective']
    values = [next(r for r in steady if r['check']==label and r['resolution']=='fine') for label in labels]
    axes[0,0].bar(np.arange(4),[100*float(r['net_spin_per_particle_right']) for r in values],color='#287c83')
    axes[0,0].set(xticks=np.arange(4),xticklabels=['0.5','1','2','Uniform'],xlabel='Sound energy / t',
                  ylabel='Net drain spin / particle (%)',title='(a) Spatial bath and spin output')
    for label,color,ls in [('finite_q','#287c83','-'),('elastic','#ad3d38','--')]:
        rows = sorted([r for r in spectra if r['check']==label and r['resolution']=='fine'],key=lambda r:float(r['omega']))
        w = np.array([float(r['omega']) for r in rows]); chi = np.array([complex(float(r['susceptibility_real']),float(r['susceptibility_imag'])) for r in rows])
        axes[0,1].plot(w,chi.imag,color=color,ls=ls,label='Finite-q bath' if label=='finite_q' else 'Elastic control')
        curve = [r for r in step_rows if r['check']==label and r['resolution']=='fine']
        axes[1,0].plot([r['time_hbar_over_t'] for r in curve],[r['normalized_step_off'] for r in curve],color=color,ls=ls)
    axes[0,1].set(xlim=(0,3),xlabel=r'Probe energy $\hbar\omega/t$',ylabel=r'$t\,\mathrm{Im}\,\chi_{zz}$',title='(b) Matched longitudinal response')
    axes[0,1].legend(frameon=False,fontsize=8)
    axes[1,0].set(xlim=(0,20),xlabel=r'Time $t_{\rm obs}t/\hbar$',ylabel='Normalized spin after field removal',title='(c) Relaxation with contacts attached')
    values = [next(r for r in steady if r['check']==label and r['resolution']=='fine') for label in ['weak_contact','finite_q','strong_contact']]
    axes[1,1].plot([.7,1.,1.4],[float(r['integrated_response_time']) for r in values],'o-',color='#58559a')
    axes[1,1].set(xlabel='Contact hopping / t',ylabel=r'Integrated response time / $(\hbar/t)$',title='(d) Contact dependence of decay')
    (ROOT/'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures/fig_momentum_transport.pdf',metadata=METADATA)
    plt.close(fig)


if __name__ == '__main__':
    main()
