#!/usr/bin/env python3
"""Validate and render stored finite-q calculations; compute independent controls."""
from dataclasses import replace
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from momentum_transport import solve_momentum,spin_response
from momentum_scattering import scattering,born_ground
from junction_transport import Junction,ThermalBath,energy_grid
from reciprocal_device import ROOT

DATA = ROOT/'data/momentum'


def write(name,rows):
    with (DATA/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def rows(name):
    with (DATA/name).open() as stream:
        return list(csv.DictReader(stream))


def controls():
    reference = Junction(sites=5)
    values = []
    for label,model,sound,de,dw,count,window in [
        ('ultrafine',reference,1.,.005,.025,120,(-5,9)),
        ('phonon_tail',reference,1.,.01,.05,80,(-5,9)),
        ('electronic_window',reference,1.,.01,.05,60,(-7,11)),
        ('reversed_sign_ultrafine',reference,.5,.005,.025,120,(-5,9)),
        ('weak_contact_ultrafine',replace(reference,contact_left=.7,contact_right=.7),1.,.005,.025,120,(-5,9))]:
        s = solve_momentum(model,ThermalBath.ohmic(dw,.5,count,.15),energy_grid(*window,de),sound)
        dc = spin_response(s,0)
        low = [spin_response(s,i*de) for i in [1,2,3]]
        derivative = np.polynomial.polynomial.polyfit([r['omega']**2 for r in low],
                [r['susceptibility'].imag/r['omega'] for r in low],2)[0]
        value = dict(check=label,energy_step=de,phonon_step=dw,phonon_max=dw*count,
                     window_low=window[0],window_high=window[1],susceptibility_dc=dc['susceptibility'].real,
                     integrated_response_time=derivative/dc['susceptibility'].real,**s.observables())
        values.append(value); write('additional_controls.csv',values)
        print(label,value['net_spin_per_particle_right'],value['integrated_response_time'],flush=True)
    values = []
    for eta in [.08,.04,.02]:
        model = Junction(sites=3,eta=eta,contact_left=1.4,contact_right=1.4)
        exact = scattering(model,states=4)
        coarse = scattering(model,states=3)
        values.append(dict(eta=eta,transmission=exact['transmission'],spin_numerator=exact['spin_numerator'],
                     polarization=exact['polarization'],unitarity_error=exact['unitarity_error'],
                     ground_Born_error=float(np.linalg.norm(exact['ground_retarded']-born_ground(model))),
                     phonon_truncation_difference=abs(exact['transmission']-coarse['transmission'])))
    write('independent_scattering.csv',values)
    small_noise()


def small_noise():
    values = []
    for eta in [0.,.02,.04,.08]:
        s = solve_momentum(Junction(sites=5,eta=eta))
        dc = spin_response(s,0)
        low = [spin_response(s,w) for w in [.02,.04,.06]]
        derivative = np.polynomial.polynomial.polyfit([r['omega']**2 for r in low],
                  [r['susceptibility'].imag/r['omega'] for r in low],2)[0]
        values.append(dict(eta=eta,net_spin_per_particle=s.observables()['net_spin_per_particle_right'],
                           integrated_response_time=derivative/dc['susceptibility'].real,
                           susceptibility_dc=dc['susceptibility'].real))
    write('small_noise.csv',values)


def validate(fresh=True):
    metadata = json.loads((DATA/'parameters.json').read_text())
    for name,digest in metadata['source_hashes'].items():
        assert hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()==digest,name
    steady = rows('steady.csv'); spectra = rows('response.csv'); decay = rows('relaxation.csv')
    assert len(steady)==20 and len(spectra)==609 and len(decay)==903
    lookup = {(r['check'],r['resolution']):r for r in steady}
    f = lambda row,key:float(row[key])
    for r in steady:
        for key,tolerance in [('charge_balance_relative',1e-8),('event_energy_balance',1e-8),
                              ('spin_balance',1e-10),('spectral_sumrule_error',.003),
                              ('occupied_empty_identity_error',1e-10),('low_frequency_continuity',1e-8)]:
            assert abs(f(r,key))<tolerance,(r['check'],key,r[key])
        assert 0<=f(r,'density_min_eigenvalue')<=f(r,'density_max_eigenvalue')<=1
    fine = lookup['finite_q','fine']
    for r in spectra:
        assert f(r,'continuity_norm')<1e-8
        assert abs(complex(f(r,'particle_bath_response_real'),f(r,'particle_bath_response_imag')))<2e-7
        assert f(r,'residual')<1e-9
    chi = lambda r:complex(f(r,'susceptibility_real'),f(r,'susceptibility_imag'))
    pairs = {res:[r for r in spectra if r['check']=='finite_q' and r['resolution']==res] for res in ['medium','fine']}
    assert [r['omega'] for r in pairs['medium']]==[r['omega'] for r in pairs['fine']]
    difference = max(abs(chi(a)-chi(b)) for a,b in zip(pairs['medium'],pairs['fine']))/f(fine,'susceptibility_dc')
    assert difference<.01,difference
    curves = {res:np.array([f(r,'normalized_step_off') for r in decay if r['check']=='finite_q' and r['resolution']==res]) for res in ['medium','fine']}
    assert max(abs(curves['medium']-curves['fine']))<.01
    transforms = json.loads((DATA/'transform_checks.json').read_text())
    assert max(r['causal_dc_relative_error'] for r in transforms.values())<.005,transforms
    for label in ['finite_q','collective','short_wavelength','long_wavelength','weak_contact','strong_contact']:
        a,b = lookup[label,'medium'],lookup[label,'fine']
        assert abs(f(a,'net_spin_per_particle_right')/f(b,'net_spin_per_particle_right')-1)<.01
        assert abs(f(a,'integrated_response_time')/f(b,'integrated_response_time')-1)<.01
    assert abs(f(lookup['equilibrium','fine'],'particle_into_right'))<1e-10
    assert abs(f(lookup['equilibrium','fine'],'spin_sigma_into_right'))<1e-10
    assert abs(f(lookup['elastic','fine'],'net_spin_per_particle_right'))<1e-12
    np.testing.assert_allclose(f(lookup['enantiomer','fine'],'net_spin_per_particle_right'),-f(fine,'net_spin_per_particle_right'),atol=1e-12)
    np.testing.assert_allclose(f(lookup['reversed_flow','fine'],'net_spin_per_particle_left'),-f(fine,'net_spin_per_particle_right'),atol=1e-12)
    extras = rows('additional_controls.csv')
    assert len(extras)==5
    for r in extras:
        base = lookup[{'reversed_sign_ultrafine':'short_wavelength','weak_contact_ultrafine':'weak_contact'}.get(r['check'],'finite_q'),'fine']
        assert abs(f(r,'net_spin_per_particle_right')/f(base,'net_spin_per_particle_right')-1)<.02
        assert abs(f(r,'integrated_response_time')/f(base,'integrated_response_time')-1)<.01
    exact = rows('independent_scattering.csv')
    assert len(exact)==3 and max(f(r,'unitarity_error') for r in exact)<1e-12
    assert f(exact[0],'ground_Born_error')/f(exact[1],'ground_Born_error')>14
    assert f(exact[1],'ground_Born_error')/f(exact[2],'ground_Born_error')>14
    noise = rows('small_noise.csv')
    assert len(noise)==4
    assert abs(f(noise[2],'net_spin_per_particle')/f(noise[1],'net_spin_per_particle')-4)<.03
    assert abs((f(noise[2],'integrated_response_time')-f(noise[0],'integrated_response_time'))/
               (f(noise[1],'integrated_response_time')-f(noise[0],'integrated_response_time'))-4)<.03
    if fresh:
        solution = solve_momentum()
        np.testing.assert_allclose(solution.observables()['net_spin_per_particle_right'],f(lookup['finite_q','medium'],'net_spin_per_particle_right'),atol=1e-12)
        check = spin_response(solution,.1)
        assert check['continuity_norm']<1e-8
    print(json.dumps(dict(response_grid_max_scaled_difference=difference,
               decay_grid_max_difference=float(max(abs(curves['medium']-curves['fine']))),
               transform_checks=transforms,matched_time_hbar_over_t=f(fine,'integrated_response_time'),
               net_spin_percent=100*f(fine,'net_spin_per_particle_right')),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calculate-controls',action='store_true')
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--small-noise',action='store_true')
    args = parser.parse_args()
    if args.small_noise:
        small_noise()
    elif args.calculate_controls:
        controls()
    else:
        if args.render:
            from benchmark_momentum import render
            render()
        validate(fresh=not args.quick)
