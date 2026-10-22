#!/usr/bin/env python3
"""Resolved contact sweep for Fig. 9(d), using the matched SCBA response."""
import argparse
import csv
import hashlib
import json
import time
from dataclasses import replace
import numpy as np
from junction_transport import Junction, ThermalBath, energy_grid
from momentum_transport import solve_momentum, spin_response
from reciprocal_device import ROOT

DATA = ROOT / 'data/momentum'
GRID = np.round(np.linspace(.7, 1.4, 15), 8)


def fingerprint():
    return {name: hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
            for name in ['junction_transport.py', 'momentum_transport.py',
                         'hahn_transport.py', 'contact_sweep.py']}


def calculate_point(contact, resolution):
    de, dw, count = {'medium': (.02, .1, 30), 'fine': (.01, .05, 60)}[resolution]
    model = replace(Junction(sites=5), contact_left=contact, contact_right=contact)
    solution = solve_momentum(model, ThermalBath.ohmic(dw, .5, count, .15),
                              energy_grid(-5, 9, de), 1., (1.4, .6))
    dc = spin_response(solution, 0)
    spacing = solution.energies[1] - solution.energies[0]
    low = [spin_response(solution, float(round(i*spacing, 8))) for i in (1, 2, 3)]
    slope = np.polynomial.polynomial.polyfit(
        [r['omega']**2 for r in low],
        [r['susceptibility'].imag/r['omega'] for r in low], 2)[0]
    row = dict(contact=float(contact), resolution=resolution,
               energy_step=de, phonon_step=dw, phonon_max=dw*count,
               susceptibility_dc=dc['susceptibility'].real,
               integrated_response_time=float(slope/dc['susceptibility'].real),
               response_residual=max(r['residual'] for r in [dc, *low]),
               low_frequency_continuity=max(r['continuity_norm'] for r in [dc, *low]),
               **solution.observables())
    check_point(row)
    return row


def check_point(row):
    for key, threshold in [('charge_balance_relative', 1e-8),
                           ('event_energy_balance', 1e-8), ('spin_balance', 1e-10),
                           ('spectral_sumrule_error', .003),
                           ('occupied_empty_identity_error', 1e-10),
                           ('low_frequency_continuity', 1e-8),
                           ('response_residual', 1e-9)]:
        assert abs(float(row[key])) < threshold, (row['contact'], key, row[key])
    assert 0 <= float(row['density_min_eigenvalue']) <= float(row['density_max_eigenvalue']) <= 1
    assert float(row['susceptibility_dc']) > 0
    assert float(row['integrated_response_time']) > 0


def read_rows():
    with (DATA/'contact_sweep.csv').open() as stream:
        return list(csv.DictReader(stream))


def validate():
    metadata = json.loads((DATA/'contact_sweep_parameters.json').read_text())
    assert metadata['source_hashes'] == fingerprint(), 'contact sweep source has changed'
    rows = read_rows()
    assert len(rows) == 30
    lookup = {(float(r['contact']), r['resolution']): r for r in rows}
    differences = []
    for contact in GRID:
        for resolution in ('medium', 'fine'):
            check_point(lookup[contact, resolution])
        medium = float(lookup[contact, 'medium']['integrated_response_time'])
        fine = float(lookup[contact, 'fine']['integrated_response_time'])
        differences.append(abs(medium/fine-1))
    assert max(differences) < .01, differences
    # Recomputed anchor points must agree with the original stored calculation.
    with (DATA/'steady.csv').open() as stream:
        anchors = list(csv.DictReader(stream))
    for label, contact in [('weak_contact', .7), ('finite_q', 1.), ('strong_contact', 1.4)]:
        for resolution in ('medium', 'fine'):
            old = next(r for r in anchors if r['check'] == label and r['resolution'] == resolution)
            new = lookup[contact, resolution]
            for key in ('integrated_response_time', 'susceptibility_dc', 'net_spin_per_particle_right'):
                np.testing.assert_allclose(float(new[key]), float(old[key]), rtol=1e-9, atol=1e-12)
    report = dict(contact_points=15, independently_computed_grid_cases=30,
                  maximum_relative_grid_difference=max(differences),
                  minimum_time=min(float(r['integrated_response_time']) for r in rows if r['resolution']=='fine'),
                  maximum_time=max(float(r['integrated_response_time']) for r in rows if r['resolution']=='fine'),
                  original_anchors_reproduced=True)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calculate', action='store_true')
    args = parser.parse_args()
    if args.calculate:
        checkpoint = ROOT/'build/contact_sweep_checkpoint.json'
        checkpoint.parent.mkdir(exist_ok=True)
        source = fingerprint()
        cached = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        cache = cached.get('results', {}) if cached.get('source_hashes') == source else {}
        rows = []
        for contact in GRID:
            for resolution in ('medium', 'fine'):
                key = f'{contact:.8f}_{resolution}'
                if key not in cache:
                    start = time.monotonic()
                    cache[key] = calculate_point(float(contact), resolution)
                    temporary = checkpoint.with_suffix('.tmp')
                    temporary.write_text(json.dumps(dict(source_hashes=source, results=cache), allow_nan=False)+'\n')
                    temporary.replace(checkpoint)
                    print(key, cache[key]['integrated_response_time'],
                          f'{time.monotonic()-start:.1f}s', flush=True)
                rows.append(cache[key])
        with (DATA/'contact_sweep.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        metadata = dict(source_hashes=source,
                        model='Same five-site finite-q Fock SCBA and matched response as Figure 9; both contacts varied together.',
                        energy_window=[-5, 9], chemical_potentials=[1.4, .6],
                        sound_energy=1., phonon_cutoff=.5, temperature=.15,
                        contact_grid=GRID.tolist(),
                        band='Range between medium and fine grids; not a statistical interval or rigorous error bound.',
                        units='contact hopping in t; integrated response time in hbar/t')
        (DATA/'contact_sweep_parameters.json').write_text(json.dumps(metadata, indent=2)+'\n')
    validate()


if __name__ == '__main__':
    main()
