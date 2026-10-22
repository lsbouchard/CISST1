#!/usr/bin/env python3
"""Summarize only current, balance-preserving records and draw their overview."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'build/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from complete_feasibility_scan import fingerprint
from secular_feasibility import construct
from scan_transport_feasibility import ROOT,DATA


def numerical_screen(r):
    return (r['spectral_error']<.01 and r['charge_balance']<1e-6
            and r['energy_balance']<1e-8 and r['density_min']>=-1e-8
            and r['density_max']<=1+1e-5)


def main():
    records=[]
    for path in sorted(DATA.glob('*.json')):
        item=json.loads(path.read_text())
        if 'source_hashes' not in item:
            continue
        assert item['source_hashes']==fingerprint(),path
        records.append(item)
    rows=[r['result'] for r in records if r['status']=='success']
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (DATA/'scan.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    screened=[r for r in rows if numerical_screen(r)]
    weaker=[r for r in screened if r['self_energy_over_t']<.1]
    peak=lambda rs: max(rs,key=lambda r:abs(r['net_P'])) if rs else None
    status=dict(completed_cases=len(records),converged_cases=len(rows),
                numerical_screen_passes=len(screened),lower_self_energy_cases=len(weaker),
                largest_screened=peak(screened),largest_lower_self_energy=peak(weaker),
                failures=[r for r in records if r['status']!='success'],
                rejected_numerics=[r['label'] for r in rows if not numerical_screen(r)],
                screen_scope='Diagnostics, not certified many-body validity or an exhaustive bound.',
                self_energy_diagnostic='The 0.1 cut identifies a lower-self-energy subset; it is not a theorem about approximation error.')
    refinements={}
    for family in ['compact','polymer_geometry']:
        prefix=family+'_N5_noise0.05'
        fine=next(r for r in rows if r['label']==prefix+'_dE0.0025_dc')
        medium=next(r for r in rows if r['label']==prefix+'_dE0.005')
        refinements[family]=dict(finest_P_percent=fine['net_P']*100,
                                grid_change_relative=abs(fine['net_P']-medium['net_P'])/abs(fine['net_P']),
                                matched_response_ps=medium['tau_ps'])
    status['refinements']=refinements
    original=json.loads((ROOT/'data/momentum/parameters.json').read_text())
    status['original_manuscript_solver_unchanged']=all(
        hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()==value
        for name,value in original['source_hashes'].items())
    assert status['original_manuscript_solver_unchanged']
    (DATA/'summary.json').write_text(json.dumps(status,indent=2)+'\n')
    lines=['GENERATED SCAN INVENTORY','',
           f"Current cases: {len(records)}; converged: {len(rows)}; numerical-screen passes: {len(screened)}.",
           'The scan is not an exhaustive parameter-space maximum.']
    for title,rs in [('All numerically screened cases',screened),('Subset with self-energy/hopping < 0.1',weaker)]:
        r=peak(rs)
        if r:
            lines.extend(['',title+':',f"Largest |P_net| = {abs(r['net_P'])*100:.8g} percent: {r['label']}.",
                          f"Self-energy/hopping = {r['self_energy_over_t']:.6g}; spectral error = {r['spectral_error']:.6g}."])
    lines.extend(['','Numerically rejected: '+(', '.join(status['rejected_numerics']) or 'none'),
                  'Failed or timed out: '+(', '.join(r['inputs']['label'] for r in status['failures']) or 'none'),
                  '', 'The original manuscript solver source fingerprints are unchanged.'])
    (ROOT/'FEASIBILITY_SCAN_SUMMARY.txt').write_text('\n'.join(lines)+'\n')
    folder=ROOT/'figures/feasibility';folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.9))
    for family,color,label in [('compact','#247c82','Compact helix'),('polymer_geometry','#ae433e','Polymer-scale helix')]:
        selected=[r for r in screened if r['family']==family]
        axes[0].scatter([r['self_energy_over_t'] for r in selected],
                        [100*abs(r['net_P']) for r in selected],s=25,color=color,label=label)
    axes[0].set(yscale='log',xlabel='Bath self-energy / hopping',ylabel='Absolute net drain spin ratio (%)',
                title='(a) Coherent-channel screening')
    axes[0].axhline(10,color='#666666',ls='--',lw=1)
    axes[0].text(.02,10*1.4,'10% comparison level',fontsize=8)
    axes[0].legend(frameon=False,fontsize=8,loc='lower right')
    contact_rows=list(csv.DictReader((DATA/'secular_contacts.csv').open()))
    curves=[]
    times=np.linspace(0,1200,401)
    for r,color in zip(contact_rows,['#247c82','#ae433e']):
        _,rates,weights=construct(17,'polymer_geometry',noise=.001,contact=float(r['contact_ratio']))
        values=np.exp(-times[:,None]*rates[None,:])@weights
        target=float(r['target_ps'])
        axes[1].plot(times,values,color=color,label=f'{target:g} ps integrated time')
        curves.extend(dict(target_ps=target,time_ps=float(t),normalized_prepared_spin=float(y)) for t,y in zip(times,values))
    axes[1].set(xlabel='Time after spin preparation (ps)',ylabel='Normalized prepared-spin signal',
                title='(b) Weak-contact decay',xlim=(0,1200),ylim=(0,1.03))
    axes[1].legend(frameon=False,fontsize=8)
    axes[1].text(.95,.48,'Generated polarization = 0\nin this secular limit',ha='right',transform=axes[1].transAxes,fontsize=8)
    fig.subplots_adjust(left=.085,right=.98,bottom=.22,top=.88,wspace=.35)
    fig.text(.085,.05,'Selected cases are grid-refined; strong-coupling accuracy is not established. Time targets are not Hanle fits.',fontsize=8)
    fig.savefig(folder/'fig_feasibility.png',dpi=180)
    plt.close(fig)
    with (DATA/'contact_relaxation_curves.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(curves[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(curves)
    print('\n'.join(lines))


if __name__=='__main__':
    main()
