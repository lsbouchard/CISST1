#!/usr/bin/env python3
"""Render Figure 9 from stored transport data and the resolved contact sweep."""
import csv
import numpy as np
from reciprocal_device import ROOT, METADATA, plt
from contact_sweep import validate


def read(name):
    with (ROOT/'data/momentum'/name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    validate()
    steady, spectra, decay = [read(name) for name in ('steady.csv', 'response.csv', 'relaxation.csv')]
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.5), layout='constrained')
    labels = ['short_wavelength', 'finite_q', 'long_wavelength', 'collective']
    values = [next(r for r in steady if r['check']==label and r['resolution']=='fine') for label in labels]
    axes[0, 0].bar(np.arange(4), [100*float(r['net_spin_per_particle_right']) for r in values], color='#287c83')
    axes[0, 0].set(xticks=np.arange(4), xticklabels=['0.5', '1', '2', 'Uniform'],
                   xlabel='Sound energy / t', ylabel='Net drain spin / particle (%)',
                   title='(a) Spatial bath and spin output')
    for label, color, ls in [('finite_q', '#287c83', '-'), ('elastic', '#ad3d38', '--')]:
        rows = sorted([r for r in spectra if r['check']==label and r['resolution']=='fine'], key=lambda r:float(r['omega']))
        axes[0, 1].plot([float(r['omega']) for r in rows], [float(r['susceptibility_imag']) for r in rows],
                        color=color, ls=ls, label='Finite-q bath' if label=='finite_q' else 'Elastic control')
        rows = [r for r in decay if r['check']==label and r['resolution']=='fine']
        axes[1, 0].plot([float(r['time_hbar_over_t']) for r in rows],
                        [float(r['normalized_step_off']) for r in rows], color=color, ls=ls)
    axes[0, 1].set(xlim=(0, 3), xlabel=r'Probe energy $\hbar\omega/t$',
                   ylabel=r'$t\,\mathrm{Im}\,\chi_{zz}$', title='(b) Matched longitudinal response')
    axes[0, 1].legend(frameon=False, fontsize=8)
    axes[1, 0].set(xlim=(0, 20), xlabel=r'Time $t_{\rm obs}t/\hbar$',
                   ylabel='Normalized spin after field removal', title='(c) Relaxation with contacts attached')
    sweep = read('contact_sweep.csv')
    curves = {res: sorted([r for r in sweep if r['resolution']==res], key=lambda r:float(r['contact']))
              for res in ('medium', 'fine')}
    x = np.array([float(r['contact']) for r in curves['fine']])
    fine = np.array([float(r['integrated_response_time']) for r in curves['fine']])
    medium = np.array([float(r['integrated_response_time']) for r in curves['medium']])
    assert np.array_equal(x, [float(r['contact']) for r in curves['medium']])
    axes[1, 1].fill_between(x, np.minimum(fine, medium), np.maximum(fine, medium),
                            color='#58559a', alpha=.22, linewidth=0, label='Grid comparison', zorder=1)
    axes[1, 1].plot(x, fine, 'o-', color='#58559a', markersize=3.5, linewidth=1.4,
                    label='15 calculated points', zorder=3)
    axes[1, 1].set(xlabel='Contact hopping / t', ylabel=r'Integrated response time / $(\hbar/t)$',
                   title='(d) Contact dependence of decay', xlim=(.68, 1.42))
    handles, labels = axes[1, 1].get_legend_handles_labels()
    axes[1, 1].legend(handles[::-1], labels[::-1], loc='upper right', frameon=False, fontsize=7)
    fig.savefig(ROOT/'figures/fig_momentum_transport.pdf', metadata=METADATA)
    fig.savefig(ROOT/'figures/fig_momentum_transport.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
