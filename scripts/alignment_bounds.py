#!/usr/bin/env python3
"""Sharp thermal alignment envelope for a fixed number of active helical turns.

This is conditional on the collective thermal bath, spin-independent flight,
constant geometry/SOC ratio, and a matched population lifetime. It is not a
bound on arbitrary CISS mechanisms or on a Hanle-fit lifetime.
"""
import json
import numpy as np
from scipy.optimize import brentq
from generate_figures import HBAR, KB, GAMMA_E_ABS
from reciprocal_device import ROOT, METADATA, plt, write_csv


def _positive(**values):
    if any(not np.isfinite(v) or v <= 0 for v in values.values()):
        raise ValueError("finite positive " + ", ".join(values) + " required")


def response(x, budget):
    """tanh(x)*(1-exp(-budget/x)); x and budget are positive dimensionless."""
    x = np.asarray(x, dtype=float)
    _positive(budget=budget)
    if not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("finite positive thermal gaps required")
    return np.tanh(x)*(-np.expm1(-budget/x))


def maximum(budget):
    """Return unique maximizing x and response for finite budget>0.

    The stationarity equation is A(x)=B(budget/x). A=2x/sinh(2x)
    decreases from 1 to 0 and B(budget/x) increases from 0 to 1.
    """
    _positive(budget=budget)
    def score(logx):
        x = np.exp(logx)
        y = budget/x
        loga = (-2*x*x/3+4*x**4/45-64*x**6/2835 if x < .01
                else np.log(4*x)-2*x-np.log(-np.expm1(-4*x)))
        logb = (-y/2-y*y/24+y**4/2880-y**6/181440 if y < .01
                else np.log(y)-y-np.log(-np.expm1(-y)))
        return loga-logb
    # Scale the bracket to include both small-budget and large-budget roots.
    center = np.log(budget)/3 if budget <= 1 else np.log(budget)/2
    logx = brentq(score, center-12, center+12, xtol=2e-13)
    x = float(np.exp(logx))
    return x, float(response(x, budget))


def geometry(zeta, radius_over_pitch):
    """c=nu/|Omega| and d=|w_z/Omega|, both dimensionless."""
    if not np.isfinite(zeta):
        raise ValueError("finite signed SOC ratio required")
    _positive(radius_over_pitch=radius_over_pitch)
    d = abs(radius_over_pitch*zeta-1)
    return float(np.hypot(zeta, d)), d


def thermal_budget(turns, temperature, lifetime, c=1.):
    """C=pi*N*hbar*c/(kB*T*T1); T [K], T1 [s], active turns N>0."""
    _positive(turns=turns, temperature=temperature, lifetime=lifetime, c=c)
    return np.pi*turns*HBAR*c/(KB*temperature*lifetime)


def main():
    for folder in ("data", "figures"):
        (ROOT/folder).mkdir(exist_ok=True)
    envelope = []
    for budget in np.geomspace(1e-5, 1e3, 321):
        x, peak = maximum(budget)
        envelope.append(dict(C=budget, optimal_x=x, sharp_envelope=peak,
                             elementary_bound=min(1., budget)))
    # These lifetimes are hypothetical, not assigned to any experimental sample.
    values = []
    for ps in [1., 10., 25., 50., 70., 100., 400., 900., 2500.]:
        budget = thermal_budget(10, 300, ps*1e-12)
        x, peak = maximum(budget)
        omega = 2*KB*300*x/HBAR
        values.append(dict(hypothetical_matched_T1_ps=ps, active_turns=10,
                           temperature_K=300, c=1., d=1., C=budget,
                           elementary_bound=min(1., budget), sharp_envelope=peak,
                           optimal_abs_Omega_per_s=omega,
                           optimal_equivalent_field_T=omega/GAMMA_E_ABS,
                           optimal_transit_ps=2*np.pi*10/omega*1e12))
    curves = [dict(C=budget, x=x, polarization_over_axis=float(response(x, budget)))
              for budget in [.01, .1, 1., 10.] for x in np.geomspace(.003, 100, 321)]
    write_csv("thermal_alignment_envelope.csv", envelope)
    write_csv("thermal_alignment_examples.csv", values)
    write_csv("thermal_alignment_speed.csv", curves)
    metadata = dict(status="conditional thermal-flight bounds; hypothetical matched lifetimes",
                    constants=dict(hbar_J_s=HBAR, kB_J_per_K=KB),
                    examples="Barnett-dominated c=d=1 limiting envelope; no finite zero-SOC signal is asserted",
                    optimization="T1 held fixed across traversal frequencies; upper envelope if T1 is bounded below")
    (ROOT/"data/thermal_alignment_parameters.json").write_text(json.dumps(metadata, indent=2)+"\n")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), layout="constrained")
    for budget, color in zip([.01, .1, 1., 10.], ["#287c83", "#ad3d38", "#58559a", "#5c7634"]):
        rows = [r for r in curves if r["C"] == budget]
        axes[0].loglog([r["x"] for r in rows], [r["polarization_over_axis"] for r in rows],
                       color=color, label=rf"$\mathcal{{C}}={budget:g}$")
        x, peak = maximum(budget)
        axes[0].plot(x, peak, "o", color=color, ms=4)
    axes[0].set(xlabel=r"Thermal gap $x=\hbar\nu/(2k_B T)$",
                ylabel=r"$|P_z^{\rm out}|/|n_z|$", title="(a) Field versus exposure", ylim=(1e-5, 1.3))
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[1].loglog([r["C"] for r in envelope], [r["sharp_envelope"] for r in envelope],
                   color="#287c83", lw=2, label=r"Sharp envelope $F(\mathcal{C})$")
    axes[1].loglog([r["C"] for r in envelope], [r["elementary_bound"] for r in envelope],
                   color="#ad3d38", ls="--", label=r"Bound $\min(1,\mathcal{C})$")
    axes[1].set(xlabel=r"Exposure budget $\mathcal{C}=\pi N\hbar c_\zeta/(k_B T T_1)$",
                ylabel="Maximum normalized polarization", title="(b) Unique optimal gap",
                xlim=(1e-5, 1e3), ylim=(1e-5, 1.3))
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(ROOT/"figures/fig_thermal_alignment_bound.pdf", metadata=METADATA)
    plt.close(fig)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
