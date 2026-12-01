"""Exposure requirements, paired preparations, and resonant Gibbs alignment."""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.sparse.linalg import expm_multiply

from alignment_bounds import maximum, response
from alignment_memory import MemoryMode, vec
from reciprocal_device import ROOT, write_csv

HBAR = 1.054571817e-34
KB = 1.380649e-23


def constrained_maximum(budget, lower=0.0, upper=np.inf):
    """Maximize thermal alignment on a dimensionless gap interval."""
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError('Positive finite exposure budget required')
    if not np.isfinite(lower) or lower < 0 or np.isnan(upper) or upper <= lower:
        raise ValueError('Require 0 <= lower < upper')
    optimum, _ = maximum(budget)
    gap = float(np.clip(optimum, lower, upper))
    return gap, float(response(gap, budget))


def required_budget(polarization):
    """Minimum exposure budget for normalized polarization in (0,1)."""
    if not np.isfinite(polarization) or not 0 < polarization < 1:
        raise ValueError('Normalized polarization must lie strictly between zero and one')
    upper = 1.0
    while maximum(upper)[1] < polarization:
        upper *= 2
    return brentq(lambda c: maximum(c)[1] - polarization,
                  np.finfo(float).tiny, upper, xtol=1e-14)


def paired_observables(plus, minus, preparation=1.0):
    """Return the affine source and survival of opposite input alignments."""
    if not np.isfinite(preparation) or not 0 < preparation <= 1:
        raise ValueError('Preparation magnitude must lie in (0,1]')
    plus, minus = np.broadcast_arrays(plus, minus)
    return (plus + minus) / 2, (plus - minus) / (2 * preparation)


def variable_budget(p):
    """Least dimensionless absolute winding at bounded aligning rate."""
    if not 0 < p < 1:
        raise ValueError("normalized target must lie in (0,1)")
    y=brentq(lambda x: np.tanh(x)-x/np.cosh(x)**2-p,0.,30.)
    return 2*quad(lambda x: x*np.tanh(x),0.,y)[0]


def memory_preparations(mode, times, preparation=1.0):
    """Evolve opposite dressed-spin inputs under the augmented generator."""
    paired_observables(0., 0., preparation)
    times = np.asarray(times, dtype=float)
    if (len(times) < 2 or times[0] != 0 or (np.diff(times) <= 0).any()
            or not np.allclose(np.diff(times), times[-1] / (len(times) - 1))):
        raise ValueError('Uniform increasing time grid beginning at zero required')
    generator, observable, initial, _ = mode.generator()
    bath = 2 * initial[:mode.levels, :mode.levels]
    inputs = [np.kron(np.diag([(1-a)/2, (1+a)/2]), bath)
              for a in (preparation, -preparation)]
    states = expm_multiply(generator, np.column_stack([vec(r) for r in inputs]),
                           start=0, stop=times[-1], num=len(times),
                           traceA=generator.diagonal().sum())
    return np.einsum('d,tdp->tp', vec(observable.T), states).real


def interacting_gibbs_alignment(thermal_gap, thermal_coupling):
    """Resonant infinite-oscillator Gibbs alignment; inputs beta*hbar*(nu,g)."""
    x, y = thermal_gap, thermal_coupling
    if not np.isfinite([x, y]).all() or x <= 0 or not 0 <= y < x:
        raise ValueError('Require 0 <= thermal coupling < positive thermal gap')
    nmax = int(np.ceil(max(64, (2*y/x)**2, 100/x)))
    n = np.arange(1, nmax + 1, dtype=float)
    terms = np.concatenate(([0.0], -x*n + y*np.sqrt(n), -x*n - y*np.sqrt(n)))
    return float(np.exp(-logsumexp(terms)))


def coherent_thermal_alignment(time, coupling, thermal_gap):
    """Undamped exchange from mixed spin and a thermal oscillator."""
    if thermal_gap <= 0 or coupling < 0 or time < 0:
        raise ValueError('Positive thermal gap and nonnegative coupling/time required')
    n = np.arange(int(np.ceil(max(64, 50/thermal_gap))), dtype=float)
    weights = -np.expm1(-thermal_gap)*np.exp(-thermal_gap*n)
    return float(weights @ (np.sin(coupling*time*np.sqrt(n+1))**2
                            - np.sin(coupling*time*np.sqrt(n))**2))


def main():
    np.random.seed(20261023)
    for folder in ('data', 'tables'):
        (ROOT/folder).mkdir(exist_ok=True)
    rows = []
    for p in (0.1, 0.5, 0.9):
        budget = required_budget(p)
        gap, value = maximum(budget)
        turns = budget*KB*300*70e-12/(np.pi*HBAR)
        rows.append(dict(target=p, exposure_budget=budget, optimal_gap=gap,
                         attained=value, turns_300K_70ps=turns))
    write_csv('alignment_requirements.csv', rows)
    scale=np.pi*HBAR*(78/10.5)/(KB*300)*1e12
    write_csv('dna_exposure.csv',[dict(p=p,constant_ceiling_ps=scale/required_budget(p),
                                      variable_ceiling_ps=scale/variable_budget(p))
                                  for p in (.513,.572,.631)])
    (ROOT/'tables/alignment_requirements.tex').write_text(
        '\\begin{tabular}{rrrr}\n'
        '$p$ & $\\mathcal C_p$ & $x_{\\rm opt}$ & $N_{\\min}$\\\\\n'
        '\\hline\n' + ''.join(
            f'{r["target"]:.1f} & {r["exposure_budget"]:.6f} & '
            f'{r["optimal_gap"]:.6f} & {r["turns_300K_70ps"]:.1f}\\\\\n'
            for r in rows) + '\\end{tabular}\n')
    outputs = []
    for coupling in (0.02, 0.2, 2.0):
        mode = MemoryMode(coupling)
        times = np.linspace(0, 8/min(mode.markov_rate, 1.), 241)
        signals = memory_preparations(mode, times)
        source, survival = paired_observables(signals[:, 0], signals[:, 1])
        for t, plus, minus, c, d in zip(times, *signals.T, source, survival):
            outputs.append(dict(g_over_kappa=coupling, time_kappa=t,
                                input_plus_output=plus, input_minus_output=minus,
                                source=c, input_survival=d,
                                target=mode.target,
                                fixed_point_residual=c-mode.target*(1-d)))
    write_csv('paired_preparations.csv', outputs)
    local = np.tanh(1.)
    interacting = interacting_gibbs_alignment(2., .04)
    write_csv('resonant_thermal_states.csv', [dict(
        thermal_gap=2., thermal_coupling=.04, local_alignment=local,
        interacting_gibbs_alignment=interacting,
        relative_difference=(interacting-local)/local)])
    print('Exposure requirements:', rows)
    print('Local and interacting Gibbs alignments:', local, interacting)
    print('Largest paired-preparation residual:',
          max(abs(row['fixed_point_residual']) for row in outputs))


if __name__ == '__main__':
    main()
