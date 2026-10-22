#!/usr/bin/env python3
"""Spatially sampled thermal amplitude bath on a prescribed helical path.

Bath dispersion omega_q=c_s*|q|, symmetric Ohmic weights with q cutoff q_c.
mach=v_z/c_s is signed; omega_c=c_s*q_c [1/s]; theta=kB*T/(hbar*omega_c).
The exactly sonic path has a zero-frequency delta peak and is excluded.
The model is a small-recoil trajectory example, not a polymer phonon spectrum.
"""
import json
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
from hahn_transport import Helix
from reciprocal_device import ROOT, METADATA, plt, write_csv


def _check(mach, theta, omega_c):
    if not np.isfinite([mach, theta, omega_c]).all() or min(theta, omega_c) <= 0:
        raise ValueError("finite velocity and positive temperature/cutoff required")
    if abs(mach) == 1:
        raise ValueError("sonic sampling is singular; a Markov spectrum is not defined")


def log_branch_spectrum(frequency, mach, theta=.2, omega_c=1.):
    """Log of two nonnegative spectral contributions, each in seconds.

    Branch epsilon=+/-1 labels the wavevector of an annihilation mode.
    A creation event has the reversed spectral q. Keeping that distinction
    is essential when applying the wavevector-resolved KMS identity.
    """
    _check(mach, theta, omega_c)
    if not np.isfinite(frequency):
        raise ValueError("finite frequency required")
    doppler = 1-np.array([1., -1.])*mach
    if frequency == 0:
        return np.log(theta/(2*omega_c))-np.log(abs(doppler))
    u = abs(frequency)/(omega_c*abs(doppler))
    y = u/theta
    emission = np.sign(frequency) == np.sign(doppler)
    return (np.log(u)-u-np.log(2*omega_c*abs(doppler))
            -np.log(-np.expm1(-y))-np.where(emission, 0., y))


def spectrum(frequency, mach, theta=.2, omega_c=1.):
    """Positive sampled S_v(frequency) [s]. May underflow at enormous gaps."""
    return float(np.exp(logsumexp(log_branch_spectrum(frequency, mach, theta, omega_c))))


def affinity(gap, mach, theta=.2, omega_c=1.):
    """ln(S_v(+gap)/S_v(-gap)), stable even for exponentially small rates."""
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("finite positive dressed gap required")
    return float(logsumexp(log_branch_spectrum(gap, mach, theta, omega_c))
                 -logsumexp(log_branch_spectrum(-gap, mach, theta, omega_c)))


def sampled_dynamics(model, mach, turns=10.):
    """Return physical Pz target/exit, rates, and weak-coupling diagnostics.

    model is the existing Helix with physical rate units. mach must correspond
    to its prescribed trajectory for a material interpretation.
    tau_scale is a conservative nominal correlation scale, not a rigorous
    exponential correlation time for the Ohmic bath's algebraic tail.
    """
    if not np.isfinite(turns) or turns <= 0:
        raise ValueError("positive active turns required")
    gap = np.linalg.norm(model.vector)
    transverse = model.omega**2/((1+model.pitch_ratio**2)*gap**2)
    prefactor = model.g**2*transverse/4
    down = prefactor*spectrum(gap, mach, model.theta, model.omega_c)
    up = prefactor*spectrum(-gap, mach, model.theta, model.omega_c)
    gamma_phi = model.g**2*(1-transverse)*spectrum(0, mach, model.theta, model.omega_c)/2
    a = affinity(gap, mach, model.theta, model.omega_c)
    target = -model.axis[2]*np.tanh(a/2)
    transit = 2*np.pi*turns/model.omega
    gamma2 = (down+up)/2+gamma_phi
    tau_scale = max(1., 1/model.theta)/(model.omega_c*min(abs(1-mach), abs(1+mach)))
    return dict(affinity=a, thermal_affinity=gap/(model.theta*model.omega_c),
                target=target, Pz_exit=target*(-np.expm1(-(down+up)*transit)),
                gamma_down=down, gamma_up=up, Gamma1=down+up, Gamma2=gamma2,
                max_rate_over_gap=max(down+up, gamma2)/gap,
                max_rate_times_tau_scale=max(down+up, gamma2)*tau_scale,
                transit_over_tau_scale=transit/tau_scale)


def infer_affinity(polarization, nz, gamma1, transit):
    """Infer sampled affinity from a calibrated spin-flux measurement.

    nz is the physical z component of the dressed unit axis. gamma1 [1/s]
    and transit [s] must describe that same channel, bias, and preparation.
    The returned affinity is dimensionless. Saturated or incompatible inputs
    are rejected; experimental uncertainties are not inferred by this function.
    """
    if not np.isfinite([polarization, nz, gamma1, transit]).all() or abs(polarization) > 1 or not 0 < abs(nz) <= 1 or min(gamma1, transit) <= 0:
        raise ValueError("physical polarization/axis and positive finite rate/transit required")
    ratio = -polarization/(nz*(-np.expm1(-gamma1*transit)))
    if abs(ratio) >= 1:
        raise ValueError("saturated or incompatible input: finite affinity is not identifiable")
    return float(2*np.arctanh(ratio))


def inversion_threshold(gap_speed_ratio):
    """Critical |v|/c_s for nu/omega_c=gap_speed_ratio*|v|/c_s.

    For this symmetric exponential-cutoff acoustic bath only. Returns infinity
    if the positive ratio is >=2: then no finite supersonic speed inverts the
    populations. The threshold is independent of temperature and noise amplitude.
    """
    if not np.isfinite(gap_speed_ratio) or gap_speed_ratio <= 0:
        raise ValueError("positive finite gap/speed ratio required")
    if gap_speed_ratio >= 2:
        return np.inf
    # s=log((M+1)/(M-1)) turns the equation into ratio=2*s/sinh(s).
    def equation(s):
        loga = (np.log(2)-s*s/6+s**4/180-s**6/2835 if s < .01
                else np.log(4*s)-s-np.log(-np.expm1(-2*s)))
        return loga-np.log(gap_speed_ratio)
    s = brentq(equation, 0, max(10., -2*np.log(gap_speed_ratio)+10.), xtol=1e-13)
    return float(1+2*np.exp(-s)/(-np.expm1(-s)))


def main():
    for folder in ("data", "figures"):
        (ROOT/folder).mkdir(exist_ok=True)
    rows = []
    # rho=b_h*q_c=1 links nu/omega_c to Mach number; exclude the sonic region.
    for region, grid in [("subsonic", np.linspace(.03, .8, 161)),
                         ("supersonic", np.linspace(1.2, 5., 241))]:
        for mach in grid:
            model = Helix(omega=mach, g=.01*mach)
            result = sampled_dynamics(model, mach, turns=100.)
            down, up, _ = model.rates()
            rows.append(dict(region=region, mach=mach, rho=1.,
                             **result, collective_target=model.target(),
                             collective_Pz_exit=float(model.polarization(200*np.pi/model.omega)),
                             collective_Gamma1=down+up))
    write_csv("spatial_bath_comparison.csv", rows)
    # The collective reference has no sonic singularity and remains defined
    # through the interval excluded from the spatial-bath calculation.
    reference = []
    for mach in np.linspace(.03, 5., 501):
        model = Helix(omega=mach, g=.01*mach)
        reference.append(dict(mach=mach, collective_target=model.target(),
                              collective_Pz_exit=float(model.polarization(200*np.pi/model.omega))))
    write_csv("spatial_bath_collective_reference.csv", reference)
    metadata = dict(status="synthetic reciprocal acoustic amplitude bath; not a measured phonon spectrum",
                    theta=.2, zeta=.15, radius_over_pitch=.7, rho=1.,
                    g_over_abs_Omega=.01, active_turns=100, excluded_mach_interval=[.8, 1.2],
                    critical_mach=inversion_threshold(float(np.hypot(.15, .7*.15-1))),
                    maximum_rate_over_gap=max(r["max_rate_over_gap"] for r in rows),
                    maximum_rate_times_nominal_correlation_scale=max(r["max_rate_times_tau_scale"] for r in rows),
                    minimum_transit_over_nominal_correlation_scale=min(r["transit_over_tau_scale"] for r in rows),
                    recoil_requirement="b_h*|q| << |k| for appreciably weighted modes; k not assigned")
    (ROOT/"data/spatial_bath_parameters.json").write_text(json.dumps(metadata, indent=2)+"\n")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), layout="constrained")
    for axis, ref, scale in [(axes[0], "collective_target", 1),
                              (axes[1], "collective_Pz_exit", 100)]:
        axis.axvspan(.8, 1.2, facecolor="#e9eaec", edgecolor="none", zorder=0)
        axis.plot([r["mach"] for r in reference], [scale*r[ref] for r in reference],
                  color="#ad3d38", ls="--", zorder=3, label="Collective amplitude bath")
    for region in ["subsonic", "supersonic"]:
        selected = [r for r in rows if r["region"] == region]
        v = [r["mach"] for r in selected]
        for axis, key, ref in [(axes[0], "target", "collective_target"),
                              (axes[1], "Pz_exit", "collective_Pz_exit")]:
            scale = 1 if key == "target" else 100
            axis.plot(v, [scale*r[key] for r in selected], color="#287c83", lw=2,
                      zorder=4, label="Spatial acoustic bath" if region == "subsonic" else None)
    for axis in axes:
        axis.axhline(0, color=".5", lw=.6, zorder=1)
        axis.set(xlabel=r"Axial speed / sound speed $v_z/c_s$", xlim=(0, 5))
    axes[0].set(ylabel=r"Stationary target $P_*$", title="(a) Sampling changes the target")
    axes[1].set(ylabel=r"100-turn $P_z^{\rm out}$ (%)", title="(b) Finite exposure retains the sign")
    axes[0].legend(frameon=False, fontsize=8, loc="center right")
    fig.savefig(ROOT/"figures/fig_spatial_bath.pdf", metadata=METADATA)
    plt.close(fig)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
