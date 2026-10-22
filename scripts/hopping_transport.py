#!/usr/bin/env python3
"""Conditional directed hopping with active alignment and unbiased waiting loss."""

import numpy as np
from generate_figures import configure_plotting, save_pdf, write_csv
import matplotlib.pyplot as plt


def parameters(a, target, hop_rate, wait_rate):
    if not all(np.isfinite(x) for x in (a, target, hop_rate, wait_rate)):
        raise ValueError("Parameters must be finite.")
    if not 0 <= a <= 1 or not -1 <= target <= 1:
        raise ValueError("Require 0 <= a <= 1 and |target| <= 1.")
    if hop_rate <= 0 or wait_rate < 0:
        raise ValueError("Require positive hopping and nonnegative waiting rates.")


def active_kraus(a, target):
    """Dimensionless 2x2 generalized-amplitude-damping Kraus matrices."""
    parameters(a, target, 1.0, 0.0)
    p = (1 + target) / 2
    return (
        np.sqrt(p) * np.diag([1, np.sqrt(a)]),
        np.sqrt(p) * np.array([[0, np.sqrt(1 - a)], [0, 0]]),
        np.sqrt(1 - p) * np.diag([np.sqrt(a), 1]),
        np.sqrt(1 - p) * np.array([[0, 0], [np.sqrt(1 - a), 0]]),
    )


def exit_polarization(events, a, target, hop_rate=1.0, wait_rate=0.0):
    """Mean spin at exit after a fixed event count; waiting precedes each event."""
    parameters(a, target, hop_rate, wait_rate)
    count = np.asarray(events)
    if (np.any(~np.isfinite(count)) or np.any(count < 0)
            or np.any(count != np.floor(count))):
        raise ValueError("Event counts must be nonnegative integers.")
    q = 1 / (1 + wait_rate / hop_rate)
    contraction = a * q
    if contraction == 1:
        return np.zeros_like(count, dtype=float)
    if contraction == 0:
        return np.where(count > 0, (1 - a) * target, 0.0)
    # expm1 retains accuracy for weak transfers and short chains.
    geometric = -np.expm1(count * np.log(contraction)) / (1 - contraction)
    return (1 - a) * target * geometric


def poisson_population(time, a, target, hop_rate, wait_rate=0.0):
    """Longitudinal mean for a Poisson event clock, initially unpolarized."""
    parameters(a, target, hop_rate, wait_rate)
    time = np.asarray(time)
    if np.any(~np.isfinite(time)) or np.any(time < 0):
        raise ValueError("Times must be finite and nonnegative.")
    source = hop_rate * (1 - a) * target
    gamma = hop_rate * (1 - a) + wait_rate
    if gamma == 0:
        return np.zeros_like(time, dtype=float)
    return source / gamma * (-np.expm1(-gamma * time))


def generate():
    configure_plotting()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), constrained_layout=True)
    counts = np.arange(0, 1001)
    rows = []
    for epsilon in (0.005, 0.02, 0.1):
        signal = exit_polarization(counts, 1 - epsilon, 1.0)
        axes[0].plot(counts, signal, label=rf"$\epsilon={epsilon:g}$")
        rows.extend((int(m), epsilon, float(p)) for m, p in zip(counts, signal))
    axes[0].set(xlabel="Active transfer count M", ylabel=r"$P_{\rm out}/P_a$",
                title="(a) No waiting loss", ylim=(0, 1.03), xlim=(0, 1000))
    axes[0].legend(loc="lower right")
    write_csv("hopping_event_count.csv", ["events", "epsilon", "polarization_over_target"], rows)

    ratios = np.logspace(-3, 4, 351)
    signal = np.array([exit_polarization(100, 0.98, 1.0, r, 1.0) for r in ratios])
    no_loss = float(exit_polarization(100, 0.98, 1.0))
    axes[1].semilogx(ratios, signal, color="tab:green", label="Waiting loss")
    axes[1].axhline(no_loss, color="black", ls="--", label="No waiting loss")
    axes[1].set(xlabel=r"Hopping / waiting-loss rate $r_{\rm hop}/\gamma_w$",
                ylabel=r"$P_{\rm out}/P_a$", title=r"(b) $M=100$, $\epsilon=0.02$",
                ylim=(0, 1.03), xlim=(ratios[0], ratios[-1]))
    axes[1].legend(loc="lower right")
    write_csv("hopping_waiting_loss.csv",
              ["hop_rate_over_wait_rate", "events", "epsilon", "polarization_over_target", "loss_free"],
              [(float(r), 100, 0.02, float(p), no_loss) for r, p in zip(ratios, signal)])
    save_pdf(fig, "fig_hopping_alignment.pdf")


if __name__ == "__main__":
    generate()
