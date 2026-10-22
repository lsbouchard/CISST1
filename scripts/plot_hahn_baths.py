#!/usr/bin/env python3
"""Publication layout for the generated bath comparison, without changing data.

The original hahn_transport module also supplies Pauli operators to archived
transport calculations. Keeping styling here preserves its provenance hash.
Run after hahn_transport.py; make figures performs both steps.
"""
import csv
from reciprocal_device import ROOT, METADATA, plt


def main():
    with (ROOT / "data/hahn_bath_comparison.csv").open() as stream:
        data = list(csv.DictReader(stream))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    for bath, label, color in [("covariant", "Rashba-amplitude bath", "#287c83"),
                               ("lab_fixed", "Lab-fixed transverse bath", "#ad3d38")]:
        rows = [r for r in data if r["bath"] == bath]
        omega = [float(r["omega_over_cutoff"]) for r in rows]
        axes[0].semilogx(omega, [float(r["target"]) for r in rows], label=label, color=color)
        axes[1].semilogx(omega, [100*float(r["Pz_ten_turns"]) for r in rows], color=color)
    axes[0].set(xlabel=r"Traversal rotation $|\Omega|/\omega_c$", ylabel=r"Stationary $P_z$",
                title="(a) Bath coupling sets the target")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set(xlabel=r"Traversal rotation $|\Omega|/\omega_c$",
                ylabel=r"$P_z^{\rm out}$ after ten turns (%)",
                title="(b) Finite-time alignment")
    axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    fig.savefig(ROOT / "figures/fig_hahn_baths.pdf", metadata=METADATA)
    plt.close(fig)


if __name__ == "__main__":
    main()
