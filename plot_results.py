#!/usr/bin/env python3
"""Plot the fitted Gamma_ee * B_f values for the three resonances."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fit_upsilon_cross_sections as f


def main():
    e, y, stat, corr, uncorr = f.load_data("data_upsilon_born.csv", input_unit="pb")
    par0, lo, hi, fixed = f.initial_parameters(True, True, False)
    result, chi2, ndf, prof, pcov = f.fit(e, y, stat, corr, uncorr, par0, lo, hi, fixed,
                                          f.S_THRESHOLD, True, 0.0)

    names, prods, err_hi, err_lo = [], [], [], []
    for k, (name, _, _, _) in enumerate(f.STATES):
        g = result.x[f.IDX_G[k]]
        gam = result.x[f.IDX_WIDTH[k]]
        vlo, vhi = prof[f.IDX_G[k]]
        names.append(name.split(" ")[0] + "\n" + name.split(" ")[1] if " " in name else name)
        names[-1] = name.replace("[", "\n[").replace("]", "]")
        prods.append(g * g / gam * 1e3)
        err_hi.append((vhi ** 2 / gam * 1e3) - prods[-1] if vhi is not None else 0.0)
        err_lo.append(prods[-1] - (vlo ** 2 / gam * 1e3) if vlo is not None else 0.0)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    xpos = np.arange(3)
    ax.errorbar(xpos, prods, yerr=[err_lo, err_hi], fmt="o", color="tab:blue",
                capsize=6, markersize=9, elinewidth=2, capthick=2)
    for xp, p, eh, el in zip(xpos, prods, err_hi, err_lo):
        ax.annotate(f"{p:.3f} eV\n+{eh:.3f} / -{el:.3f}", (xp, p),
                    textcoords="offset points", xytext=(18, 12), fontsize=10)
    ax.set_xticks(xpos)
    ax.set_xticklabels([n for n in names], fontsize=11)
    ax.set_ylabel(r"$\Gamma_{ee}\times\mathcal{B}_f$  [eV]", fontsize=12)
    ax.set_ylim(0, max(np.array(prods) + np.array(err_hi)) * 1.35)
    ax.set_title(rf"Born-level 3-BW interference fit:  $\chi^2/\mathrm{{ndf}} = {chi2:.2f}/{ndf}$"
                 "\n" r"(masses and widths fixed to PDG, no continuum, 1$\sigma$ profile intervals)",
                 fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = "fit_user_data/gamma_ee_bf.png"
    fig.savefig(out, dpi=150)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
