#!/usr/bin/env python3
"""Fit e+e- -> X cross-section measurements with a coherent sum of three
Breit-Wigner amplitudes (interference included) plus a non-resonant
continuum amplitude.

Resonances (initial values from the PDG):
  Upsilon(10580) [Upsilon(4S)] : M = 10579.4 MeV, Gamma = 20.5 MeV, Gamma_ee = 0.272 keV
  Upsilon(10753)               : M = 10752.7 MeV, Gamma = 35.5 MeV  (Belle 2019; PDG 2025 average M = 10753 +/- 6 MeV)
  Upsilon(10860) [Upsilon(5S)] : M = 10885.2 MeV, Gamma = 37.0 MeV, Gamma_ee = 0.31 keV

Model (natural units, MeV), q(s) = sqrt(1 - s_thr/s):
  A_k(s) = sqrt(12 pi) * g_k * (q(s)/q0_k)^(3/2) * exp(i phi_k) / (M_k^2 - s - i M_k Gamma_k(s))
  A_c(s) = c * exp(i phi_c) * (s0/s) * q(s)^3      (non-resonant, s0 = 1e4 MeV^2)
  sigma(s) = |sum_k A_k + A_c|^2 * 3.89379e11 nb per MeV^-2
where g_k = sqrt(Gamma_ee,k * Gamma_f,k) in MeV is the resonance coupling and
q0_k = q(M_k^2). The (q/q0)^(3/2) numerator factor encodes the energy dependence
of Gamma_f,k(s) (sigma ~ Gamma_ee * Gamma_f(s) / |D|^2); the running width enters
only through the denominator. The energy-dependent width
Gamma_k(s) = Gamma_k * (M_k/sqrt(s)) * (q(s)/q0_k)^3
is used above threshold when --running-width is set (default), otherwise Gamma_k is constant.

Treatment of uncertainties:
  stat    : uncorrelated statistical error of each point
  corr    : systematic error fully correlated between ALL points
            (enters as the outer product corr_i * corr_j in the covariance matrix,
             equivalent to profiling a common multiplicative nuisance)
  uncorr  : systematic error uncorrelated between points
The fit minimizes chi^2 = r^T V^-1 r with V_ij = (stat_i^2 + uncorr_i^2) delta_ij + corr_i corr_j.

Input CSV format (header required, units MeV and nb):
  sqrt_s,sigma,stat,corr,uncorr

Free parameters (13): M_k, Gamma_k, g_k for the three states, the relative
phases phi_2, phi_3 (phi_1 is fixed to 0), the continuum magnitude c and phase phi_c.

Usage:
  python fit_upsilon_cross_sections.py data.csv
  python fit_upsilon_cross_sections.py --demo          # synthetic demo dataset
  python fit_upsilon_cross_sections.py data.csv --fix-masses --fix-widths --no-running-width --resolution 3.0
Outputs are written to the directory given by --outdir (default fit_results/).
"""

import argparse
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

MEV2_TO_NB = 3.89379338e11  # |A|^2 [MeV^-2] -> nb: 1e6 (-> GeV^-2) * 3.8938e5 nb/GeV^-2
S0_CONTINUUM = 1.0e4

STATES = [
    ("Upsilon(10580) [4S]", 10579.4, 20.5, 0.272e-3),
    ("Upsilon(10753)", 10752.7, 35.5, 0.100e-3),
    ("Upsilon(10860) [5S]", 10885.2, 37.0, 0.310e-3),
]

M_B = 5279.65
S_THRESHOLD = 4.0 * M_B * M_B

N_STATES = 3
IDX_MASS = [0, 3, 6]
IDX_WIDTH = [1, 4, 7]
IDX_G = [2, 5, 8]
IDX_PHI2 = 9
IDX_PHI3 = 10
IDX_C = 11
IDX_PHIC = 12


def running_width(s, mass, gamma, s_thr):
    denom = mass * mass - s_thr
    if denom <= 0.0:
        return np.full_like(s, gamma)
    x = (s - s_thr) / denom
    x = np.clip(x, 0.0, None)
    return gamma * (mass / np.sqrt(s)) * x ** 1.5


def build_model(s_thr=S_THRESHOLD, running=True, resolution=0.0):
    def amplitudes(s, par):
        s = np.asarray(s, dtype=float)
        masses = np.array([par[IDX_MASS[0]], par[IDX_MASS[1]], par[IDX_MASS[2]]])
        widths = np.array([par[IDX_WIDTH[0]], par[IDX_WIDTH[1]], par[IDX_WIDTH[2]]])
        gs = np.array([par[IDX_G[0]], par[IDX_G[1]], par[IDX_G[2]]])
        phases = np.array([0.0, par[IDX_PHI2], par[IDX_PHI3]])
        s_col = s[:, None]
        q = np.sqrt(np.clip(1.0 - s_thr / s, 0.0, None))
        if running:
            gam = np.stack(
                [running_width(s, masses[k], widths[k], s_thr) for k in range(N_STATES)],
                axis=1,
            )
        else:
            gam = np.broadcast_to(widths[None, :], (len(s), N_STATES)).copy()
        denom = masses[None, :] ** 2 - s_col - 1j * masses[None, :] * gam
        res = np.empty((len(s), N_STATES), dtype=complex)
        for k in range(N_STATES):
            q0 = np.sqrt(max(1.0 - s_thr / masses[k] ** 2, 0.0))
            thr_factor = (q / q0) ** 1.5 if q0 > 0.0 else np.ones_like(q)
            res[:, k] = np.sqrt(12.0 * np.pi) * gs[k] * thr_factor * np.exp(1j * phases[k]) / denom[:, k]
        cont = par[IDX_C] * np.exp(1j * par[IDX_PHIC]) * S0_CONTINUUM / s_col * (q ** 3)[:, None]
        return np.concatenate([res, cont], axis=1)

    def sigma(s, par):
        s = np.asarray(s, dtype=float)
        amp = amplitudes(s, par).sum(axis=1)
        return np.abs(amp) ** 2 * MEV2_TO_NB

    def sigma_smeared(e, par, nodes=31):
        if resolution <= 0.0:
            return sigma(e ** 2, par)
        x, w = np.polynomial.hermite_e.hermegauss(nodes)
        s_grid = (np.asarray(e)[:, None] + resolution * x[None, :]) ** 2
        vals = sigma(s_grid.ravel(), par).reshape(s_grid.shape)
        return (vals @ w) / np.sqrt(2.0 * np.pi)

    return amplitudes, sigma, sigma_smeared


def initial_parameters(fix_masses, fix_widths, continuum=True):
    par = np.empty(13)
    lo = np.empty(13)
    hi = np.empty(13)
    for k, (_, m, w, gee) in enumerate(STATES):
        g_init = np.sqrt(gee * 0.5 * w)
        par[IDX_MASS[k]] = m
        par[IDX_WIDTH[k]] = w
        par[IDX_G[k]] = g_init
        if fix_masses:
            lo[IDX_MASS[k]] = hi[IDX_MASS[k]] = m
        else:
            lo[IDX_MASS[k]] = m - 60.0
            hi[IDX_MASS[k]] = m + 60.0
        if fix_widths:
            lo[IDX_WIDTH[k]] = hi[IDX_WIDTH[k]] = w
        else:
            lo[IDX_WIDTH[k]] = 1.0
            hi[IDX_WIDTH[k]] = 150.0
        lo[IDX_G[k]] = 0.0
        hi[IDX_G[k]] = 1.0
    par[IDX_PHI2] = 0.0
    par[IDX_PHI3] = 0.0
    lo[IDX_PHI2] = lo[IDX_PHI3] = -np.pi + 1e-9
    hi[IDX_PHI2] = hi[IDX_PHI3] = np.pi - 1e-9
    par[IDX_C] = 1.0e-3
    lo[IDX_C] = 0.0
    hi[IDX_C] = 0.5
    par[IDX_PHIC] = 0.0
    lo[IDX_PHIC] = -np.pi
    hi[IDX_PHIC] = np.pi
    fixed = np.zeros(13, dtype=bool)
    for k in range(N_STATES):
        if fix_masses:
            fixed[IDX_MASS[k]] = True
        if fix_widths:
            fixed[IDX_WIDTH[k]] = True
    if not continuum:
        par[IDX_C] = 0.0
        par[IDX_PHIC] = 0.0
        fixed[IDX_C] = True
        fixed[IDX_PHIC] = True
    tiny = np.maximum(1e-9 * np.abs(par), 1e-9)
    lo = np.where(fixed, par - tiny, lo)
    hi = np.where(fixed, par + tiny, hi)
    return par, lo, hi, fixed


def load_data(path, input_unit="nb"):
    data = np.genfromtxt(path, delimiter=",", names=True)
    required = ("sqrt_s", "sigma", "stat", "corr", "uncorr")
    for col in required:
        if col not in data.dtype.names:
            raise SystemExit(f"input CSV is missing column '{col}'; required columns: {required}")
    scale = {"nb": 1.0, "pb": 1.0e-3}[input_unit]
    return (
        np.atleast_1d(data["sqrt_s"]).astype(float),
        np.atleast_1d(data["sigma"]).astype(float) * scale,
        np.atleast_1d(data["stat"]).astype(float) * scale,
        np.atleast_1d(data["corr"]).astype(float) * scale,
        np.atleast_1d(data["uncorr"]).astype(float) * scale,
    )


def make_demo_dataset(out_csv, seed=7):
    rng = np.random.default_rng(seed)
    e = np.array(
        [10565.0, 10575.0, 10580.0, 10585.0, 10592.0, 10600.0, 10608.0, 10660.0,
         10690.0, 10700.0, 10710.0, 10720.0, 10730.0, 10740.0, 10750.0, 10753.0,
         10758.0, 10770.0, 10780.0, 10800.0, 10850.0, 10865.0, 10880.0, 10885.0,
         10890.0, 10895.0, 10900.0, 10920.0, 10970.0, 11020.0]
    )
    _, sigma, _ = build_model()
    truth = np.empty(13)
    for k, (_, m, w, gee) in enumerate(STATES):
        truth[IDX_MASS[k]] = m
        truth[IDX_WIDTH[k]] = w
        truth[IDX_G[k]] = np.sqrt(gee * 0.5 * w)
    truth[IDX_PHI2] = 1.2
    truth[IDX_PHI3] = -0.8
    truth[IDX_C] = 2.0e-3
    truth[IDX_PHIC] = 0.6
    xs = sigma(e ** 2, truth)
    xs = np.maximum(xs, 1e-6)
    stat = 0.08 * xs + 0.002 * xs.max()
    corr = 0.06 * xs
    uncorr = 0.03 * xs
    y = xs + rng.normal(0.0, stat)
    y = np.maximum(y, 1e-6)
    header = "sqrt_s,sigma,stat,corr,uncorr"
    np.savetxt(out_csv, np.column_stack([e, y, stat, corr, uncorr]),
               delimiter=",", header=header, comments="", fmt="%.6g")
    print(f"demo dataset written to {out_csv} (synthetic, generated from the PDG-parameter model)")
    return out_csv


def fit(e, y, stat, corr, uncorr, par0, lo, hi, fixed, s_thr, running, resolution):
    v_diag = stat ** 2 + uncorr ** 2
    cov = np.diag(v_diag) + np.outer(corr, corr)
    scale = np.sqrt(np.diag(cov))
    cov_norm = cov / np.outer(scale, scale)
    cov_norm[np.diag_indices_from(cov_norm)] += 1e-12
    chol = np.linalg.cholesky(cov_norm)
    chol_inv = np.linalg.inv(chol)
    _, sigma, sigma_smeared = build_model(s_thr, running, resolution)

    def model(par):
        if resolution > 0.0:
            return sigma_smeared(e, par)
        return sigma(e ** 2, par)

    def residuals(par):
        return chol_inv @ ((y - model(par)) / scale)

    def solve(p0):
        return least_squares(residuals, p0, bounds=(lo, hi),
                             x_scale=np.maximum(np.abs(p0), 1.0), diff_step=1e-6,
                             xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=100000)

    rng = np.random.default_rng(12345)
    free = [i for i in range(13) if not fixed[i]]
    best = solve(par0)
    for _ in range(40):
        p = par0.copy()
        for i in free:
            if i in (IDX_PHI2, IDX_PHI3, IDX_PHIC):
                p[i] = rng.uniform(-np.pi, np.pi)
            else:
                p[i] = lo[i] + rng.uniform(0.05, 0.95) * (hi[i] - lo[i])
        try:
            cand = solve(p)
        except Exception:
            continue
        if cand.cost < best.cost:
            best = cand
    result = best
    chi2 = 2.0 * result.cost
    ndf = len(y) - len(free)
    x_best = result.x

    def chi2_profile(i, val):
        if val < lo[i] - 1e-9 or val > hi[i] + 1e-9:
            return np.inf
        base = x_best.copy()
        base[i] = val
        others = [j for j in free if j != i]
        if not others:
            r = residuals(base)
            return float(r @ r)

        def sub(p):
            xx = base.copy()
            xx[others] = p
            return residuals(xx)

        sol = least_squares(sub, base[others], bounds=(lo[others], hi[others]),
                            x_scale=np.maximum(np.abs(base[others]), 1.0), diff_step=1e-6,
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=50000)
        return float(2.0 * sol.cost)

    def crossing(i, direction):
        if direction < 0 and x_best[i] <= lo[i] + 1e-9:
            return lo[i]
        if direction > 0 and x_best[i] >= hi[i] - 1e-9:
            return hi[i]
        target = chi2 + 1.0
        span = hi[i] - lo[i]
        step = max(0.02 * abs(x_best[i]), 1e-3 * span, 1e-9)
        a = x_best[i]
        b = x_best[i] + direction * step
        fb = chi2_profile(i, b)
        for _ in range(40):
            if fb > target:
                break
            a = b
            step *= 1.8
            nb = x_best[i] + direction * step
            if (direction > 0 and nb > hi[i]) or (direction < 0 and nb < lo[i]):
                nb = hi[i] if direction > 0 else lo[i]
            if abs(nb - b) < 1e-12:
                return None
            b = nb
            fb = chi2_profile(i, b)
        else:
            return None
        inner, outer = a, b
        for _ in range(80):
            m = 0.5 * (inner + outer)
            if chi2_profile(i, m) > target:
                outer = m
            else:
                inner = m
        return 0.5 * (inner + outer)

    prof = {i: (crossing(i, -1), crossing(i, +1)) for i in free}

    try:
        hess = result.jac.T @ result.jac
        dof_scale = max(chi2 / max(ndf, 1), 1.0)
        pcov = np.linalg.pinv(hess) * dof_scale
    except np.linalg.LinAlgError:
        pcov = None
    return result, chi2, ndf, prof, pcov


def wrap_phase(phi):
    return (phi + np.pi) % (2.0 * np.pi) - np.pi


def report(result, prof, pcov, chi2, ndf, fixed, outdir):
    x = result.x
    lines = []
    pval = chi2_dist.sf(chi2, ndf) if ndf > 0 else float("nan")
    lines.append(f"chi2 / ndf = {chi2:.2f} / {ndf}  (p = {pval:.3f})")
    lines.append("")
    lines.append(f"{'parameter':<28}{'value':>14}{'+1sigma':>12}{'-1sigma':>12}")
    lines.append("-" * 66)

    def err_pair(i):
        if fixed[i]:
            return "fixed", ""
        vlo, vhi = prof.get(i, (None, None))
        if vhi is None and vlo is None:
            return "undetermined", ""
        ehi = f"+{vhi - x[i]:.4g}" if vhi is not None else "+inf"
        elo = f"-{x[i] - vlo:.4g}" if vlo is not None else "-atbound"
        return ehi, elo

    for k, (name, _, _, _) in enumerate(STATES):
        mass = x[IDX_MASS[k]]
        width = x[IDX_WIDTH[k]]
        g = x[IDX_G[k]]
        ehi, elo = err_pair(IDX_MASS[k])
        lines.append(f"{name + ' M [MeV]':<28}{mass:>14.3f}{ehi:>12}{elo:>12}")
        ehi, elo = err_pair(IDX_WIDTH[k])
        lines.append(f"{name + ' Gamma [MeV]':<28}{width:>14.3f}{ehi:>12}{elo:>12}")
        ehi, elo = err_pair(IDX_G[k])
        lines.append(f"{name + ' g [MeV]':<28}{g:>14.4e}{ehi:>12}{elo:>12}"
                     f"   [g = sqrt(Gamma_ee * Gamma_f)]")
    ehi, elo = err_pair(IDX_PHI2)
    lines.append(f"{'phi(10753) [rad]':<28}{wrap_phase(x[IDX_PHI2]):>14.3f}{ehi:>12}{elo:>12}")
    ehi, elo = err_pair(IDX_PHI3)
    lines.append(f"{'phi(10860) [rad]':<28}{wrap_phase(x[IDX_PHI3]):>14.3f}{ehi:>12}{elo:>12}")
    ehi, elo = err_pair(IDX_C)
    lines.append(f"{'continuum c':<28}{x[IDX_C]:>14.4e}{ehi:>12}{elo:>12}")
    ehi, elo = err_pair(IDX_PHIC)
    lines.append(f"{'continuum phi_c [rad]':<28}{wrap_phase(x[IDX_PHIC]):>14.3f}{ehi:>12}{elo:>12}")

    lines.append("")
    lines.append("derived partial widths  Gamma_ee * B_f = g^2 / Gamma  (B_f = BF of the fitted final state):")
    lines.append(f"  {'state':<24}{'Gamma_ee*BF [eV]':>18}{'1sigma interval [eV]':>30}")
    for k, (name, _, _, _) in enumerate(STATES):
        g = x[IDX_G[k]]
        gam = x[IDX_WIDTH[k]]
        prod = g * g / gam * 1e6
        if fixed[IDX_G[k]]:
            lines.append(f"  {name:<24}{prod:>18.4f}{'(fixed coupling)':>30}")
            continue
        vlo, vhi = prof.get(IDX_G[k], (None, None))
        if vhi is None and vlo is None:
            lines.append(f"  {name:<24}{prod:>18.4f}{'undetermined':>30}")
            continue
        plo = (vlo * vlo / gam * 1e6) if vlo is not None else 0.0
        phi_ = (vhi * vhi / gam * 1e6) if vhi is not None else float("nan")
        lines.append(f"  {name:<24}{prod:>18.4f}{'[' + f'{plo:.4f}, {phi_:.4f}' + ']':>30}")

    labels = []
    label_by_index = {}
    for k in range(N_STATES):
        label_by_index[IDX_MASS[k]] = f"M{k+1}"
        label_by_index[IDX_WIDTH[k]] = f"G{k+1}"
        label_by_index[IDX_G[k]] = f"g{k+1}"
    label_by_index[IDX_PHI2] = "phi2"
    label_by_index[IDX_PHI3] = "phi3"
    label_by_index[IDX_C] = "c"
    label_by_index[IDX_PHIC] = "phic"
    free = [i for i in range(13) if not fixed[i]]
    labels = [label_by_index[i] for i in free]
    lines.append("")
    lines.append("correlation matrix (" + ", ".join(labels) + ") [pseudo-inverse of a near-singular")
    lines.append("Hessian; treat as indicative -- the profile intervals above are authoritative]:")
    if pcov is not None and free:
        sub = pcov[np.ix_(free, free)]
        d = np.sqrt(np.clip(np.diag(sub), 0.0, None))
        d[d == 0.0] = 1.0
        corrmat = sub / np.outer(d, d)
        header = "        " + "".join(f"{l:>9}" for l in labels)
        lines.append(header)
        for i, lab in enumerate(labels):
            lines.append(f"{lab:<8}" + "".join(f"{corrmat[i, j]:>9.3f}" for j in range(len(labels))))

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(outdir, "fit_results.txt"), "w") as fh:
        fh.write(text + "\n")


def save_curve_and_components(e, result, s_thr, running, resolution, outdir):
    _, sigma, sigma_smeared = build_model(s_thr, running, resolution)
    e_grid = np.linspace(e.min() - 10.0, e.max() + 10.0, 1200)
    fit_curve = sigma_smeared(e_grid, result.x)
    amps = build_model(s_thr, running, 0.0)[0](e_grid ** 2, result.x)
    comps = [np.abs(amps[:, k]) ** 2 * MEV2_TO_NB for k in range(4)]
    np.savetxt(
        os.path.join(outdir, "fit_curve.csv"),
        np.column_stack([e_grid, fit_curve] + comps),
        delimiter=",", header="sqrt_s,total,upsilon10580,upsilon10753,upsilon10860,continuum",
        comments="", fmt="%.6g",
    )
    return e_grid, fit_curve, comps


def run_fit_on_data(csv_path, outdir, fix_masses, fix_widths, running, resolution, continuum=True, input_unit="nb"):
    os.makedirs(outdir, exist_ok=True)
    e, y, stat, corr, uncorr = load_data(csv_path, input_unit)
    par0, lo, hi, fixed = initial_parameters(fix_masses, fix_widths, continuum)
    result, chi2, ndf, prof, pcov = fit(e, y, stat, corr, uncorr, par0, lo, hi, fixed,
                                        S_THRESHOLD, running, resolution)
    report(result, prof, pcov, chi2, ndf, fixed, outdir)
    e_grid, fit_curve, comps = save_curve_and_components(e, result, S_THRESHOLD, running, resolution, outdir)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _, sigma, sigma_smeared = build_model(S_THRESHOLD, running, resolution)
        model_at_data = sigma_smeared(e, result.x)
        total_err = np.sqrt(stat ** 2 + uncorr ** 2 + corr ** 2)
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1]})
        ax.errorbar(e, y, yerr=total_err, fmt="o", color="black", capsize=3, label="data (total unc.)")
        ax.errorbar(e, y, yerr=stat, fmt="none", ecolor="gray", elinewidth=3, alpha=0.4, label="stat. only")
        ax.plot(e_grid, fit_curve, "r-", label="coherent 3-BW fit")
        comp_labels = ["Upsilon(10580) (incoh.)", "Upsilon(10753) (incoh.)",
                       "Upsilon(10860) (incoh.)", "continuum (incoh.)"]
        comp_colors = ["tab:blue", "tab:orange", "tab:green", "tab:gray"]
        shown = comps if continuum else comps[:3]
        for comp, lab, col in zip(shown, comp_labels[:len(shown)], comp_colors[:len(shown)]):
            ax.plot(e_grid, comp, "--", color=col, alpha=0.7, label=lab)
        ax.set_ylabel(r"$\sigma$ [nb]")
        ax.set_ylim(bottom=0.0)
        ax.legend(fontsize=8)
        ax.set_title(r"e$^+$e$^-$ cross section: coherent sum of three Breit-Wigner amplitudes")
        total = np.sqrt(stat ** 2 + uncorr ** 2 + corr ** 2)
        axr.errorbar(e, (y - model_at_data) / total, yerr=stat / total, fmt="o", color="black", capsize=3)
        axr.axhline(0.0, color="r", lw=1)
        axr.set_xlabel(r"$\sqrt{s}$ [MeV]")
        axr.set_ylabel("pull")
        axr.set_ylim(-4, 4)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fit_plot.png"), dpi=150)
        plt.close(fig)
        print(f"plot written to {os.path.join(outdir, 'fit_plot.png')}")
    except Exception as exc:
        print(f"plotting skipped: {exc}")
    print(f"text results written to {os.path.join(outdir, 'fit_results.txt')}")
    print(f"fit curve written to {os.path.join(outdir, 'fit_curve.csv')}")


def main():
    parser = argparse.ArgumentParser(description="Fit cross sections with three interfering Breit-Wigner amplitudes")
    parser.add_argument("data", nargs="?", help="input CSV: sqrt_s,sigma,stat,corr,uncorr (MeV, nb)")
    parser.add_argument("--demo", action="store_true", help="generate and fit a synthetic demo dataset")
    parser.add_argument("--outdir", default="fit_results", help="output directory")
    parser.add_argument("--fix-masses", action="store_true", help="fix resonance masses to the PDG values")
    parser.add_argument("--fix-widths", action="store_true", help="fix resonance widths to the PDG values")
    parser.add_argument("--no-running-width", action="store_true", help="use constant total widths")
    parser.add_argument("--no-continuum", action="store_true",
                        help="drop the non-resonant continuum amplitude (useful for few-point datasets)")
    parser.add_argument("--input-unit", choices=["nb", "pb"], default="nb",
                        help="unit of the input cross sections and errors (converted to nb internally)")
    parser.add_argument("--resolution", type=float, default=0.0,
                        help="Gaussian beam-energy spread sigma_sqrt(s) in MeV (0 disables convolution)")
    args = parser.parse_args()

    if args.demo:
        os.makedirs(args.outdir, exist_ok=True)
        csv_path = os.path.join(args.outdir, "demo_data.csv")
        make_demo_dataset(csv_path)
        run_fit_on_data(csv_path, args.outdir, args.fix_masses, args.fix_widths,
                        not args.no_running_width, args.resolution, not args.no_continuum,
                        args.input_unit)
    elif args.data:
        run_fit_on_data(args.data, args.outdir, args.fix_masses, args.fix_widths,
                        not args.no_running_width, args.resolution, not args.no_continuum,
                        args.input_unit)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
