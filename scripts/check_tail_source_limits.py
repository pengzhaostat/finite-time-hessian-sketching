"""Deterministic check of the tail-source results (Proposition D.7, Section 3.2, Appendix D.10); no sampling.

Uses the H.7 problems exactly as run in TAIL_ONLY_H7_CONTRACT_20261107.md: power_law_head_problem(d=1e4, m=16,
exponent=a, source="tail") gives the spectrum, lambda = 0.25 * fold(full spectrum) and the realized initial
Newton-energy source. The tail is binned into geometric levels; each level carries the realized source energy of its
coordinates. The head carries no source energy.

Two deterministic models of the sketched spectrum:
  A. proportional limit (the setting of Proposition D.7 and of Appendix F.3): the tail forms the bulk and the six head
     eigenvalues are vanishing spikes, so mu_0 and a_- are the fold and lower edge of the tail alone;
  B. finite-size equivalent: the six head eigenvalues enter the spectrum with weight 1/d each, so mu_0 is the fold
     of the full spectrum, as in the H.7 problem code.
lambda is H.7's in both models (lambda/mu_0 = 0.25 in B; larger in A, where mu_0 is smaller).

Checks, with src/hessian_ft_debiasing/benchmark_v2/general_tail.py:
  1. edge limit (Lemma D.9): max over levels of |(L_h/L_hmin) / ((1 + h/mu_0)/(1 + hmin/mu_0))^(-2) - 1|, with hmin the
     smallest tail level, for the shift nu = a_- + mu_0/2, as the exposure E = t (nu - a_-) grows;
  2. losses on the source: the stable-endpoint floor J(r_{mu_0}), the edge limit J(r_e), the best past-edge FT pair of
     a diagnostic search with exposure at most 12 and no time limit, and the best pair of the deterministic analog of
     H.7's 300-candidate grid (scripts/run_exposed_head_large_d.py::method_config and methods.py: times
     geomspace(0.03, 128, 25)/ref, ref = max(median sketched eigenvalue, lambda); shifts {0, lambda, 0.1 ref, ref,
     10 ref}; past-edge exposures {0, 1.5, 3, 4.5, 6, 9, 12}), with the worker minimum replaced by a_- and the median
     taken from the limiting spectral law of the sketched matrix (the lifted measure at h = 0);
  3. the source weight in the band [0, mu_0 - 2 lambda] of Proposition D.7, and the lifted-measure masses (should be 1).
Output: TAIL_SOURCE_LIMIT_CHECK.md in --output (default my_runs/appendix_checks). Takes several minutes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hessian_ft_debiasing.benchmark_v2.general_tail import (Spectrum, companion_transform, edge_grid,  # noqa: E402
                                                             finite_time_filter, shape_loss)
from hessian_ft_debiasing.benchmark_v2.power_law_head import power_law_head_problem  # noqa: E402

D, M, LEVELS, CAP, POINTS = 10000, 16, 160, 12., 20000
EXPONENTS = (0.5, 0.6, 0.75, 0.9)


def h7_tail_source(exponent):
    """Binned tail levels, their spectral weights, the realized source weights, the head, lambda and the fold."""
    problem = power_law_head_problem(d=D, m=M, exponent=exponent, source="tail")
    k = problem.metadata["head_count"]
    h, lam = problem.diagonal, problem.regularization
    energy = problem.linear**2 / (h + lam)          # Newton energy of the gradient at x = 0
    if energy[:k].sum() > 1e-12 * energy.sum():
        raise ValueError("the tail source should carry no head energy")
    tail, e_tail = h[k:], energy[k:]
    edges = np.geomspace(tail.min() * (1 - 1e-12), tail.max() * (1 + 1e-12), LEVELS + 1)
    idx = np.clip(np.searchsorted(edges, tail, side="right") - 1, 0, LEVELS - 1)
    counts = np.bincount(idx, minlength=LEVELS)
    keep = counts > 0
    levels = np.bincount(idx, weights=tail, minlength=LEVELS)[keep] / counts[keep]
    w = np.bincount(idx, weights=e_tail, minlength=LEVELS)[keep]
    return levels, counts[keep] / D, w / w.sum(), h[:k], lam, problem.metadata["fold"]


def analyse(spec, levels, w, lam):
    mu0, edge = spec.fold, spec.lower_edge
    grid = edge_grid(spec, points=POINTS)
    v = companion_transform(spec, grid)
    bulk = v.imag > 1e-7
    # lifted-measure densities of the tail levels (all are levels of the spectrum, so no atoms)
    dens = np.where(bulk[None, :], (v[None, :] / (1 + levels[:, None] * v[None, :])).imag / np.pi, 0.)
    mass = np.trapezoid(dens, grid, axis=1)

    def response(nu, t):
        return (levels + lam) * np.trapezoid(dens * finite_time_filter(grid, nu, t)[None, :], grid, axis=1)

    shape = (1 + levels / mu0) ** -2
    deviation = {}
    nu = edge + mu0 / 2
    for E in (6, 12, 24, 48):
        L = response(nu, E / (nu - edge)) / (levels + lam)
        deviation[E] = float(np.max(np.abs((L / L[0]) / (shape / shape[0]) - 1)))
    best = (np.inf, None)
    for beta in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        nu_b = edge + beta * mu0
        for E in np.linspace(0.25, CAP, 48):
            t = E / (nu_b - edge)
            loss = shape_loss(response(nu_b, t), w)
            if loss < best[0]:
                best = (loss, (beta, float(E), float(t * lam)))
    # deterministic analog of H.7's grid; the median comes from the spectral law of B (lifted measure at h = 0)
    esd = np.where(bulk, v.imag / np.pi, 0.)
    cdf = np.concatenate([[0.], np.cumsum(0.5 * (esd[1:] + esd[:-1]) * np.diff(grid))])
    ref = max(float(np.interp(0.5 * cdf[-1], cdf, grid)), lam)
    times = np.geomspace(0.03, 128., 25) / ref
    pairs = [(-alpha, t, 0.) for alpha in np.unique([0., lam, .1 * ref, ref, 10 * ref]) for t in times]
    pairs += [(edge + e / t, t, e) for e in (0., 1.5, 3., 4.5, 6., 9., 12.) for t in times]
    grid_best = min((shape_loss(response(nu_p, t_p), w), (nu_p, t_p, e_p)) for nu_p, t_p, e_p in pairs)
    r_end, r_edge = (levels + lam) / (levels + mu0), (levels + lam) * shape
    band = levels <= mu0 - 2 * lam
    return dict(mu0=mu0, edge=edge, lam_ratio=lam / mu0, band_weight=float(w[band].sum()),
                mass=(float(mass.min()), float(mass.max())), deviation=deviation,
                j_end=shape_loss(r_end, w), j_edge=shape_loss(r_edge, w), best=best, ref=ref,
                grid_best=grid_best, grid_tmax_lam=float(times[-1] * lam),
                j_end_band=shape_loss(r_end[band], w[band]), j_edge_band=shape_loss(r_edge[band], w[band]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "my_runs" / "appendix_checks")
    args = parser.parse_args()
    lines = ["# Tail-source results: deterministic check on the H.7 tail-only problems (generated; do not edit)", "",
             "Generated by `scripts/check_tail_source_limits.py`. Problems: "
             "`power_law_head_problem(d=10^4, m=16, exponent=a, source=\"tail\")`, as run under "
             "`TAIL_ONLY_H7_CONTRACT_20261107.md`; lambda = 0.25 x fold of the full spectrum (H.7's value); the source "
             "is the realized initial Newton energy (none on the head); the tail is binned into geometric levels. "
             "Model A = proportional limit (tail = bulk, head = vanishing spikes; the setting of Proposition D.7). "
             "Model B = finite-size equivalent (the six head eigenvalues in the spectrum with weight 1/d each). "
             "Exposure E = t (nu - a_-) for a shift alpha = -nu past the lower edge a_-; the H.7 runs cap it at 12. "
             "J = Var_w r / E_w r^2.", "",
             "## Losses on the H.7 tail-only source", "",
             "| exponent | model | mu_0 | lambda/mu_0 | weight in band | endpoint floor J(r_mu0) | edge limit J(r_e) | "
             "floor / edge limit | diagnostic best, E <= 12, no time limit (nu - a_-, E, t lambda) | "
             "best on the H.7-grid analog (pair, t lambda) | floor / H.7-grid best |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    details = []
    for exponent in EXPONENTS:
        levels, p_tail, w, head, lam, fold_full = h7_tail_source(exponent)
        models = {"A": Spectrum(levels, p_tail, D / M),
                  "B": Spectrum(np.r_[levels, head], np.r_[p_tail, np.full(len(head), 1. / D)], D / M)}
        for name, spec in models.items():
            res = analyse(spec, levels, w, lam)
            loss, (beta, E, tlam) = res["best"]
            g_loss, (g_nu, g_t, g_e) = res["grid_best"]
            g_pair = (f"past the edge, E = {g_e:g}" if g_nu > res["edge"] + 1e-12 else
                      "at the edge" if abs(g_nu - res["edge"]) <= 1e-12 else f"alpha = {-g_nu:.3g}")
            lines.append(f"| {exponent} | {name} | {res['mu0']:.4g} | {res['lam_ratio']:.3f} | {res['band_weight']:.4f} | "
                         f"{res['j_end']:.4g} | {res['j_edge']:.4g} | {res['j_end'] / res['j_edge']:.1f} | "
                         f"{loss:.4g} ({beta} mu_0, {E:.2f}, {tlam:.0f}) | {g_loss:.4g} ({g_pair}, {g_t * lam:.3g}) | "
                         f"{res['j_end'] / g_loss:.1f} |")
            details.append(f"| {exponent} | {name} | {res['edge']:.4g} | {res['ref']:.4g} | {res['grid_tmax_lam']:.3g} | "
                           + " | ".join(f"{res['deviation'][E]:.3g}" for E in (6, 12, 24, 48))
                           + f" | {res['mass'][0]:.4f}-{res['mass'][1]:.4f} | {res['j_end_band']:.4g} | "
                           f"{res['j_edge_band']:.4g} |")
            if name == "B":
                details[-1] += f" fold(binned) {res['mu0']:.5g} vs problem code {fold_full:.5g} |"
            print(f"exponent {exponent} model {name} done", flush=True)
    lines += ["", "## Edge limit (Lemma D.9), the H.7 time scale, masses and band-only losses", "",
              "Deviation = max over levels of |(L_h/L_hmin) / ((1 + h/mu_0)/(1 + hmin/mu_0))^(-2) - 1| at "
              "nu = a_- + mu_0/2, with hmin the smallest tail level. ref = median of the limiting sketched spectrum "
              "(or lambda if larger); the H.7 grid's largest time is 128/ref.", "",
              "| exponent | model | a_- | ref | largest grid t times lambda | dev. E=6 | E=12 | E=24 | E=48 | "
              "lifted masses | J(r_mu0) on band part | J(r_e) on band part |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"] + details
    u, l = np.array([0.0, 0.5]), 0.25
    lines += ["", "## Two-point illustration (h = 0 and h = mu_0/2, equal Newton energy, lambda = mu_0/4)", "",
              f"- J(r_mu0) = {shape_loss((u + l) / (u + 1), [1, 1]):.4f}; J(r_e) = "
              f"{shape_loss((u + l) / (1 + u) ** 2, [1, 1]):.4f}"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "TAIL_SOURCE_LIMIT_CHECK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
