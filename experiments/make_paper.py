"""Generate the LaTeX macros and tables of the paper from the result files in results/.

Usage: python experiments/make_paper.py [--out DIR]

Writes numbers.tex and the tables tab_*.tex into DIR (default paper/generated). The functions below
also check that the stored certificates fit together (one threshold and one window for the certificates
of the four-dimensional family, the flags of every certificate that is used, the printed boxes).
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import RESULTS, ROOT

OUT = ROOT / "paper" / "generated"

# Published Gaussian-limit values of BlockQuant (arXiv:2605.19972, Appendix H.1, phi_p / p)
# for p = 2 at b = 1 and b = 2.
BLOCKQUANT_PUBLISHED = {(1, 2): 0.363380, (2, 2): 0.107485}
MISSING = "\\textbf{??}"            # placeholder until the result files contain the entry

macros = {}
code_d = {}  # distortion of the code that each certified lower bound is compared with, by dimension p


def load(name):
    return json.load(open(RESULTS / name))


def holdout(stem, keys=("source", "codebook")):
    """Per-replicate MSE from results/<stem>.csv: {key tuple: array ordered by replicate}."""
    acc = defaultdict(dict)
    with open(RESULTS / f"{stem}.csv") as f:
        for r in csv.DictReader(f):
            acc[tuple(r[k] for k in keys)][int(r["replicate"])] = float(r["mse"])
    return {k: np.array([v[i] for i in range(len(v))]) for k, v in acc.items()}


def ci(v):
    """Mean and 95% Student-t interval over independent replicates."""
    v = np.asarray(v, dtype=float)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    t = stats.t.ppf(0.975, len(v) - 1)
    return {"mean": m, "ci95": [m - t * se, m + t * se]}


def sci(x, digits=2):
    return f"\\num{{{x:.{digits}e}}}"


def minus(s):
    """Typeset the minus signs of a formatted number (text mode)."""
    return s.replace("-", "$-$")


def pct(x, digits=2):
    return f"{100 * x:.{digits}f}\\%"


def pct_up(x, digits=2):
    """Percentages used as upper bounds ("within ..."): round up."""
    return f"{np.ceil(100 * x * 10 ** digits) / 10 ** digits:.{digits}f}\\%"


def pct_dn(x, digits=1):
    """Percentages used as lower bounds ("at least ... below"): round down."""
    return f"{np.floor(100 * x * 10 ** digits) / 10 ** digits:.{digits}f}\\%"


def alignment():
    r = load("population/alignment_rslm1.json")["result"]
    macros["AlignRelErr"] = pct_up(r["rel_frobenius_error"], 2)
    try:
        macros["AlignRelErrTwo"] = pct_up(load("population/alignment_rslm2.json")["result"]["rel_frobenius_error"], 1)
    except FileNotFoundError:
        macros["AlignRelErrTwo"] = MISSING


CB_ROWS = [  # (key, label, bits, p)
    ("lloyd_max_b1", "Scalar, $K=2$", 1, 1), ("lloyd_p2", "Lloyd, $K=4$", 1, 2),
    ("lloyd_p4", "Lloyd, $K=16$", 1, 4), ("rslm1", "RSLM1 table", 1, 4), ("c16", "C16-4D", 1, 4),
    ("c16_dspec", "C16-4D, parameters for $D$", 1, 4),
    ("lloyd_max_b2", "Scalar, $K=4$", 2, 1), ("lloyd_p2_b2", "Lloyd, $K=16$", 2, 2),
    ("rslm2", "RSLM2 table", 2, 2), ("c16_2d", "C16-2D", 2, 2),
    ("c16_2d_dspec", "C16-2D, parameters for $D$", 2, 2)]


def codebooks():
    d = load("population/codebooks.json")
    p = d["protocol"]
    macros["CbStarts"] = str(p["starts"])
    macros["CbTrain"] = f"2^{{{p['n_train'].bit_length() - 1}}}"
    macros["CbHoldReps"] = str(p["holdout_reps"])
    macros["CbHoldN"] = f"2^{{{p['holdout_n'].bit_length() - 1}}}"
    macros["CbMaxIter"] = fmt_int(p['max_iter'])
    G, S = "gaussian", f"sphere_D{p['dim']}"
    macros["CbDim"] = str(p["dim"])
    macros["LloydFourAlign"] = pct_up(d["results"][G]["lloyd_p4_alignment_to_c16"]["rel_frobenius_error"], 2)
    v = holdout("population/codebooks_holdout")
    v.update(holdout("population/codebooks_dimension_specific"))
    diff = lambda src, a, b: ci(v[src, a] - v[src, b])["mean"]
    macros["LloydFourExcess"] = sci(diff(G, "lloyd_p4", "c16"))
    macros["RslmExcessCb"] = sci(diff(G, "rslm1", "c16"))
    rows = []
    for bits in (1, 2):
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{bits} bit{'s' if bits > 1 else ''} per dimension}}}} \\\\")
        for key, label, b, pdim in CB_ROWS:
            if b != bits:
                continue
            cells = []
            for src in (G, S):
                if (src, key) in v:
                    h = ci(v[src, key])
                    cells.append(f"{h['mean']:.6f} & [{h['ci95'][0]:.6f}, {h['ci95'][1]:.6f}]")
                else:
                    cells.append("--- &")
            if key in ("c16_dspec", "c16_2d_dspec"):
                rows.append(f"{label} & {pdim} & {cells[0]} & {cells[1]} & --- \\\\")
                continue
            pub = BLOCKQUANT_PUBLISHED.get((b, pdim)) if key in ("lloyd_p2", "lloyd_p2_b2") else None
            pub = "---" if pub is None else f"{pub:.6f}" + ("$^\\dagger$" if b == 2 else "")
            rows.append(f"{label} & {pdim} & {cells[0]} & {cells[1]} & {pub} \\\\")
    (OUT / "tab_codebooks.tex").write_text("\n".join(rows) + "\n")
    macros["GainOverScalar"] = pct(1 - v[G, "c16"].mean() / v[G, "lloyd_max_b1"].mean(), 1)
    d2 = ci(v[S, "lloyd_p2_b2"] - v[S, "c16_2d_dspec"])
    macros["DspecTwoLloyd"] = sci(d2["mean"], 1)
    macros["FixedTwoLloyd"] = sci(diff(S, "lloyd_p2_b2", "c16_2d"), 1)
    macros["GainTwoScalar"] = pct(1 - v[G, "c16_2d"].mean() / v[G, "lloyd_max_b2"].mean(), 1)
    macros["RslmTwoExcessCb"] = sci(diff(G, "rslm2", "c16_2d"))
    macros["LloydTwoExcessCb"] = sci(diff(G, "lloyd_p2_b2", "c16_2d"))
    # 95% intervals of these four paired differences (Gaussian source), in the exponent of the mean
    for name, a, b in (("LloydFourExcess", "lloyd_p4", "c16"), ("RslmExcessCb", "rslm1", "c16"),
                       ("LloydTwoExcessCb", "lloyd_p2_b2", "c16_2d"), ("RslmTwoExcessCb", "rslm2", "c16_2d")):
        c = ci(v[G, a] - v[G, b])
        k = int(np.floor(np.log10(abs(c["mean"]))))
        lo, hi = (x / 10 ** k for x in c["ci95"])
        assert lo > 0
        macros[name + "Ci"] = f"[{lo:.2f},\\,{hi:.2f}]\\times10^{{{k}}}"


def planar_params():
    """Table tab:planar-params: T3S1 optimum per D in the convention of C16-2D."""
    d = load("numerics/planar_optimum.json")
    loss = d["finite_d_loss_of_gaussian_optimum"]
    rot = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
    rows = []
    for r in sorted((r for r in d["families"] if r["family"] == "T3S1"), key=lambda r: r["D"] or np.inf):
        s, q = np.array(r["params"][:3]), np.array(r["params"][3:])
        if (s < 0).sum() != 1:       # rotation by pi: same code, opposite signs
            s, q = -s, -q
        s = np.sort(s)
        # the orbit point of q with polar angle in [0, 60 degrees]
        q = next(v for R in rot for v in (R @ q, R @ (q * [1, -1]))
                 if 0 <= np.degrees(np.arctan2(v[1], v[0])) <= 60)
        D = r["D"]
        label = "$\\infty$ (Gaussian)" if D is None else str(D)
        exc = "---" if D is None else sci(loss[str(D)], 1)
        rows.append(f"{label} & " + " & ".join(minus(f"{v:.6f}") for v in (*s, *q)) + f" & {r['distortion']:.8f} & {exc} \\\\")
    (OUT / "tab_planar_params.tex").write_text("\n".join(rows) + "\n")


def sig_up(x, n=2):
    """x > 0 rounded up to n significant digits, as a \\num argument (upper bounds)."""
    k = int(np.floor(np.log10(x)))
    m = np.ceil(round(x / 10 ** k * 10 ** (n - 1), 9)) / 10 ** (n - 1)
    if m >= 10:
        m, k = m / 10, k + 1
    return f"\\num{{{m:.{n - 1}f}e{k}}}"


def fmt_int(n):
    """Integer for running text: no separator up to four digits, thin spaces from five digits on."""
    s = str(int(n))
    if len(s) <= 4:
        return s
    parts = []
    while s:
        parts.append(s[-3:]); s = s[:-3]
    return "\\,".join(reversed(parts))


def fix_dn(x, d):
    return f"{np.floor(x * 10 ** d) / 10 ** d:.{d}f}"


def fix_up(x, d):
    return f"{np.ceil(x * 10 ** d) / 10 ** d:.{d}f}"


def finite_d():
    """Section sec:finite-d and Table tab:radii (C16-4D at the exact marginal), Appendix app:family."""
    r = load("numerics/radii_finite_dim.json")
    dims = {d["D"]: d for d in r["dims"]}
    rows = []
    for D, d in sorted(dims.items(), key=lambda kv: kv[0] or np.inf):
        e = d["evaluations"]["D_specific_rounded6"]
        label = "$\\infty$ (Gaussian)" if D is None else str(D)
        exc = "---" if D is None else sci(d["gain_D_specific_vs_v1"], 1)
        rows.append(f"{label} & {e['rho']:.6f} & {e['gamma']:.6f} & {d['evaluations']['D_specific']['mse_order256']:.8f} & {exc} \\\\")
    (OUT / "tab_radii.tex").write_text("\n".join(rows) + "\n")
    gain = {D: d["gain_D_specific_vs_v1"] for D, d in dims.items() if D is not None}
    macros["RadiiLossSixteen"] = sci(gain[16], 1)
    macros["RadiiLossOneTwentyEight"] = sci(gain[128], 1)
    macros["RadiiLossLarge"] = sci(max(v for D, v in gain.items() if D >= 256), 1)
    assert max(gain.values()) < 1e-7                      # Discussion: "below 10^{-7} for D >= 16"
    # agreement of the order-256 rule with the two-panel order-128 rule (Appendix app:family)
    ev = [d["evaluations"] for d in dims.values()]
    dd = max(abs(x[k]["mse_order256"] - x[k]["mse_composite128"]) for x in ev for k in x)
    de = max(abs((x["gaussian_v1"]["mse_order256"] - x["D_specific"]["mse_order256"])
                 - (x["gaussian_v1"]["mse_composite128"] - x["D_specific"]["mse_composite128"])) for x in ev)
    macros["RadiiRuleDiff"], macros["RadiiRuleDiffExcess"] = sig_up(dd), sig_up(de)
    q = load("numerics/radii_rqmc_D16.json")
    s = q["summary"]["gaussian_v1_minus_D_specific"]
    macros["RqmcDiff"] = sci(s["mean"], 2)
    macros["RqmcLo"], macros["RqmcHi"] = f"{s['ci95'][0] * 1e8:.2f}", f"{s['ci95'][1] * 1e8:.2f}"
    macros["RqmcScrambles"] = str(q["scrambles"])
    macros["RqmcPoints"] = f"2^{{{q['points_per_scramble'].bit_length() - 1}}}"
    # one-bit scalar quantizer at the exact marginal: (E|X_1| - sqrt(2/pi))^2, X_1 = sqrt(D) U_1
    from scipy.special import gammaln
    ex = lambda D: np.sqrt(D / np.pi) * np.exp(gammaln(D / 2) - gammaln((D + 1) / 2))
    macros["ScalarLossOneTwentyEight"] = sci((ex(128) - np.sqrt(2 / np.pi)) ** 2, 1)
    macros["ScalarLossSixteen"] = sci((ex(16) - np.sqrt(2 / np.pi)) ** 2, 1)
    # C16-2D (planar_optimum.json)
    p = load("numerics/planar_optimum.json")
    loss = {int(k): v for k, v in p["finite_d_loss_of_gaussian_optimum"].items()}
    dist = {r["D"]: r["distortion"] for r in p["families"] if r["family"] == "T3S1"}
    macros["PlanarLossSixteen"] = sci(loss[16], 1)
    macros["PlanarLossSixtyFour"] = sci(loss[64], 1)
    macros["PlanarLossOneTwentyEight"] = sci(loss[128], 1)
    macros["PlanarLossLargeUp"] = sig_up(max(v for D, v in loss.items() if D >= 128))
    assert max(v / dist[D] for D, v in loss.items() if D >= 128) <= 1e-4    # "relative loss at most 10^{-4}"
    # local analysis at D in {16, 64, 200, 768}
    ref = load("numerics/numerics_hessian_c16.json")["refinement"]
    fam = {D: load(f"numerics/numerics_finite_d_family_D{D}.json")["results"][f"D{D}"] for D in (16, 64, 200, 768)}
    macros["FiniteMoveRho"] = sig_up(max(abs(f["rho"] - ref["rho_star"]) for f in fam.values()))
    macros["FiniteMoveGamma"] = sig_up(max(abs(f["gamma"] - ref["gamma_star"]) for f in fam.values()))
    eig = [f["rules"]["medium"]["eigenvalues_58"][0] for f in fam.values()]
    assert min(min(f["rules"]["medium"]["eigenvalues_58"]) for f in fam.values()) > 0
    macros["FiniteEigLo"], macros["FiniteEigHi"] = fix_dn(min(eig), 6), fix_up(max(eig), 6)
    runs = {len(load(f"numerics/numerics_search_D{D}.json")["outcomes"]) for D in fam}
    assert len(runs) == 1
    macros["FiniteSearchRuns"] = str(runs.pop())
    comp = load("numerics/numerics_competitors_finite_d.json")
    c16 = next(c for c in comp["results"] if c["D"] == 16)      # best origin-free competitor at D = 16
    assert c16["ok"] and c16["min_eig58"] > 0 and min(c16["norms"]) > 1
    macros["FiniteCompetitorSixteen"] = sci(c16["F_minus_c16_D"], 1)
    s = load("numerics/numerics_search_D16.json")
    rnd = set(s["protocol"]["random_families"])
    basin = {c["id"] for c in s["clusters"] if c["align_to_c16_rms"] < 0.3}
    starts = [o for o in s["outcomes"] if o["family"] in rnd]
    macros["FiniteBasinSixteen"] = pct(sum(o["cluster"] in basin for o in starts) / len(starts), 1)


# Structure of the local minima in Table tab:minima; None = described from the codebook norms
MINIMA_STRUCTURE = ["origin, 6 axis points, 9 product points", "origin, simplex, 10 negated edge midpoints",
                    None, None]


def evidence():
    """Sections sec:local and sec:searches: Hessian, multistart search (Table tab:minima) and the planar search."""
    h = load("numerics/numerics_hessian_c16.json")
    fine, med = h["exact"]["fine"], h["exact"]["medium"]
    # multiplicities forced by the symmetry group: a check of the floating-point Hessian (Appendix sec:hessquad)
    hm = load("numerics/numerics_hessian_multiplicities.json")
    assert hm["group_order"] == 72 and len(hm["trials"]) == 3
    assert all(t["multiplicities"] == {"1": 4, "2": 1, "4": 13} and t["eigenvalues"] == 58 for t in hm["trials"])
    macros["HessRuleDiff"] = sig_up(max(abs(fine["D"] - med["D"]),
                                        h["quadrature_error"]["eigenvalue_differences"]["medium_vs_fine"]), 1)
    macros["HessIdentities"] = f"10^{{{int(np.ceil(np.log10(max(fine['identities'].values()))))}}}"
    ref = h["refinement"]
    macros["HessRho"], macros["HessGamma"] = f"{ref['rho_star']:.9f}", f"{ref['gamma_star']:.9f}"
    macros["HessD"] = f"{fine['D']:.12f}"
    ev = sorted(fine["all_eigenvalues"])
    assert all(abs(x) < 1e-12 for x in ev[:6]) and ev[6] > 1e-3
    macros["HessZero"] = sig_up(max(abs(x) for x in ev[:6]), 1)
    macros["HessEigLo"], macros["HessEigHi"] = fix_dn(min(fine["eigenvalues_58"]), 7), fix_up(max(fine["eigenvalues_58"]), 7)
    from collections import Counter
    cl = h["eigenvalue_clusters_fine"]
    assert len(cl) == 18 and Counter(c["multiplicity"] for c in cl) == {4: 13, 1: 4, 2: 1}
    fd = {r["direction"]: r for r in h["monte_carlo"]["finite_differences"] if r["h"] == 1e-3}
    assert all(fd[f"eig{k:02d}"]["fd_rayleigh"]["ci95"][0] <= fd[f"eig{k:02d}"]["exact_rayleigh"]
               <= fd[f"eig{k:02d}"]["fd_rayleigh"]["ci95"][1] for k in range(18))
    # multistart search (attribution of outcomes to polished end points)
    s = load("numerics/numerics_search_gauss.json")
    out = s["outcomes"]
    where = {(c, smp): i for i, f in enumerate(s["finals"]) for c, smp in f["sources"]}
    ok = [i for i, f in enumerate(s["finals"]) if f["max_abs_grad"] < 1e-8 and f["min_eig58"] > 0]
    count = Counter(where.get((o["cluster"], o["sample"])) for o in out)
    restart = [o for o in out if o["phase"] == "restart"]
    polished = {c for c, _ in where}
    unpol = [c for c in s["clusters"] if c["id"] not in polished]
    assert s["protocol"]["hop_k"] == 12 and len(polished) == s["protocol"]["polish"]
    macros["SearchRuns"] = str(len(out))
    macros["SearchRestart"] = str(len(restart))
    macros["SearchFamilies"] = str(len({o["family"] for o in restart}))
    macros["SearchHop"] = str(len(out) - len(restart))
    macros["SearchClusters"] = str(len(s["clusters"]))
    macros["SearchPolished"] = str(len(polished))
    macros["SearchMinimaRuns"] = str(sum(count[i] for i in ok))
    bad = [i for i in range(len(s["finals"])) if i not in ok]
    macros["SearchOtherRuns"] = str(sum(count[i] for i in bad))
    macros["SearchOtherPoints"] = str(len(bad))
    d_c16 = min(f["D_medium"] for f in s["finals"] if f["align_to_c16_rms"] < 1e-6)
    gap = min(s["finals"][i]["D_medium"] for i in bad) - d_c16       # a lower bound: round down
    assert gap > 0
    k = int(np.floor(np.log10(gap)))
    macros["SearchOtherMinExcess"] = f"\\num{{{np.floor(gap / 10 ** k * 10) / 10:.1f}e{k}}}"
    # follow-up: restarts from the non-converged points and from two displaced copies of each
    fu = load("numerics/numerics_followup_gauss.json")
    d_m3 = sorted(s["finals"][i]["D_medium"] for i in ok)[2]            # third minimum of Table tab:minima
    ends = defaultdict(set)
    for r in fu["results"]:
        if r["max_abs_grad"] < 1e-8 and r["min_eig58"] > 0:
            ends[r["start"].rsplit("_", 1)[0]].add("C" if abs(r["D"] - d_c16) < 1e-8 else
                                                   "M3" if abs(r["D"] - d_m3) < 1e-8 else "other")
    assert len(fu["selected"]) == len(bad) == len(ends) and all(len(v) == 1 and "other" not in v for v in ends.values())
    to_c = sum(v == {"C"} for v in ends.values())
    macros["SearchFollowC"] = {1: "one"}[to_c]
    macros["SearchFollowM"] = str(len(ends) - to_c)
    # restarts that did not pass the checks of Observation obs:search; every point has one that passed (assert above)
    n_fail = sum(not (r["max_abs_grad"] < 1e-8 and r["min_eig58"] > 0) for r in fu["results"])
    macros["SearchFollowRuns"] = str(len(fu["results"]))
    macros["SearchFollowFail"] = {4: "four"}[n_fail]
    macros["SearchUnpolRuns"] = str(count[None])
    # runs started from random codebooks, and how many of them end at C16-4D
    rf = set(s["protocol"]["random_families"])
    rand = [o for o in restart if o["family"] in rf]
    c16_final = next(i for i in ok if s["finals"][i]["align_to_c16_rms"] < 1e-6)
    macros["SearchRandomRuns"] = str(len(rand))
    per = {f: sum(o["family"] == f for o in rand) for f in rf}
    assert len(set(per.values())) == 1                  # the same number of runs per random family
    macros["SearchRandomFamilies"] = {8: "eight"}[len(rf)]
    macros["SearchRandomPerFamily"] = str(next(iter(per.values())))
    macros["SearchRandomHits"] = str(sum(where.get((o["cluster"], o["sample"])) == c16_final for o in rand))
    macros["SearchUnpolClusters"] = str(len(unpol))
    macros["SearchUnpolMin"] = fix_dn(min(c["f_eval_rep"] for c in unpol), 4)
    assert len(ok) == len(MINIMA_STRUCTURE)
    finals = sorted((s["finals"][i] | {"runs": count[i]} for i in ok), key=lambda f: f["D_medium"])
    d0 = finals[0]["D_medium"]
    assert finals[0]["align_to_c16_rms"] < 1e-6 and all(f["D_medium"] >= d0 for f in finals)
    rows = []
    for k, (f, struct) in enumerate(zip(finals, MINIMA_STRUCTURE)):
        name = "C16\\nobreakdash-4D" if k == 0 else f"M{k + 1}"
        exc = "---" if k == 0 else sci(f["D_medium"] - d0)
        if struct is None:
            nrm = np.linalg.norm(np.asarray(f["C"], float), axis=1)
            assert nrm.min() > 0.5                       # no codeword at the origin
            struct = f"no codeword at the origin; norms {np.floor(nrm.min() * 1000) / 1000:.3f} to {np.ceil(nrm.max() * 1000) / 1000:.3f}"
        rows.append(f"{name} & {struct} & {f['D_medium']:.12f} & {exc} & {f['runs']} \\\\")
    (OUT / "tab_minima.tex").write_text("\n".join(rows) + "\n")
    # planar search (Observation obs:planar)
    p = load("numerics/planar_search.json")
    o = load("numerics/planar_optimum.json")
    e = sorted(o["gaussian_optimum"]["full_hessian_eigenvalues"])
    assert abs(e[0]) < 1e-10 and e[1] > 0
    macros["PlanarEigLo"], macros["PlanarEigHi"] = fix_dn(e[1], 7), fix_up(e[-1], 7)
    t3 = next(f for f in o["families"] if f["family"] == "T3S1" and f["D"] is None)
    macros["PlanarFamEigLo"] = fix_dn(min(t3["family_hessian_eigenvalues"]), 4)
    macros["PlanarFamEigHi"] = fix_up(max(t3["family_hessian_eigenvalues"]), 4)
    macros["PlanarSearchRuns"] = str(p["starts"])
    m = p["minima"]
    assert abs(m[0]["D"] - o["gaussian_optimum"]["distortion"]) < 1e-9 and all(x["D"] > m[0]["D"] for x in m[1:])
    assert m[2]["rotations"] == [5]                                    # "with fivefold symmetry"
    macros["PlanarSearchHits"] = str(m[0]["runs"])
    for k, name in ((1, "PlanarNextA"), (2, "PlanarNextB"), (3, "PlanarNextC")):
        macros[name] = f"{m[k]['D']:.7f}"
    # their floating-point Hessians: one zero eigenvalue (rotations) and 31 positive ones
    nh = load("numerics/planar_next_hessians.json")["end_points"]
    assert [r["index"] for r in nh] == [1, 2, 3] and all(abs(r["D"] - m[r["index"]]["D"]) < 1e-9 for r in nh)
    for r in nh:
        w = sorted(r["eigenvalues"])
        assert len(w) == 32 and abs(w[0]) < 1e-8 and w[1] > 1e-4
    macros["PlanarFamStarts"] = str(o["starts_per_family"])
    for fam, name in (("T1S2", "PlanarTOneSTwo"), ("T5", "PlanarTFive")):
        f = next(f for f in o["families"] if f["family"] == fam and f["D"] is None)
        assert min(f["full_hessian_eigenvalues"]) < -1e-6               # saddle point of the full problem
        macros[name] = f"{f['distortion']:.7f}"


def misc_text():
    """Numbers in Sections sec:construction, sec:experiments and sec:discussion not covered above."""
    dstar = load("certified/certified_point_v1.json")["D"][0]
    d2 = load("certified/certified_planar_optimum.json")["D_at_six_decimal_parameters"][0]
    # six-point orbit of C16-2D (Section sec:planar): norm and angle of q from the six-decimal parameters
    x, y = (float(t) for t in load("certified/certified_planar_optimum.json")["six_decimal_parameters"][3:])
    macros["PlanarQNorm"], macros["PlanarQAngle"] = f"{np.hypot(x, y):.6f}", f"{np.degrees(np.arctan2(y, x)):.2f}"
    macros["BqPubOne"] = f"{BLOCKQUANT_PUBLISHED[1, 2]:.6f}"
    macros["BqPubTwo"] = f"{BLOCKQUANT_PUBLISHED[2, 2]:.6f}"
    macros["BqPubTwoGap"] = sci(d2 - BLOCKQUANT_PUBLISHED[2, 2], 1)
    p = load("numerics/planar_optimum.json")
    d1536 = next(r["distortion"] for r in p["families"] if r["family"] == "T3S1" and r["D"] == 1536)
    gap = d1536 - BLOCKQUANT_PUBLISHED[2, 2]
    assert gap > 0
    macros["BqPubTwoGapFinite"] = f"\\num{{{gap:.0e}}}"
    # Discussion: Lloyd p = 4 and RSLM1 within ... of C16-4D (upper ends of the 95% intervals)
    w = holdout("population/codebooks_holdout")
    hi = max(ci(w["gaussian", k] - w["gaussian", "c16"])["ci95"][1] for k in ("lloyd_p4", "rslm1"))
    macros["WithinFour"] = sig_up(hi)
    macros["WithinFourPct"] = pct_up(float(sig_up(hi)[5:-1]) / dstar, 3)
    # Discussion: RSLM2 above C16-2D, in percent of the certified distortion (sample of tab:codebooks)
    macros["RslmTwoGapPct"] = pct(ci(w["gaussian", "rslm2"] - w["gaussian", "c16_2d"])["mean"] / d2, 2)
    # Pages-Printems grids (Section sec:tables)
    b = load("bounds/bounds.json")["results"]["paired_mc"]["grid_minus_C16"]
    macros["PpGap"] = sci(b["mean"], 1)
    macros["PpGapLo"] = f"{(b['mean'] - b['half_width95']) * 1e6:.1f}"
    macros["PpGapHi"] = f"{(b['mean'] + b['half_width95']) * 1e6:.1f}"
    pp2 = p["pages_printems_16_2"]
    macros["PpPlanarGap"] = sci(pp2["distortion"] - load("numerics/planar_search.json")["minima"][0]["D"], 1)
    macros["PpPlanarGrad"] = sci(pp2["max_abs_gradient"], 1)
    from c16.align import align
    from c16.codebooks import c16_2d
    grid2 = np.loadtxt(ROOT / "data" / "pages_printems" / "16_2_nopti")[:-1, 1:3]   # last row: totals
    macros["PpPlanarAlign"] = pct_up(align(grid2, c16_2d(), starts=256, seed=0)["rel_frobenius_error"], 2)
    grid = np.loadtxt(ROOT / "data" / "pages_printems" / "16_4_nopti")[:-1, 1:5]     # last row: totals
    r = np.sort(np.linalg.norm(grid, axis=1))
    assert len(r) == 16 and r[0] < 0.1 and r[6] - r[1] < 0.01 and r[15] - r[7] < 0.02
    macros["PpNormOrigin"], macros["PpNormInner"], macros["PpNormOuter"] = f"{r[0]:.4f}", f"{r[1:7].mean():.3f}", f"{r[7:].mean():.3f}"


LOC_RADIUS = Fraction(9, 10 ** 7)     # half-width of the box stated in Theorem thm:cert-local


def theorem_constants():
    """Constants in the statements and proofs of the certified theorems (Section sec:optimality,
    Appendix app:certified), rounded in the direction that keeps each statement valid."""
    f = load("certified/certified_family_optimum.json")["local"]
    k = f["krawczyk_small"]
    c, box = k["centre"], k["box"]
    hw = (box[1] - box[0]) / 2
    assert abs(hw - 1e-6) < 1e-12
    macros["LocCentreRho"], macros["LocCentreOmega"] = f"{c[0]:.8f}", f"{c[1]:.8f}"
    macros["LocCentreRhoTen"], macros["LocCentreOmegaTen"] = f"{c[0]:.10f}", f"{c[1]:.10f}"
    for x, (lo, hi), K in ((macros["LocCentreRho"], box[:2], k["K"][0]), (macros["LocCentreOmega"], box[2:], k["K"][1])):
        X = Fraction(x)
        assert Fraction(lo) < X - LOC_RADIUS and X + LOC_RADIUS < Fraction(hi)          # inside the Krawczyk box
        assert X - LOC_RADIUS < Fraction(K[0]) and Fraction(K[1]) < X + LOC_RADIUS      # contains the enclosure
    macros["LocRadius"] = f"\\num{{{float(LOC_RADIUS):.0e}}}"
    # smallest distance from the theorem box to the boundary of the Krawczyk box B (a lower bound: round down)
    gap = min(min(X - LOC_RADIUS - Fraction(lo), Fraction(hi) - X - LOC_RADIUS)
              for X, (lo, hi) in ((Fraction(macros["LocCentreRho"]), box[:2]), (Fraction(macros["LocCentreOmega"]), box[2:])))
    e = int(np.floor(np.log10(float(gap))))
    macros["LocBoxMargin"] = f"{int(np.floor(float(gap) / 10 ** e))}\\times10^{{{e}}}"
    r = load("certified/certified_family_optimum.json")["local_refined"]["box"]
    macros["LocRefineRadius"] = sig_up((r[1] - r[0]) / 2, 1)
    assert f["hessian_positive_definite"]
    macros["LocDetLower"] = fix_dn(f["hessian_det_lower"], 4)
    # rounded certified distortions (abstract, introduction, Table tab:codebooks)
    d4 = load("certified/certified_family_optimum.json")["local"]["Dstar"]
    d2 = load("certified/certified_planar_optimum.json")["D_critical_point"]
    assert f"{d4[0]:.10f}" == f"{d4[1]:.10f}" and f"{d2[0]:.11f}" == f"{d2[1]:.11f}"
    macros["CertDFour"], macros["CertDTwo"] = f"{d4[0]:.10f}", f"{d2[0]:.11f}"
    # far-field window (Lemma lem:farfield)
    ff = load("certified/certified_farfield.json")
    w = ff["window"]
    assert all(w["check_a"]) and all(w["check_b"])
    U = ff["U"]
    macros["FarU"] = repr(U)
    macros["FarUShort"] = fix_dn(U, 13)
    for name, x, dlo, dhi in (("Amin", w["a_min"], 3, 7), ("Bmin", w["b_min"], 4, 7),
                              ("Amax", w["a_max"], 4, 2), ("Bmax", w["b_max"], 4, 2)):
        lo, hi = fix_dn(x, dlo), fix_up(x, dhi)
        assert Fraction(lo) < Fraction(x) < Fraction(hi)
        macros[f"Far{name}Lo"], macros[f"Far{name}Hi"] = lo, hi
    G = ff["Gamma_lower"]
    macros["FarGamma"] = fix_dn(G, 6)
    assert ff["gA"]["intervals"] == ff["gP"]["intervals"]
    macros["FarIntervals"] = str(ff["gA"]["intervals"])
    cells = ff["gA"]["cells"] + ff["gP"]["cells"]
    lo, hi = min(x[0] for x in cells), max(x[1] for x in cells)
    macros["FarCellLo"], macros["FarCellHi"] = f"{lo:g}", f"{hi:g}"
    macros["FarSupA"], macros["FarSupP"] = fix_up(ff["gA"]["sup_upper"], 6), fix_up(ff["gP"]["sup_upper"], 6)
    needA, needP = G - ff["gP"]["sup_upper"], G - ff["gA"]["sup_upper"]
    macros["FarNeedA"], macros["FarNeedP"] = fix_dn(needA, 4), fix_dn(needP, 4)
    oa, op = w["gA_bounds_outside"], w["gP_bounds_outside"]
    assert max(oa) < needA and max(op) < needP
    for name, x in (("FarOutAlo", oa[0]), ("FarOutAhi", oa[1]), ("FarOutPlo", op[0]), ("FarOutPhi", op[1])):
        macros[name] = fix_up(x, 4)
    # global optimum of the family (Theorem thm:cert-global)
    gi = load("certified/certified_global_inner.json")
    go = load("certified/certified_global_outer.json")
    assert gi["positive_definite"] and gi["contains_Pi_s"] and go["inner_box_a_beta"] == gi["box_a_beta"]
    macros["PiRadius"] = f"\\num{{{gi['R']:.0e}}}"
    macros["PiCentre"] = "({:.11f},\\,{:.11f})".format(*gi["centre_a_beta"])
    macros["GlobalRootGrid"], macros["GlobalInner"] = str(go["root_grid"]), str(go["inner_boxes"])
    dsix = load("certified/certified_point_v1.json")["D"][1]
    macros["DsixUpper"] = fix_up(dsix, 14)
    assert U > float(macros["DsixUpper"])
    hb = gi["hessian_box"]
    iv = {k: (Fraction(fix_dn(hb[k][0], 6)), Fraction(fix_up(hb[k][1], 6))) for k in ("aa", "ab", "bb")}
    for k, name in (("aa", "PiHaa"), ("ab", "PiHab"), ("bb", "PiHbb")):
        macros[name] = f"[{fix_dn(hb[k][0], 6)},{fix_up(hb[k][1], 6)}]"
    absab = max(abs(iv["ab"][0]), abs(iv["ab"][1]))
    det = iv["aa"][0] * iv["bb"][0] - absab ** 2
    tr = iv["aa"][1] + iv["bb"][1]
    macros["PiDetLo"] = fix_dn(float(det) - 1e-15, 4)
    macros["PiTrace"] = f"{float(tr):.6f}"
    assert Fraction(macros["PiTrace"]) == tr and Fraction(macros["PiDetLo"]) <= det
    macros["PiLamLo"] = fix_dn(float(Fraction(macros["PiDetLo"]) / tr) - 1e-15, 4)
    assert Fraction(macros["PiLamLo"]) <= Fraction(macros["PiDetLo"]) / tr and Fraction(macros["PiLamLo"]) > 0
    macros["PiHabAbs"] = fix_up(float(absab), 6)
    macros["PiHaaLo"], macros["PiHbbLo"] = fix_dn(hb["aa"][0], 6), fix_dn(hb["bb"][0], 6)
    # Theorem thm:cert-planar
    p = load("certified/certified_planar_optimum.json")
    tb = p["theorem_box"]
    assert p["all_checks_pass"] and p["values_finite"]
    assert p["krawczyk"] and p["hessian_positive_definite"] and tb["inside_krawczyk_box_and_contains_enclosure"]
    macros["PlanarBoxRadius"] = f"\\num{{{tb['radius']:.1e}}}"
    # the box as printed (decimal radius and centre) lies inside the Krawczyk box and contains the enclosure
    rp, rk = Fraction(f"{tb['radius']:.1e}"), Fraction(p["krawczyk_box_radius"])
    for c10, s0, (lo_, hi_) in zip(tb["centre"], p["start"], p["critical_point"]):
        assert abs(Fraction(c10) - Fraction(s0)) + rp < rk - Fraction(1, 10 ** 12)
        assert Fraction(c10) - rp < Fraction(lo_) and Fraction(hi_) < Fraction(c10) + rp
    macros["PlanarBoxCentre"] = ",\\ ".join(tb["centre"])
    macros["PlanarKrawczykRadius"] = f"10^{{{int(round(np.log10(p['krawczyk_box_radius'])))}}}"
    assert p["krawczyk_box_radius"] == 10.0 ** int(round(np.log10(p["krawczyk_box_radius"])))
    macros["PlanarEnclWidth"] = sig_up(max(b - a for a, b in p["critical_point"]), 1)
    macros["PlanarEnclDist"] = sig_up(tb["max_distance_centre_to_enclosure_end"], 1)


def cross_checks():
    """Appendix app:certified, Cross-Checks: certified enclosures against the floating-point references
    (log of test_fam_c.py) and explicit Monte Carlo (log of mc_check.py)."""
    import ast
    import re
    pat = re.compile(r"^(c16|aligned) a=(\S+) b=(\S+) pieces=\d+: D \[(\S+),(\S+)\] ref (\S+); "
                     r"da \[(\S+),(\S+)\] ref (\S+); db \[(\S+),(\S+)\] ref (\S+);")
    rows = [m.groups() for line in open(RESULTS / "certified" / "logs" / "certified_test_fam.log")
            if (m := pat.match(line))]
    macros["CrossPairsFam"] = str(sum(r[0] == "c16" for r in rows))
    macros["CrossPairsAl"] = str(sum(r[0] == "aligned" for r in rows))
    gap = lambda r, i: max(float(r[i]) - float(r[i + 2]), float(r[i + 2]) - float(r[i + 1]), 0.0)  # distance to enclosure
    assert all(gap(r, 3) == 0 for r in rows)                                 # every reference distortion is enclosed
    gmiss = [r for r in rows if gap(r, 6) > 0 or gap(r, 9) > 0]
    assert {(r[0], r[1], r[2]) for r in gmiss} == {("c16", "1.69785", "1.7083841254823229"), ("c16", "1.7", "1.7")}
    macros["CrossGradMiss"] = {2: "two"}[len(gmiss)]
    opt = next(r for r in gmiss if r[1] == "1.69785")
    coin = next(r for r in gmiss if r[1] == "1.7")
    macros["CrossGradGapOpt"] = sig_up(max(gap(opt, 6), gap(opt, 9)), 1)
    macros["CrossGradGapCoin"] = sig_up(max(gap(coin, 6), gap(coin, 9)), 1)
    # size of the quadrature error of the reference derivatives at these two pairs (ref_rule_check.py):
    # change of the reference under a finer rule (two panels of 256 nodes instead of one), rounded down
    rr = load("certified/certified_ref_rule_check.json")
    assert rr["reference_rule"] == [256, 1]
    rule = lambda r, n, p: next(x for x in rr["rows"] if (x["nodes"], x["panels"]) == (n, p)
                                and (repr(x["a"]), repr(x["b"])) == (r[1], r[2]))
    for r, name in ((opt, "Opt"), (coin, "Coin")):
        base, fine = rule(r, 256, 1), rule(r, 256, 2)
        assert (repr(base["da"]), repr(base["db"])) == (r[8], r[11])       # the reference of the comparison
        change = {6: abs(fine["da"] - base["da"]), 9: abs(fine["db"] - base["db"])}
        assert all(change[i] > gap(r, i) for i in (6, 9))                  # more than the distance to the enclosure
        m = min(change.values()); k = int(np.floor(np.log10(m)))
        macros[f"RefRuleChange{name}"] = f"\\num{{{np.floor(m / 10 ** k * 10) / 10:.1f}e{k}}}"
    # with 8 panels of 512 nodes, the distortion and both derivatives lie inside the enclosures at both pairs
    fgap = lambda r, i, v: max(float(r[i]) - v, v - float(r[i + 1]), 0.0)          # distance of v to the enclosure
    for r in (opt, coin):
        f = rule(r, 512, 8)
        assert all(fgap(r, i, f[k]) == 0 for i, k in ((3, "D"), (6, "da"), (9, "db")))
    mc = [ast.literal_eval(l) for l in open(RESULTS / "certified" / "logs" / "certified_mc_check.log") if l.startswith("{")]
    z = []
    for m in mc:
        r = next(r for r in rows if r[0] == m["family"] and abs(float(r[1]) - m["a"]) < 1e-9 and abs(float(r[2]) - m["b"]) < 1e-9)
        z.append(abs(m["mc_mean"] - (float(r[3]) + float(r[4])) / 2) / m["mc_stderr"])
    macros["CrossZLo"], macros["CrossZHi"] = fix_dn(min(z), 1), fix_up(max(z), 1)
    macros["CrossPairsMc"] = {5: "five"}[len(mc)]


def bounds():
    """Theorem thm:cert-lower (validated); gap decomposition (float values)."""
    r = load("bounds/bounds.json")["results"]
    # certified lower bounds: printed values are rounded so that the printed statements are implied
    c = load("certified/certified_cap_dual.json")
    assert c["all_checks_pass"]
    d_four = load("certified/certified_family_optimum.json")["local"]["Dstar"][1]
    d_two = load("certified/certified_planar_optimum.json")["D_at_six_decimal_parameters"][1]
    slacks = []
    for tag, key, d_code in (("Four", "c16_4d", d_four), ("Two", "c16_2d", d_two)):
        e = c[key]
        assert e["ok"] and e["K"] == 16
        lb = fix_dn(e["lower_bound_per_dim"], 5)
        macros[f"CertLower{tag}"] = lb
        macros[f"CertLower{tag}Gap"] = pct_up(1 - float(lb) / d_code, 2)
        code_d[{"Four": 4, "Two": 2}[tag]] = d_code
        macros[f"CapSup{tag}"] = fix_up(e["sup_W_certified_upper"], 7)
        slacks.append(e["sup_W_certified_upper"] - e["float_sup_W"])
        macros[f"CapMean{tag}"] = fix_dn(e["mean_lambda"][0], 6)
        assert (float(macros[f"CapMean{tag}"]) - 16 * float(macros[f"CapSup{tag}"])) / e["p"] >= float(lb)
        macros[f"CapKnots{tag}"] = str(e["knots"])
        macros[f"CapSpacing{tag}"] = f"{float(Fraction(e['knot_spacing'])):g}"
        macros[f"CapT{tag}"] = str(e["T"])
        macros[f"CapIntervals{tag}"] = fmt_int(e["intervals_accepted"])
    k16c = load("certified/certified_cap_dual_k16.json")
    slacks += [k16c[k]["sup_W_certified_upper"] - k16c[k]["float_sup_W"] for k in ("k16_p8", "k16_p15")]
    assert all(abs(x - 1e-5) < 1e-12 for x in slacks)      # S = floating-point maximum + slack
    macros["CapSlack"] = sci(1e-5, 0)
    macros["CapCertMinutes"] = str(int(np.ceil((c["c16_4d"]["seconds"] + c["c16_2d"]["seconds"]) / 60)))
    g = r["gap_decomp"]
    macros["BoundCapOpt"] = f"{g['cap_bound_optimized_areas']:.5f}"
    d = g["cap_bound_actual_areas"] - g["cap_bound_optimized_areas"]
    macros["BoundCapDiff"] = f"{d / 10 ** np.floor(np.log10(d)):.0f}\\times10^{{{int(np.floor(np.log10(d)))}}}"


def certified_4d():
    """Counts and margins of the four-dimensional certificates."""
    a = load("certified/certified_aligned_bound.json")
    o = load("certified/certified_global_outer.json")
    assert a["complete"] and o["complete"] and o["recheck"]
    ff = load("certified/certified_farfield.json")       # one threshold and one window for the three certificates
    win = [ff["window"][k] for k in ("a_min", "a_max", "b_min", "b_max")]
    assert o["U"] == ff["U"] and o["window_a_b"] == win
    assert a["family"] == "aligned" and a["U"] == ff["U"] and a["window_a_b"] == win
    macros["AlignedBoxes"] = str(a["boxes"])
    macros["AlignedMinLower"] = f"{np.floor(a['min_D_lower'] * 1e6) / 1e6:.6f}"
    macros["GlobalBoxes"] = str(o["accepted"])
    macros["GlobalVertices"] = str(o["vertices"])
    m = o["min_margin_over_U"]; k = int(np.floor(np.log10(m)))
    macros["GlobalMargin"] = f"{np.floor(m / 10 ** k * 10) / 10:.1f}\\times10^{{{k}}}"
    pp = load("bounds/bounds.json")["results"]["pp_grid"]
    macros["AlignRelErrPP"] = pct_up(pp["rel_frobenius_error"], 2)
    # tolerances of the cubature (on the integral over the cube), as stored with each certificate
    gi = load("certified/certified_global_inner.json")
    tols = sorted(v["tol"] for v in o["vertex_list"])
    macros["TolPoint"] = sci(load("certified/certified_point_v1.json")["tol_F"], 0)
    macros["TolHess"], macros["TolThird"] = sci(gi["h_tol"], 0), sci(gi["t_tol"], 0)
    assert {t["tol"] for t in gi["tasks"]} == {gi["h_tol"], gi["t_tol"]}
    macros["TolAligned"] = sci(a["tol"], 0)
    k = int(np.floor(np.log10(tols[0])))
    macros["TolVertexLo"] = f"\\num{{{np.floor(tols[0] / 10 ** k * 10) / 10:.1f}e{k}}}"     # rounded down
    macros["TolVertexHi"] = sci(tols[-1], 0)
    # precision of the Arb runs behind the lower bounds (both result files)
    c = load("certified/certified_cap_dual.json")
    assert c["arb_precision_bits"] == load("certified/certified_cap_dual_k16.json")["arb_precision_bits"]
    macros["CapPrec"] = str(c["arb_precision_bits"])


def enclosures():
    """Enclosures stated in Theorems cert-local and cert-planar (outward rounding)."""
    lo = lambda x, d: f"{np.floor(x * 10 ** d) / 10 ** d:.{d}f}"
    hi = lambda x, d: f"{np.ceil(x * 10 ** d) / 10 ** d:.{d}f}"
    def sig_up(x, n=2):
        k = int(np.floor(np.log10(x)))
        return f"{np.ceil(x / 10 ** k * 10 ** (n - 1)) / 10 ** (n - 1):.{n - 1}f}\\times10^{{{k}}}"
    f = load("certified/certified_family_optimum.json")
    r = f["local_refined"]["minimizer"]
    macros["FamRhoLo"], macros["FamRhoHi"] = lo(r["rho"][0], 10), hi(r["rho"][1], 10)
    macros["FamGammaLo"], macros["FamGammaHi"] = lo(r["gamma"][0], 10), hi(r["gamma"][1], 10)
    dstar = f["local"]["Dstar"]
    dsix = load("certified/certified_point_v1.json")["D"]
    macros["FamDLo"] = lo(min(dstar[0], dsix[0]), 13)
    macros["FamDHi"] = hi(max(dstar[1], dsix[1]), 13)
    macros["FamExcess"] = sig_up(dsix[1] - dstar[0])
    p = load("certified/certified_planar_optimum.json")
    macros["PlanarDLo"], macros["PlanarDHi"] = lo(p["D_at_six_decimal_parameters"][0], 14), hi(p["D_at_six_decimal_parameters"][1], 14)
    macros["PlanarGap"] = sig_up(p["gap_upper_bound"])


def planar_full_hessian():
    """Theorem thm:local for p = 2."""
    d = load("certified/certified_planar_full_hessian.json")
    assert d["positive_definite_on_complement"] and d["gram_positive_definite"]
    piv = d["cholesky_pivots_lower_min"]
    e10 = int(np.floor(np.log10(piv)))
    macros["FullHessPivot"] = f"\\num{{{np.floor(piv / 10 ** e10 * 10) / 10:.1f}e{e10}}}"


def full_hessian_4d():
    """Theorem thm:local for p = 4 (Appendix sec:full4-cert)."""
    d = load("certified/certified_c16_4d_full_hessian.json")
    assert d["all_checks_pass"] and d["positive_definite_on_complement"] and d["gram_positive_definite"]
    assert d["all_pairs_covered"] and d["integrals"]["non_finite"] == 0 and d["group_elements"] == 72
    piv = d["cholesky_pivots_lower_min"]
    e10 = int(np.floor(np.log10(piv)))
    macros["FourHessPivot"] = f"\\num{{{np.floor(piv / 10 ** e10 * 10) / 10:.1f}e{e10}}}"
    macros["FourHessCube"] = str(d["cube_half_width"])
    orbits = d["pair_orbits"]
    assert sum(o["pairs"] for o in orbits) == 120
    macros["FourHessOrbits"] = str(len(orbits))
    macros["FourHessFacetOrbits"] = str(sum(o["outer_polytope_has_interior"] for o in orbits))
    assert all(o["polygons_inner"] > 0 for o in orbits if o["outer_polytope_has_interior"])   # the inner one as well
    macros["FourHessFacetPairs"] = str(d["pairs_with_facet"])
    macros["FourHessRadius"] = sig_up(d["hessian_entry_radius_max"])
    macros["FourHessIntegrals"] = str(d["integrals"]["count"])
    macros["FourHessPrec"] = str(d["arb_precision_bits"])


def planar_class():
    """Theorems thm:global-planar and thm:other-planar (Appendixes sec:planar-bounds, sec:planar-class-cert)."""
    from fractions import Fraction
    def dec(fr):                                   # exact decimal expansion of a fraction with denominator 2^a 5^b
        q = Fraction(fr); n = 0
        while (q * 10 ** n).denominator != 1:
            n += 1
        return f"{float(q):.{n}f}"
    ff = load("certified/certified_planar_farfield.json")
    cov = {f: load(f"certified/certified_planar_cover_{f}.json") for f in ("T5", "T1S2", "T3S1")}
    ih = load("certified/certified_planar_inner_hessian.json")
    ic = load("certified/certified_planar_inner_cover.json")
    opt = load("certified/certified_planar_optimum.json")
    assert ff["all_checks_pass"] and ih["all_checks_pass"] and ic["all_checks_pass"]
    assert all(c["all_checks_pass"] and c["family"] == f for f, c in cov.items())
    U = {c["U"] for c in cov.values()}
    assert len(U) == 1
    U = Fraction(U.pop()); Up = Fraction(ic["U_prime"])
    # the thresholds lie above the certified upper ends of the distortion of C16-2D
    assert opt["D_at_six_decimal_parameters"][1] < Up < U and opt["D_critical_point"][1] < Up
    macros["PlanarU"], macros["PlanarUInner"] = dec(U), dec(Up)
    cap = load("certified/certified_cap_dual.json")["c16_2d"]
    assert ff["mean_lambda_lower"] == cap["mean_lambda"][0] and ff["sup_W_upper"] == cap["sup_W_certified_upper"]
    macros["PlFarF"] = fix_up(ff["f_6_upper"], 6)
    macros["PlFarMargin"] = fix_dn(min(ff["margins_T6_lower"]), 4)
    macros["PlFarMarginThm"] = fix_dn(min(ff["margins_T6_lower"]), 3)
    for f, name in (("T5", "TFive"), ("T1S2", "TOneSTwo"), ("T3S1", "TThreeSOne")):
        macros[f"PlCover{name}"] = fmt_int(cov[f]["leaves"]["passed"])
    slack = min(c["smallest_slack"] for c in cov.values()); k = int(np.floor(np.log10(slack)))
    macros["PlCoverSlack"] = f"\\num{{{np.floor(slack / 10 ** k * 10) / 10:.1f}e{k}}}"
    macros["PlCoverPrec"] = str(cov["T5"]["arb_precision_bits"])
    assert ih["inner_div"] == 64 and ic["inner_div"] == 64 and ih["sub_boxes"] == 8 ** 5
    assert ih["sub_boxes_not_shown_positive_definite"] == 0 and ih["critical_point_image_in_B1"]
    macros["PlInnerBoxes"] = fmt_int(ih["sub_boxes"])
    piv = ih["cholesky_pivots_lower_min"]; k = int(np.floor(np.log10(piv)))
    macros["PlInnerPivot"] = f"\\num{{{np.floor(piv / 10 ** k * 10) / 10:.1f}e{k}}}"
    macros["PlInnerLeaves"] = fmt_int(ic["leaves"]["passed"])
    macros["PlInnerInB"] = str(ic["leaves"]["inner"])
    assert ic["leaves"]["other"] == 0 and ic["corners_without_value"] == 0
    slack = ic["smallest_slack"]; k = int(np.floor(np.log10(slack)))
    macros["PlInnerSlack"] = f"\\num{{{np.floor(slack / 10 ** k * 10) / 10:.1f}e{k}}}"


def certificate_costs():
    """Cost of the certificates: recorded run time times worker processes, in process-hours (rounded up)."""
    def run_seconds(o):
        """Wall time of the run: the top-level "seconds" if present, else the sum of the phase timings
        in nested dicts (per-task timings inside lists are already contained in these)."""
        if isinstance(o.get("seconds"), (int, float)):
            return o["seconds"]
        return sum(v if k.endswith("seconds") and isinstance(v, (int, float)) else
                   run_seconds(v) if isinstance(v, dict) else 0.0 for k, v in o.items())
    cost = {}
    for f in sorted((RESULTS / "certified").glob("certified_*.json")):
        d = json.loads(f.read_text())
        argv = d.get("environment", {}).get("argv", []) if isinstance(d.get("environment"), dict) else []
        flag = next((x for x in ("--workers", "--threads") if x in argv), None)   # processes or OpenMP threads
        workers = int(argv[argv.index(flag) + 1]) if flag else 1
        cost[f.stem] = run_seconds(d) * workers / 3600
    macros["CertMaxCoreHours"] = str(int(np.ceil(max(cost.values()))))


def k16_family():
    """C16-8D (cross-polytope) and C16-16D (simplex): radii, distortions, certified lower bounds and
    Hessian certificates; table of the K = 16 family."""
    h = load("certified/certified_k16_hessian.json")
    macros["KHessPrec"] = str(h["arb_precision_bits"])
    # the dual bound applied directly in sixteen dimensions (floating point; Section sec:lower)
    d16 = load("numerics/k16_family/dual_bound/dual_p16_K16.json")
    assert (d16["p"], d16["K"]) == (16, 16)
    c = load("certified/certified_cap_dual_k16.json")
    assert h["all_checks_pass"] and c["all_checks_pass"]
    sx, cr = h["simplex16_R16"], h["cross8_R8"]
    r_s, r_c = sx["radius"], cr["radius"]
    assert round(r_s[0], 7) == round(r_s[1], 7) and round(r_c[0], 7) == round(r_c[1], 7)
    macros["KSimplexRadius"], macros["KCrossRadius"] = f"{r_s[0]:.7f}", f"{r_c[0]:.7f}"
    d_cross = (1 - r_c[1] ** 2 / 8, 1 - r_c[0] ** 2 / 8)
    d_s15 = (1 - r_s[1] ** 2 / 15, 1 - r_s[0] ** 2 / 15)
    d_s16 = (1 - r_s[1] ** 2 / 16, 1 - r_s[0] ** 2 / 16)
    assert round(d_s15[0], 7) == round(d_s15[1], 7)
    for name, d in (("KCrossD", d_cross), ("KSimplexDSixteen", d_s16)):
        assert round(d[0], 7) == round(d[1], 7)
        macros[name] = f"{d[0]:.7f}"
    for tag, key in (("Simplex", sx), ("Cross", cr)):
        piv = key["cholesky_pivots_lower_min"]
        macros[f"KHessPivot{tag}"] = fix_dn(piv, 4)
        macros[f"KRotDim{tag}"] = str(key["rotation_rank"])
    code_d[8], code_d[16] = d_cross[0], d_s16[0]
    for tag, key, p, d in (("Eight", "k16_p8", 8, d_cross), ("Fifteen", "k16_p15", 15, d_s15)):
        e = c[key]
        assert e["ok"] and e["K"] == 16 and e["p"] == p
        lb = fix_dn(e["lower_bound_per_dim"], 5)
        assert (e["mean_lambda"][0] - 16 * e["sup_W_certified_upper"]) / p >= float(lb)
        macros[f"KLower{tag}"] = lb
        if p == 8:                # for p = 16 the gap is set below, from the bound by projection
            macros["KLowerEightGap"] = pct_up(1 - float(lb) / d[1], 2)   # 1 - L/D increases with D: the upper end
        macros[f"KCapKnots{tag}"] = str(e["knots"])
        macros[f"KCapMean{tag}"] = fix_dn(e["mean_lambda"][0], 6)
        macros[f"KCapSup{tag}"] = fix_up(e["sup_W_certified_upper"], 7)
        assert (float(macros[f"KCapMean{tag}"]) - 16 * float(macros[f"KCapSup{tag}"])) / p >= float(lb)
        macros[f"KCapT{tag}"] = str(e["T"])
    macros["KCapMinutes"] = str(int(np.ceil((c["k16_p8"]["seconds"] + c["k16_p15"]["seconds"]) / 60)))
    lb16 = fix_dn(c["k16_p15"]["lower_bound_per_dim_p16_by_projection"], 5)
    macros["KLowerSixteen"], macros["KLowerSixteenGap"] = lb16, pct_up(1 - float(lb16) / d_s16[1], 2)
    assert d16["bound_per_dim"] < float(lb16)             # the projection from p = 15 is sharper
    # multistart Lloyd search in eight dimensions (Observation obs:search8); floating point, not certified
    g = RESULTS / "numerics" / "gpu_search" / "p8_K16"
    run = next(csv.DictReader(open(g / "lloyd.csv")))
    z = np.load(g / "lloyd_p8_K16.npz")
    tr = np.sort(z["all_train"])
    near = tr[tr < tr[0] + 1e-3]
    assert int(run["p"]) == 8 and int(run["K"]) == 16 and len(tr) == int(run["restarts"])
    for C in z["codebooks"]:                        # every kept end point is a cross-polytope
        nrm = np.linalg.norm(C, axis=1)
        U = C / nrm[:, None]
        Gm = U @ U.T
        np.fill_diagonal(Gm, 0.0)
        assert np.all(np.abs(nrm / r_c[0] - 1) < 0.01)
        assert np.all((Gm < -0.99).sum(1) == 1) and np.all(np.abs(Gm[Gm > -0.99]) < 0.02)
    best = float(run["best_test"])
    assert abs(best - z["test"][int(np.argmin(z["train"]))]) < 1e-12   # test value of the best training run
    assert np.all(np.abs(z["test"] - d_cross[0]) < 2 * z["se"])       # all kept end points match C16-8D
    macros["LloydEightRuns"], macros["LloydEightNear"] = str(len(tr)), str(len(near))
    macros["LloydEightKept"] = str(len(z["codebooks"]))
    macros["LloydEightSpread"] = sci(float(near.max() - near.min()), 1)
    macros["LloydEightTrainExp"] = str(int(np.log2(int(run["n_train"]))))
    macros["LloydEightTestExp"] = str(int(np.log2(int(run["n_test"]))))
    macros["LloydEightTest"] = f"{best:.7f}"
    macros["LloydEightSe"] = sci(float(run["se"]), 1)
    rows = {r["p"]: r for r in load("numerics/k16_family/rates.json")["rows"]}
    names = {1: "scalar, 16 levels", 2: "C16\\nobreakdash-2D", 4: "C16\\nobreakdash-4D",
             8: "C16\\nobreakdash-8D (cross-polytope)", 16: "C16\\nobreakdash-16D (simplex)"}
    lower = {1: "--", 2: macros["CertLowerTwo"], 4: macros["CertLowerFour"], 8: macros["KLowerEight"],
             16: macros["KLowerSixteen"]}            # certified lower bounds of Theorem thm:cert-lower
    # gaps below the code, relative to its distortion: certified lower bound (rounded up, as in the
    # text) and rate-distortion bound (rounded down); the scalar row has no certified lower bound
    lgap = {1: "--", 2: macros["CertLowerTwoGap"], 4: macros["CertLowerFourGap"], 8: macros["KLowerEightGap"],
            16: macros["KLowerSixteenGap"]}
    out = []
    for p in (1, 2, 4, 8, 16):
        r = rows[p]
        rdgap = pct_dn(1 - 2 ** (-8 / p) / (code_d[p] if p > 1 else r['D']))
        out.append(f"{p} & {r['rate']:g} & {names[p]} & {r['D']:.7f} & {lower[p]} & {lgap[p]} & "
                   f"{2 ** (-2 * r['rate']):.5f} & {rdgap} \\\\")
    (OUT / "tab_k16_family.tex").write_text("\n".join(out) + "\n")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT))
    OUT = Path(ap.parse_args().out)
    OUT.mkdir(parents=True, exist_ok=True)
    alignment()
    codebooks()
    planar_params()
    finite_d()
    evidence()
    misc_text()
    theorem_constants()
    cross_checks()
    certificate_costs()
    planar_full_hessian()
    full_hessian_4d()
    planar_class()
    bounds()
    certified_4d()
    enclosures()
    k16_family()
    # largest gap between a certified lower bound and a code, over p = 2, 4, 8, 16 (rounded up)
    gaps = [float(macros[k].rstrip("\\%")) for k in ("CertLowerTwoGap", "CertLowerFourGap", "KLowerEightGap", "KLowerSixteenGap")]
    macros["KMaxGap"] = f"{np.ceil(max(gaps) * 100) / 100:.2f}\\%"
    # gap between the rate-distortion bound 2^(-8/p) and the same codes (abstract, contributions)
    rd = [1 - 2 ** (-8 / p) / code_d[p] for p in (2, 4, 8, 16)]
    macros["RDGapMin"], macros["RDGapMax"] = pct_dn(min(rd)), pct_dn(max(rd))
    for name, g in zip(("Two", "Four", "Eight", "Sixteen"), rd):   # per dimension (Section VI-A)
        macros[f"RDGap{name}"] = pct_dn(g)
    lines = ["% Generated by experiments/make_paper.py; do not edit."]
    for k in sorted(macros):
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 1} macros to {OUT}")


if __name__ == "__main__":
    main()
