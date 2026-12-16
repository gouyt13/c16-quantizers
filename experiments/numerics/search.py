"""Deliverable 2 (and 3 with --D): multistart search for 16-point quantizers of N(0, I_4)
(or of the exact scaled 4-coordinate marginal f_{4,D}).

Protocol
  * Two independent training samples (n_train points each, fixed for all starts: common random
    numbers); start k uses sample k mod 2. A third independent evaluation sample (n_eval) scores
    every outcome on common points.
  * Starts: the catalog in starts.py (random and structured), replicated --reps times
    (random families --rand-reps times); then a basin-hopping phase of --hop-m perturbed
    restarts (sigma 0.1, 0.2, 0.35, 0.5) around each of the --hop-k best phase-1 clusters.
  * Local optimizer: gauge-fixed, over-relaxed Lloyd (optim.lloyd_gauge: rotational component of
    every Lloyd step removed, monotone in the training objective) until the largest projected
    displacement is below --tol, or --max-pass assignment passes (then 'capped').
  * Clustering up to permutation and O(4): greedy over outcomes sorted by evaluation-sample MSE,
    joining a cluster when |dMSE| < --cl-df and the sup-distance of sorted norms / pairwise
    distances is < --cl-fp; representatives are aligned to the family optimum (C16 at the source's
    radii) by permutation + orthogonal Procrustes.
  * The best member from each training sample of every cluster (up to --polish clusters) is
    polished by Newton iterations on the exact population objective of the source (exact.py),
    giving exact MSE, gradient and Hessian spectrum (strict local minimum test on the
    complement of rotations).
  * Final paired evaluation of distinct minima, C16 at the family optimum and the RSLM1 table on
    fresh independent points (C++ generator), CI over chunks.
"""

import argparse
import time
from multiprocessing import Pool

import numpy as np

from experiments.numerics import kern
from experiments.numerics.common import Log, ci95, write, RHO_START, GAMMA_START
from experiments.numerics.optim import fingerprint, lloyd_gauge, match, newton_exact
from experiments.numerics.starts import catalog
from c16.codebooks import RSLM1, c16
from c16.sources import sample

RANDOM_FAMILIES = {"forgy", "kmeans++", "gauss_s0.6", "gauss_s1.0", "gauss_s1.4", "ball_r1.6",
                   "ball_r2.2", "random_shells"}
G = {}


def init_worker(samples, evals):
    G["train"] = samples
    G["eval"] = evals


def run_start(job):
    k, fam, C0, which, seed, max_pass, tol, omega = job
    t0 = time.time()
    rng = np.random.default_rng(seed)
    S = G["train"][which]
    res = lloyd_gauge(S, C0, rng, max_pass=max_pass, tol=tol, omega=omega)
    E = G["eval"]
    res["f_eval"] = E.stats(res["C"])[2] / (4.0 * E.n)
    res.update({"k": k, "family": fam, "sample": which, "seconds": time.time() - t0,
                "C": res["C"].tolist(), "C0": np.asarray(C0).tolist()})
    return res


def cluster(outcomes, df, dfp):
    order = sorted(range(len(outcomes)), key=lambda i: outcomes[i]["f_eval"])
    reps, labels = [], [None] * len(outcomes)
    fps = [fingerprint(o["C"]) for o in outcomes]
    for i in order:
        for c, (j, fpj) in enumerate(reps):
            if abs(outcomes[i]["f_eval"] - outcomes[j]["f_eval"]) < df and np.abs(fps[i] - fpj).max() < dfp:
                labels[i] = c
                break
        else:
            labels[i] = len(reps)
            reps.append((i, fps[i]))
    return labels, [j for j, _ in reps]


def polish(job):
    cid, which, C, settings, D = job
    from functools import partial
    from experiments.numerics.exact import evaluate, law_for, rotation_basis
    t0 = time.time()
    try:
        Cp, hist, r = newton_exact(np.array(C), partial(evaluate, law=law_for(D)), settings=settings,
                                   gtol=3e-10, max_iter=7)
        Q = rotation_basis(Cp)
        Z = np.linalg.svd(np.eye(64) - Q @ Q.T)[0][:, :58]
        w = np.linalg.eigvalsh(Z.T @ r["H"] @ Z)
        return {"cluster": cid, "sample": which, "ok": True, "C": Cp.tolist(), "D": float(r["D"]),
                "max_abs_grad": float(np.abs(r["grad"]).max()), "eig58": w.tolist(),
                "n_facets": r["n_facets"], "history": hist, "seconds": time.time() - t0}
    except Exception as e:  # geometry / qhull failures are recorded, not hidden
        return {"cluster": cid, "sample": which, "ok": False, "error": repr(e), "seconds": time.time() - t0}


def final_eval(job):
    i, C, D = job
    from experiments.numerics.exact import evaluate, law_for, rotation_basis
    t0 = time.time()
    try:
        r = evaluate(np.array(C), hessian=True, law=law_for(D), eta=0.7, ntri=8, nt=20)
        Q = rotation_basis(np.array(C))
        Z = np.linalg.svd(np.eye(64) - Q @ Q.T)[0][:, :58]
        w = np.linalg.eigvalsh(Z.T @ r["H"] @ Z)
        return {"i": i, "ok": True, "D_medium": float(r["D"]), "max_abs_grad_medium": float(np.abs(r["grad"]).max()),
                "eig58_medium": w.tolist(), "cell_mass": r["P"].tolist(), "n_facets": r["n_facets"],
                "seconds": time.time() - t0}
    except Exception as e:
        return {"i": i, "ok": False, "error": repr(e), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=0, help="0 = Gaussian; else exact marginal f_{4,D}")
    ap.add_argument("--n-train", type=int, default=1 << 21)
    ap.add_argument("--n-eval", type=int, default=1 << 22)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--rand-reps", type=int, default=400)
    ap.add_argument("--max-pass", type=int, default=3000)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--omega", type=float, default=1.8)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--cl-df", type=float, default=3e-5)
    ap.add_argument("--cl-fp", type=float, default=0.05)
    ap.add_argument("--polish", type=int, default=40, help="max clusters polished")
    ap.add_argument("--fresh-chunks", type=int, default=1 << 15)
    ap.add_argument("--fresh-chunk", type=int, default=1 << 16)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--rho", type=float, default=None, help="family optimum for alignment (finite D)")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--hop-k", type=int, default=12, help="phase-1 clusters used for basin hopping")
    ap.add_argument("--hop-m", type=int, default=48, help="perturbed restarts per hopped cluster")
    ap.add_argument("--fresh-threads", type=int, default=None, help="threads for the fresh evaluation (default: workers)")
    ap.add_argument("--no-final-medium", action="store_true",
                    help="skip the medium-rule re-evaluation of distinct minima")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    D = a.D or None
    tag = a.tag or ("gauss" if D is None else "D%d" % D)
    log = Log("search_%s.log" % tag)
    log("args", vars(a))
    root = np.random.SeedSequence(a.seed + (a.D or 0))
    s_train, s_eval, s_starts, s_fresh = root.spawn(4)
    t0 = time.time()
    samples = [kern.Sample(sample(np.random.default_rng(s), a.n_train, D)) for s in s_train.spawn(2)]
    ev = kern.Sample(sample(np.random.default_rng(s_eval), a.n_eval, D))
    log("samples ready %.1fs" % (time.time() - t0))
    sub = sample(np.random.default_rng(s_starts.spawn(1)[0]), 1 << 15, D)
    cat = catalog(sub)
    jobs = []
    seeds = s_starts.spawn(1)[0].spawn(100000)
    k = 0
    for fam, gen, copies in cat:
        nrep = a.rand_reps if fam in RANDOM_FAMILIES else a.reps * copies
        for _ in range(nrep):
            ss = seeds[k]
            g = np.random.default_rng(ss)
            C0 = gen(g)
            jobs.append((k, fam, C0, k % 2, ss.spawn(1)[0], a.max_pass, a.tol, a.omega))
            k += 1
    log("starts", len(jobs), "families", len(cat))
    rho = a.rho if a.rho is not None else RHO_START
    gam = a.gamma if a.gamma is not None else GAMMA_START
    Cref = c16(rho, gam)
    outcomes = []

    def run_jobs(pool, jl, phase):
        tl = time.time()
        n0 = len(outcomes)
        for res in pool.imap_unordered(run_start, jl, chunksize=1):
            res["phase"] = phase
            outcomes.append(res)
            m = len(outcomes) - n0
            if m % 100 == 0 or m == len(jl):
                fe = np.array([o["f_eval"] for o in outcomes])
                log("%s done %d/%d  best f_eval %.8f  capped %d  mean passes %.0f  %.2f starts/s" % (
                    phase, m, len(jl), fe.min(), sum(o["capped"] for o in outcomes[n0:]),
                    np.mean([o["passes"] for o in outcomes[n0:]]), m / (time.time() - tl)))

    with Pool(a.workers, initializer=init_worker, initargs=(samples, ev)) as pool:
        run_jobs(pool, jobs, "restart")
        if a.hop_k and a.hop_m:
            # Basin hopping: perturbed restarts around the best distinct phase-1 minima.
            outcomes.sort(key=lambda o: o["k"])
            labels, reps = cluster(outcomes, a.cl_df, a.cl_fp)
            hop = []
            sig = (0.1, 0.2, 0.35, 0.5)
            for c, j in enumerate(reps[:a.hop_k]):
                Cr = np.array(outcomes[j]["C"])
                for t in range(a.hop_m):
                    ss = seeds[k]
                    g = np.random.default_rng(ss)
                    C0 = Cr + sig[t % len(sig)] * g.standard_normal(Cr.shape)
                    hop.append((k, "hop_cluster%d_s%g" % (c, sig[t % len(sig)]), C0, k % 2, ss.spawn(1)[0],
                                a.max_pass, a.tol, a.omega))
                    k += 1
            log("hop phase: %d starts around %d phase-1 clusters" % (len(hop), min(a.hop_k, len(reps))))
            run_jobs(pool, hop, "hop")
    outcomes.sort(key=lambda o: o["k"])
    fref = ev.stats(Cref)[2] / (4.0 * ev.n)
    labels, reps = cluster(outcomes, a.cl_df, a.cl_fp)
    for o, l in zip(outcomes, labels):
        o["cluster"] = l
    log("clusters", len(reps), "C16 ref f_eval", fref)
    clusters = []
    for c, j in enumerate(reps):
        mem = [o for o in outcomes if o["cluster"] == c]
        fams = {}
        for o in mem:
            fams[o["family"]] = fams.get(o["family"], 0) + 1
        rms, al = match(outcomes[j]["C"], Cref)
        clusters.append({"id": c, "size": len(mem), "rep": j, "f_eval_rep": outcomes[j]["f_eval"],
                         "f_eval_minus_c16": outcomes[j]["f_eval"] - fref,
                         "f_eval_range": [min(o["f_eval"] for o in mem), max(o["f_eval"] for o in mem)],
                         "capped": sum(o["capped"] for o in mem), "families": fams,
                         "align_to_c16_rms": rms,
                         "norms_sorted": np.sort(np.linalg.norm(outcomes[j]["C"], axis=1)).tolist(),
                         "C": outcomes[j]["C"]})
        log("cluster %d size %d f_eval %.8f (C16 %+.2e) rms-to-C16 %.4f capped %d" % (
            c, len(mem), outcomes[j]["f_eval"], outcomes[j]["f_eval"] - fref, rms, clusters[-1]["capped"]))
    # Exact polishing on the population objective of the source.
    polished = []
    if a.polish:
        pj = []
        for cl in clusters[:a.polish]:
            for which in (0, 1):
                mem = [o for o in outcomes if o["cluster"] == cl["id"] and o["sample"] == which]
                if mem:
                    best = min(mem, key=lambda o: o["f_eval"])
                    pj.append((cl["id"], which, best["C"], {"eta": 1.0, "ntri": 6, "nt": 16}, a.D))
        log("polishing", len(pj), "configurations")
        with Pool(a.workers) as pool:
            for res in pool.imap_unordered(polish, pj):
                polished.append(res)
                log("polished cluster %s sample %s ok %s D %s grad %s min-eig %s (%.0fs)" % (
                    res["cluster"], res["sample"], res["ok"], res.get("D"), res.get("max_abs_grad"),
                    res["eig58"][0] if res["ok"] else None, res["seconds"]))
        polished.sort(key=lambda p: (p["cluster"], p["sample"]))
    # Distinct final minima: polished results (or cluster representatives if polishing is off).
    finals = []
    if polished:
        for p in polished:
            if not p["ok"]:
                continue
            for f in finals:
                if abs(f["D"] - p["D"]) < 1e-9 and np.abs(fingerprint(f["C"]) - fingerprint(p["C"])).max() < 1e-5:
                    f["sources"].append([p["cluster"], p["sample"]])
                    break
            else:
                finals.append({"C": p["C"], "D": p["D"], "max_abs_grad": p["max_abs_grad"],
                               "min_eig58": p["eig58"][0], "max_eig58": p["eig58"][-1],
                               "sources": [[p["cluster"], p["sample"]]]})
        finals.sort(key=lambda f: f["D"])
        if finals and not a.no_final_medium:
            with Pool(min(a.workers, len(finals))) as pool:
                for res in pool.imap_unordered(final_eval, [(i, f["C"], a.D) for i, f in enumerate(finals)]):
                    finals[res["i"]].update({k: v for k, v in res.items() if k != "i"})
                    log("medium-rule final %d: %s" % (res["i"], {k: v for k, v in res.items()
                                                                 if k in ("ok", "D_medium", "max_abs_grad_medium", "error")}))
    else:
        finals = [{"C": cl["C"], "D": None, "sources": [[cl["id"], None]]} for cl in clusters[:a.polish or 40]]
    # Fresh paired evaluation.
    aligned = []
    for f in finals:
        rms, al = match(f["C"], Cref)
        f["align_to_c16_rms"] = rms
        aligned.append(np.array(f["C"]) @ np.array(al["Q"]).T)  # rotation/reflection only
    rslm_al = match(RSLM1, Cref)[1]
    books = [Cref, RSLM1 @ np.array(rslm_al["Q"]).T] + aligned
    seed_fresh = int(s_fresh.generate_state(1)[0])
    t1 = time.time()
    vals = kern.fresh_eval(books, seed_fresh, a.fresh_chunks, a.fresh_chunk, D=a.D or 0,
                           nthreads=a.fresh_threads or a.workers)
    log("fresh eval %d points x %d books in %.0fs" % (a.fresh_chunks * a.fresh_chunk, len(books), time.time() - t1))
    fresh = {"points": a.fresh_chunks * a.fresh_chunk, "chunk": a.fresh_chunk, "seed": seed_fresh,
             "c16_ref": ci95(vals[:, 0]), "rslm1": ci95(vals[:, 1]),
             "rslm1_minus_c16": ci95(vals[:, 1] - vals[:, 0])}
    for i, f in enumerate(finals):
        f["fresh_mse"] = ci95(vals[:, 2 + i])
        f["fresh_minus_c16"] = ci95(vals[:, 2 + i] - vals[:, 0])
        log("final %d D_exact %s fresh %.8f diff vs C16 %+.3e [%+.3e, %+.3e] rms-to-C16 %.4f" % (
            i, f["D"], f["fresh_mse"]["mean"], f["fresh_minus_c16"]["mean"], *f["fresh_minus_c16"]["ci95"],
            f["align_to_c16_rms"]))
    fam_summary = {}
    for o in outcomes:
        d = fam_summary.setdefault(o["family"], {"starts": 0, "capped": 0, "clusters": {}})
        d["starts"] += 1
        d["capped"] += int(o["capped"])
        d["clusters"][o["cluster"]] = d["clusters"].get(o["cluster"], 0) + 1
    for o in outcomes:
        o.pop("C0", None)
    write("numerics/numerics_search_%s.json" % tag, {
        "experiment": "numerics_search", "source": "gaussian" if D is None else "sphere_marginal_D%d" % D,
        "protocol": {**vars(a), "random_families": sorted(RANDOM_FAMILIES),
                     "optimizer": "gauge-fixed over-relaxed Lloyd (optim.lloyd_gauge) on fixed training samples",
                     "clustering": "greedy on evaluation-sample MSE and O(4)-invariant fingerprints",
                     "reference": {"rho": rho, "gamma": gam}},
        "reference_f_eval": fref,
        "clusters": clusters, "polished": polished, "finals": finals, "fresh": fresh,
        "family_summary": fam_summary,
        "outcomes": [{k: v for k, v in o.items() if k != "C"} | {"C": np.round(np.array(o["C"]), 6).tolist()}
                     for o in outcomes],
    })
    log("done")


if __name__ == "__main__":
    main()
