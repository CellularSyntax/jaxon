"""Stage 2 (reads OUT/per_target.csv, per_fascicle_design.csv, focus_sub54_s0.json; numpy/scipy only).
Writes OUT/stats_extra.json and OUT/per_nerve.csv.  Usage: python3 extras.py"""
import csv, json, os, math
import numpy as np
from scipy import stats as ss
import fs_analysis as A

OUT = A.OUT
LO, HI, NIT = 5e-3, 30.0, 12


def rd(p):
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            if v in ("True", "False"):
                r[k] = v == "True"
            else:
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    pass
    return rows


T = rd(f"{OUT}/per_target.csv"); FR = rd(f"{OUT}/per_fascicle_design.csv")
Tn = [r for r in T if not r["degenerate"]]
nerves = sorted({r["nerve"] for r in T}); sp_of = {r["nerve"]: r["species"] for r in T}
X = {}
# theta resolution of the stored bisection (interval ratio after NIT log-bisections; midpoint reported)
X["theta_resolution_rel"] = float((HI / LO) ** (1 / 2 ** NIT) - 1)
for r in Tn:
    n_off = r["n_fibers"] - r["n_target"]; n_offf = r["n_fasc"] - r["n_tgt_fasc_nonempty"]
    r["size_ratio_tgt_vs_off"] = (r["n_target"] / r["n_tgt_fasc_nonempty"]) / (n_off / n_offf) if n_offf else float("nan")
    r["under_driven_cen"] = float(r["alpha_star_cen"] > 1.0)
    r["frac_recovered_by_scale"] = 1 - r["pen_star"] / r["pen_cen_dc"] if r["pen_cen_dc"] > 0.05 else float("nan")


def qs(v):
    v = np.asarray([x for x in v if isinstance(x, float) and np.isfinite(x)], float)
    if len(v) == 0:
        return dict(n=0)
    return dict(n=int(len(v)), median=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


KEYS = ["pen_cen_dc", "pen_star", "pen_stratavg", "d_tgt", "d_off", "comp_whole_tgt", "comp_whole_off",
        "comp_partial_tgt", "comp_partial_off", "term_weighting", "term_represent", "term_optim",
        "fibers_per_tgt_fasc", "tgt_fasc_area_mean_um2", "size_ratio_tgt_vs_off", "si_star_dense", "si_star_cen",
        "si_dense_dc", "si_cen_dc", "frac_fibres_same_as_cen_centroid", "n_partial_tgt_centroid",
        "n_partial_off_centroid", "near_silent_off_margin_dense", "near_silent_off_margin_centroid",
        "tgt_margin_min_dense", "tgt_margin_min_centroid"]
PN = []
for n in nerves:
    rr = [r for r in Tn if r["nerve"] == n]
    PN.append(dict(nerve=n, species=sp_of[n], n_seeds=len(rr), **{k: float(np.mean([r[k] for r in rr])) for k in KEYS}))
with open(f"{OUT}/per_nerve.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(PN[0].keys())); w.writeheader(); [w.writerow(p) for p in PN]
X["per_nerve"] = {sp: {k: qs([p[k] for p in PN if p["species"] == sp]) for k in KEYS} for sp in ("pig", "human")}
# shares of the summed penalty (targets; and per-nerve means)
for sp in ("pig", "human"):
    rr = [r for r in Tn if r["species"] == sp]; tot = sum(r["pen_cen_dc"] for r in rr)
    big = [r for r in rr if r["pen_cen_dc"] > 0.05]
    X[f"{sp}_shares"] = dict(
        sum_pen=tot, n_targets=len(rr), n_big=len(big),
        **{f"share_{k}": sum(r[k] for r in rr) / tot for k in
           ("comp_whole_tgt", "comp_whole_off", "comp_partial_tgt", "comp_partial_off", "term_weighting",
            "term_represent", "term_optim", "pen_star")},
        n_big_whole_dominant=sum((r["comp_whole_tgt"] + r["comp_whole_off"]) > (r["comp_partial_tgt"] + r["comp_partial_off"]) for r in big),
        n_big_weighting_largest=sum(r["term_weighting"] >= max(r["term_represent"], r["term_optim"]) for r in big),
        n_big_represent_largest=sum(r["term_represent"] > max(r["term_weighting"], r["term_optim"]) for r in big),
        n_big_optim_largest=sum(r["term_optim"] > max(r["term_weighting"], r["term_represent"]) for r in big),
        n_big_under_driven=int(sum(r["under_driven_cen"] for r in big)),
        n_big_target_loss_dominant=sum(r["d_tgt"] > r["d_off"] for r in big),
        frac_recovered_by_scale_big=qs([r["frac_recovered_by_scale"] for r in big]),
        n_big_pen_star_lt_002=sum(r["pen_star"] < 0.02 for r in big),
        big_list=[dict(nerve=r["nerve"], seed=int(r["seed"]), pen=r["pen_cen_dc"], pen_star=r["pen_star"],
                       whole_tgt=r["comp_whole_tgt"], whole_off=r["comp_whole_off"], part_tgt=r["comp_partial_tgt"],
                       part_off=r["comp_partial_off"], W=r["term_weighting"], R=r["term_represent"],
                       O=r["term_optim"], a_cen=r["alpha_star_cen"]) for r in sorted(big, key=lambda r: -r["pen_cen_dc"])])
# size disparity vs penalty / weighting term
cor = {}
for lvl, rows in (("per_target", Tn), ("per_nerve", PN)):
    for xk in ("size_ratio_tgt_vs_off", "fibers_per_tgt_fasc", "tgt_fasc_area_mean_um2"):
        for yk in ("pen_cen_dc", "pen_stratavg", "term_weighting", "comp_whole_tgt", "comp_partial_tgt", "term_represent"):
            xs = [r[xk] for r in rows if np.isfinite(r[xk])]; ys = [r[yk] for r in rows if np.isfinite(r[xk])]
            t = ss.spearmanr(xs, ys); cor[f"{lvl}:{xk}~{yk}"] = dict(r=float(t.statistic), p=float(t.pvalue), n=len(xs))
        for sp in ("pig", "human"):
            rr = [r for r in rows if r["species"] == sp and np.isfinite(r[xk])]
            t = ss.spearmanr([r[xk] for r in rr], [r["pen_cen_dc"] for r in rr])
            cor[f"{lvl}:{sp}:{xk}~pen_cen_dc"] = dict(r=float(t.statistic), p=float(t.pvalue), n=len(rr))
X["correlations"] = cor
# knife-edge band: fascicles whose centroid fibre is closer to threshold than the fascicle's own log10 theta range
band = {}
for sp in ("pig", "human"):
    for dn in ("dense", "centroid"):
        for tg in (True, False):
            rr = [f for f in FR if f["species"] == sp and f["design"] == dn and f["is_target"] == tg and f["n"] >= 5
                  and f["n_inf"] == 0 and f["n_low"] == 0]
            rng = np.array([math.log10(f["th_max"] / f["th_min"]) for f in rr])
            cm = np.array([abs(f["cen_logth"]) for f in rr])
            part = np.array([f["state"] == "partial" for f in rr])
            band[f"{sp}_{dn}_{'tgt' if tg else 'off'}"] = dict(
                n_fasc=len(rr), frac_partial=float(part.mean()), frac_cen_within_range=float((cm < rng).mean()),
                med_abs_cen_margin_dex=float(np.median(cm)), med_range_dex=float(np.median(rng)),
                med_margin_over_range=float(np.median(cm / np.maximum(rng, X["theta_resolution_rel"] / math.log(10)))))
X["knife_edge_band"] = band
# focus: optimal-scale plateau of the dense design (sub-54_sam-2, seed 0)
F = json.load(open(f"{OUT}/focus_sub54_s0.json"))
th = np.array(F["theta_dense"]); tm = np.array(F["tmask"], bool)
a_lo = th[tm].max(); a_hi = th[~tm][th[~tm] > a_lo].min()
si_plateau = float(A.si_curve(th, tm, np.array([0.5 * (a_lo + a_hi)]))[0])
X["focus_dense_plateau"] = dict(alpha_lo=float(a_lo), alpha_hi=float(a_hi), si=si_plateau,
                                si_at_0906=float(A.si_curve(th, tm, np.array([0.906]))[0]),
                                si_at_1=float(A.si_curve(th, tm, np.array([1.0]))[0]))
thc = np.array(F["theta_cen"])
X["focus_cen_curve"] = dict(si_at_1=float(A.si_curve(thc, tm, np.array([1.0]))[0]),
                            si_star=float(A.best_scale(thc, tm)[0]))
# fraction of within-fascicle CVs at/below bisection resolution
cvs = np.array([f["th_cv"] for f in FR if f["n"] >= 5 and isinstance(f["th_cv"], float) and np.isfinite(f["th_cv"])])
X["frac_fasc_cv_below_resolution"] = float((cvs <= X["theta_resolution_rel"]).mean())
X["frac_fasc_cv_below_2x_resolution"] = float((cvs <= 2 * X["theta_resolution_rel"]).mean())
json.dump(X, open(f"{OUT}/stats_extra.json", "w"), indent=1, default=float)
print("EXTRAS_OK", json.dumps({k: X[k] for k in ("theta_resolution_rel", "focus_dense_plateau", "focus_cen_curve")}))
