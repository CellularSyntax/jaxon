"""Aggregate rev1/double_cable results -> CSV tables + stats.json.
Usage: python analyze.py            full analysis (writes ANALYSIS_DONE)
       python analyze.py kappa      only the global calibration factor -> results/kappa.json

Models scored per design (activation state of every fibre of the ~1000-fibre population):
  dc               double cable (package; reproduces the paper tree)
  sc_area          single cable V_pax := V_e, series axolemma+myelin, rest-balanced, uncalibrated
  sc_jaxley        single cable with the per-area series parameters of jaxfibers.fibers.mrg, rest-balanced
  sc_area_cal      sc_area with ONE global excitability calibration factor kappa (field multiplied by kappa),
                   kappa = median over all fibres of all non-degenerate designs of theta_sc / theta_dc
                   (theta = per-fibre activation threshold along the design's amplitude ray).  Fibre active iff
                   theta_sc < kappa.  This mimics a surrogate whose overall excitability was fitted to the
                   double cable.
  sc_area_matched  best case: per-design scale chosen so that sc_area activates the same NUMBER of fibres as dc
                   (uses dc information per design; upper bound on what any global calibration can achieve)
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import csv, glob, json, os, sys
from pathlib import Path
import numpy as np
from scipy import stats

RES = Path(os.environ.get("DC_OUT", (_ARCHIVE_ROOT + "/rev1/double_cable/results")))
RAW = ["dc", "sc_area", "sc_jaxley"]
ALL = RAW + ["sc_area_cal", "sc_area_matched"]
PAPER = {"pig": 0.011, "human": 0.136}          # per-nerve centroid penalty medians (paper table)


def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0, median=np.nan, q1=np.nan, q3=np.nan, mean=np.nan, min=np.nan, max=np.nan)
    return dict(n=int(len(x)), median=float(np.median(x)), q1=float(np.percentile(x, 25)),
                q3=float(np.percentile(x, 75)), mean=float(np.mean(x)), min=float(x.min()), max=float(x.max()))


def wilcox(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if len(d) == 0 or np.all(d == 0):
        return dict(n=int(len(d)), n_nonzero=0, W=np.nan, p=1.0, median_diff=0.0, mean_diff=0.0)
    r = stats.wilcoxon(a, b, zero_method="wilcox")
    return dict(n=int(len(d)), n_nonzero=int((d != 0).sum()), W=float(r.statistic), p=float(r.pvalue),
                median_diff=float(np.median(d)), mean_diff=float(np.mean(d)))


def si(h, t):
    return float(h[t].mean() - h[~t].mean())


def load():
    out = []
    for f in sorted(glob.glob(str(RES / "rescore" / "*.json"))):
        r = json.load(open(f))
        z = np.load(str(f).replace(".json", "_acts.npz"))
        out.append((r, z))
    return out


def compute_kappa(data):
    ratios = []
    for r, z in data:
        for s in r["seeds"]:
            if s["degenerate"]:
                continue
            for dn in ("dense", "centroid"):
                a, b = z[f"s{s['seed']}_{dn}_theta_sc_area"], z[f"s{s['seed']}_{dn}_theta_dc"]
                ok = np.isfinite(a) & np.isfinite(b) & (a > 1e-5 * 1.0001) & (b > 5e-3 * 1.0001)
                ratios.append(a[ok] / b[ok])
    ratios = np.concatenate(ratios)
    k = float(np.median(ratios))
    res = dict(kappa=k, n_fibre_designs=int(len(ratios)),
               ratio_quantiles={p: float(np.percentile(ratios, p)) for p in (1, 5, 25, 50, 75, 95, 99)},
               log10_ratio_sd=float(np.std(np.log10(ratios))))
    json.dump(res, open(RES / "kappa.json", "w"), indent=1)
    return res


def main(mode="full"):
    data = load()
    K = compute_kappa(data)
    kappa = K["kappa"]
    print("kappa", K)
    if mode == "kappa":
        print("ANALYZE_OK"); return
    rows = []
    checks = dict(n_designs=0, dc_vs_paper_flips_total=0, dc_vs_paper_max_abs_dact=0.0, dc_vs_paper_si_maxabs=0.0,
                  dc_copy_vs_package=[], theta_consistency_mismatch=0, theta_dc_inf=0, theta_sc_inf=0, n_fib_total=0)
    for r, z in data:
        checks["dc_copy_vs_package"].append(dict(nerve=r["nerve"], device=r.get("devices"),
            pkg_exact_vs_paper_flips=r.get("pkg_exact_s0dense_vs_paper_flips"),
            pkg_exact_vs_paper_max_abs_dact=r.get("pkg_exact_s0dense_vs_paper_max_abs_dact"),
            fd_vs_pkg_max_abs_dact=r.get("fd_vs_pkg_exact_s0dense_max_abs_dact"),
            t_hard_s=r.get("t_hard_s"), t_theta_s=r.get("t_theta_s"), wall_s=r.get("wall_s")))
        for s in r["seeds"]:
            sd = s["seed"]
            t = z[f"s{sd}_target_mask"].astype(bool)
            row = dict(nerve=r["nerve"], species=r["species"], seed=sd, n_fibers=r["n_fibers"],
                       n_target=s["n_target"], target_frac=s["target_frac"], degenerate=s["degenerate"])
            H = {}
            for dn in ("dense", "centroid"):
                D = s["designs"][dn]
                row[f"si_paper_{dn}"] = D["si_paper"]
                checks["n_designs"] += 1
                checks["dc_vs_paper_flips_total"] += D["dc_vs_paper"]["n_flip"]
                checks["dc_vs_paper_max_abs_dact"] = max(checks["dc_vs_paper_max_abs_dact"], D["dc_vs_paper"]["max_abs_dact"])
                checks["dc_vs_paper_si_maxabs"] = max(checks["dc_vs_paper_si_maxabs"], D["dc_vs_paper"]["si_abs_diff"])
                for m in RAW:
                    H[(dn, m)] = z[f"s{sd}_{dn}_{m}"] > 0.5
                th_dc, th_sc = z[f"s{sd}_{dn}_theta_dc"], z[f"s{sd}_{dn}_theta_sc_area"]
                checks["theta_consistency_mismatch"] += D["theta_dc"]["consistency_vs_alpha1"] + D["theta_sc_area"]["consistency_vs_alpha1"]
                checks["theta_dc_inf"] += int(np.isinf(th_dc).sum()); checks["theta_sc_inf"] += int(np.isinf(th_sc).sum())
                checks["n_fib_total"] += len(t)
                H[(dn, "sc_area_cal")] = th_sc < kappa
                k_dc = int(H[(dn, "dc")].sum())
                srt = np.sort(th_sc)
                if k_dc == 0:
                    H[(dn, "sc_area_matched")] = np.zeros_like(t)
                else:
                    cut = srt[k_dc - 1]
                    H[(dn, "sc_area_matched")] = th_sc <= cut
                ok = np.isfinite(th_dc) & np.isfinite(th_sc)
                row[f"spearman_theta_{dn}"] = float(stats.spearmanr(th_dc[ok], th_sc[ok]).correlation) if ok.sum() > 2 else np.nan
                rat = th_sc[ok] / th_dc[ok]
                row[f"theta_ratio_median_{dn}"] = float(np.median(rat)) if ok.any() else np.nan
                row[f"theta_ratio_iqr_log10_{dn}"] = float(np.subtract(*np.percentile(np.log10(rat), [75, 25]))) if ok.any() else np.nan
                for m in ALL:
                    h = H[(dn, m)]
                    row[f"si_{dn}_{m}"] = si(h, t)
                    row[f"tgt_{dn}_{m}"] = float(h[t].mean()); row[f"off_{dn}_{m}"] = float(h[~t].mean())
                    row[f"nact_{dn}_{m}"] = int(h.sum())
                    if m != "dc":
                        hd = H[(dn, "dc")]
                        row[f"flipfrac_{dn}_{m}"] = float((h != hd).mean()); row[f"flipn_{dn}_{m}"] = int((h != hd).sum())
                        row[f"flip_dcon_scoff_{dn}_{m}"] = int((hd & ~h).sum()); row[f"flip_dcoff_scon_{dn}_{m}"] = int((~hd & h).sum())
                # paper-SI reproduction per design
                row[f"si_absdiff_dc_vs_paper_{dn}"] = abs(row[f"si_{dn}_dc"] - D["si_paper"])
            for m in ALL:
                row[f"penalty_{m}"] = row[f"si_dense_{m}"] - row[f"si_centroid_{m}"]
                row[f"rank_{m}"] = int(np.sign(round(row[f"si_dense_{m}"] - row[f"si_centroid_{m}"], 12)))
            row["penalty_paper"] = row["si_paper_dense"] - row["si_paper_centroid"]
            rows.append(row)
    keys = list(rows[0].keys())
    with open(RES / "rescore_per_seed.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys); w.writeheader(); w.writerows(rows)

    nd = [r for r in rows if not r["degenerate"]]
    nerves = sorted({r["nerve"] for r in nd})
    pn = []
    for n in nerves:
        rr = [r for r in nd if r["nerve"] == n]
        e = dict(nerve=n, species=rr[0]["species"], n_seeds=len(rr))
        for k in keys:
            if k.startswith(("si_paper", "si_dense", "si_centroid", "penalty_", "flipfrac_", "spearman_", "theta_ratio")):
                e[k] = float(np.nanmean([r[k] for r in rr]))
        pn.append(e)
    with open(RES / "rescore_per_nerve.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(pn[0].keys())); w.writeheader(); w.writerows(pn)

    S = dict(kappa=K, checks=checks, n_units_total=len(rows), n_units_nondegenerate=len(nd), n_nerves=len(nerves),
             by_species={}, species_difference={})
    table = []
    for sp in ("pig", "human", "all"):
        P = [e for e in pn if sp == "all" or e["species"] == sp]
        U = [r for r in nd if sp == "all" or r["species"] == sp]
        B = dict(n_nerves=len(P), n_seeds=len(U))
        for m in ALL:
            for metric in ("si_dense", "si_centroid", "penalty"):
                k = f"{metric}_{m}"
                B[f"{k}_per_nerve"] = q([e[k] for e in P]); B[f"{k}_per_seed"] = q([r[k] for r in U])
                table.append(dict(species=sp, model=m, metric=metric.replace("si_centroid", "si_transfer"),
                                  level="per_nerve", **q([e[k] for e in P])))
        for m in ALL[1:]:
            for metric in ("si_dense", "si_centroid", "penalty"):
                B[f"wilcoxon_{metric}_{m}_vs_dc_per_nerve"] = wilcox([e[f"{metric}_{m}"] for e in P], [e[f"{metric}_dc"] for e in P])
                B[f"wilcoxon_{metric}_{m}_vs_dc_per_seed"] = wilcox([r[f"{metric}_{m}"] for r in U], [r[f"{metric}_dc"] for r in U])
            for dn in ("dense", "centroid"):
                fl = [r[f"flipfrac_{dn}_{m}"] for r in U]
                B[f"flipfrac_{dn}_{m}_per_design"] = q(fl)
                B[f"flip_pooled_{dn}_{m}"] = dict(
                    n_flip=int(sum(r[f"flipn_{dn}_{m}"] for r in U)), n_fib=int(sum(r["n_fibers"] for r in U)),
                    dc_on_sc_off=int(sum(r[f"flip_dcon_scoff_{dn}_{m}"] for r in U)),
                    dc_off_sc_on=int(sum(r[f"flip_dcoff_scon_{dn}_{m}"] for r in U)),
                    n_designs_with_any_flip=int(sum(r[f"flipn_{dn}_{m}"] > 0 for r in U)))
                table.append(dict(species=sp, model=m, metric=f"flip_fraction_{dn}", level="per_seed", **q(fl)))
            rk = [(r["rank_dc"], r[f"rank_{m}"]) for r in U]
            B[f"rank_disagree_{m}"] = dict(n=int(sum(a != b for a, b in rk)), of=len(rk),
                                           strict_reversal=int(sum(a * b < 0 for a, b in rk)))
        for dn in ("dense", "centroid"):
            B[f"spearman_theta_{dn}_per_seed"] = q([r[f"spearman_theta_{dn}"] for r in U])
            B[f"theta_ratio_median_{dn}_per_seed"] = q([r[f"theta_ratio_median_{dn}"] for r in U])
            B[f"theta_ratio_iqr_log10_{dn}_per_seed"] = q([r[f"theta_ratio_iqr_log10_{dn}"] for r in U])
        B["paper_reproduction"] = dict(
            penalty_dc_per_nerve_median=B["penalty_dc_per_nerve"]["median"],
            penalty_dc_per_nerve_mean=B["penalty_dc_per_nerve"]["mean"], paper_median=PAPER.get(sp),
            penalty_paper_json_per_nerve_median=float(np.median([e["penalty_paper"] for e in P])))
        S["by_species"][sp] = B
    for m in ALL:
        a = [e[f"penalty_{m}"] for e in pn if e["species"] == "pig"]
        b = [e[f"penalty_{m}"] for e in pn if e["species"] == "human"]
        u = stats.mannwhitneyu(b, a, alternative="two-sided")
        S["species_difference"][m] = dict(U_human_vs_pig=float(u.statistic), p=float(u.pvalue),
                                          rank_biserial=float(2 * u.statistic / (len(a) * len(b)) - 1),
                                          median_pig=float(np.median(a)), median_human=float(np.median(b)),
                                          mean_pig=float(np.mean(a)), mean_human=float(np.mean(b)))
    with open(RES / "si_table.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)

    ro = []
    for f in sorted(glob.glob(str(RES / "reopt" / "*_scored.json"))):
        r = json.load(open(f))
        e = dict(nerve=r["nerve"], seed=r["seed"], target_frac=r["target_frac"], t_opt_s=r["t_opt_s"], kappa=r["kappa"])
        e.update(r["scores"])
        e["si_sccal_dense_in_driver"] = r["si_sc_in_driver"]["dense"]
        e["si_sccal_centroid_transfer_in_driver"] = r["si_sc_in_driver"]["centroid_transfer"]
        ro.append(e)
    if ro:
        with open(RES / "reopt_summary.csv", "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=list(ro[0].keys())); w.writeheader(); w.writerows(ro)
        S["reopt"] = ro
    vs = RES / "validation" / "validation_summary.json"
    if vs.exists():
        S["validation"] = json.load(open(vs))
    json.dump(S, open(RES / "stats.json", "w"), indent=1, default=float)
    open(RES / "ANALYSIS_DONE", "w").write("ok\n")
    print("ANALYZE_OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
