"""rev1/fascicle_spread: within- vs between-fascicle threshold spread and the mechanism of the deployment penalty.

Inputs (read-only, all pre-computed; no new simulation):
  rev1/double_cable/results/rescore/<nerve>.json + <nerve>_acts.npz
      s{seed}_{dense|centroid}_dc        hard 6-ms activation proxy per fibre (paper model, alpha = 1)
      s{seed}_{dense|centroid}_theta_dc  per-fibre double-cable threshold scale theta along the design ray
                                         (active iff alpha > theta; 4.5-ms window; log-bisection, <0.3 %;
                                          censored: theta = 5e-3 active at the lower bracket, inf never)
      s{seed}_target_mask
  duke_Ves/<nerve>/nerve_xsec.json        fibres.xy_um, fibres.fascicle (fascicle id per fibre), fascicles[].area_um2
  outputs/duke_sweeps_fixed/<nerve>/data_seed_*.json, sparse_sampling_seed_*.json  (paper SI numbers)

unit(nerve)  -> OUT/units/<nerve>.json   (per-fascicle x design rows, per-target rows, fibre dump for sub-54_sam-2 s0)
aggregate()  -> OUT/*.csv, OUT/stats.json
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json, os, glob, time, csv, math
import numpy as np

ROOT = os.environ.get("FS_ROOT", _ARCHIVE_ROOT)
SWEEP = f"{ROOT}/outputs/duke_sweeps_fixed"
DUKE = f"{ROOT}/duke_Ves"
RES = f"{ROOT}/rev1/double_cable/results/rescore"
OUT = os.environ.get("FS_OUT", f"{ROOT}/rev1/fascicle_spread/results")
LO, HI = 5e-3, 30.0
STRATS = ["centroid", "random1", "random3", "random10"]
MIN_N_SPREAD = 5          # fascicles with fewer fibres are excluded from spread statistics
FOCUS = ("human_sub-54_sam-2", 0)


def centroid_fibres(fx, fy, fasc_id, fascs):
    """Exactly the sparse_transfer_sweep._sparse_subsample_duke('centroid') rule."""
    meta = {int(f["id"]): f for f in fascs}
    out = {}
    for fid in np.unique(fasc_id):
        idx = np.where(fasc_id == fid)[0]
        m = meta.get(int(fid))
        if m is not None:
            cx, cy = float(m["centroid_xy_um"][0]), float(m["centroid_xy_um"][1])
        else:
            cx, cy = float(fx[idx].mean()), float(fy[idx].mean())
        out[int(fid)] = int(idx[int(np.argmin(np.hypot(fx[idx] - cx, fy[idx] - cy)))])
    return out


def si_hard(active, tmask):
    return float(active[tmask].mean() - active[~tmask].mean())


def si_curve(theta, tmask, alphas):
    t = np.sort(theta[tmask]); o = np.sort(theta[~tmask])
    return np.searchsorted(t, alphas, side="left") / len(t) - np.searchsorted(o, alphas, side="left") / len(o)


def best_scale(theta, tmask):
    """max_alpha hard SI(alpha) along the design ray (piecewise constant; evaluated just above every theta)."""
    fin = theta[np.isfinite(theta)]
    cands = np.concatenate([[LO * 0.999], np.unique(fin) * (1 + 1e-9)])
    cands = cands[(cands >= LO * 0.999) & (cands <= HI)]
    si = si_curve(theta, tmask, cands)
    smax = si.max()
    opt = cands[si >= smax - 1e-12]
    a = opt[np.argmin(np.abs(np.log(opt)))]       # among optimal scales, the one closest to alpha = 1
    return float(smax), float(a), float(opt.min()), float(opt.max())


def state_of(nact, n):
    return "none" if nact == 0 else ("all" if nact == n else "partial")


def gap_clusters(theta, rel_gap=0.01):
    """1-D clustering of log theta: split where consecutive sorted thresholds differ by > rel_gap (relative)."""
    fin = np.isfinite(theta)
    order = np.argsort(np.where(fin, theta, np.inf))
    lt = np.log(theta[order])
    lab = np.zeros(len(theta), int) - 1
    cid = 0
    for k, i in enumerate(order):
        if not fin[i]:
            break
        if k > 0 and lt[k] - lt[k - 1] > math.log1p(rel_gap):
            cid += 1
        lab[i] = cid
    return lab


def purity(lab, fasc):
    """fraction of (finite) fibres whose gap-cluster's majority fascicle is their own fascicle; and the reverse
    (fraction of fibres whose fascicle's majority cluster is their own cluster)."""
    ok = lab >= 0
    l, f = lab[ok], fasc[ok]
    a = 0
    for c in np.unique(l):
        vals, cnt = np.unique(f[l == c], return_counts=True); a += cnt.max()
    b = 0
    for q in np.unique(f):
        vals, cnt = np.unique(l[f == q], return_counts=True); b += cnt.max()
    return a / ok.sum(), b / ok.sum(), int(len(np.unique(l)))


def unit(nerve):
    t0 = time.time()
    species = "human" if nerve.startswith("human") else "pig"
    nx = json.load(open(f"{DUKE}/{nerve}/nerve_xsec.json"))
    fasc = np.asarray(nx["fibers"]["fascicle"], int)
    xy = np.asarray(nx["fibers"]["xy_um"], float)
    fascs = nx["fascicles"]
    area = {int(f["id"]): float(f["area_um2"]) for f in fascs}
    F = len(fasc)
    rs = json.load(open(f"{RES}/{nerve}.json"))
    Z = np.load(f"{RES}/{nerve}_acts.npz")
    assert rs["n_fibers"] == F, (rs["n_fibers"], F)
    fids = np.unique(fasc)
    nf = {int(q): int((fasc == q).sum()) for q in fids}
    fasc_rows, tgt_rows, checks, focus = [], [], [], None
    for srec in rs["seeds"]:
        s = srec["seed"]
        d = json.load(open(f"{SWEEP}/{nerve}/data_seed_{s:04d}.json"))
        sp = json.load(open(f"{SWEEP}/{nerve}/sparse_sampling_seed_{s:04d}.json"))
        fx, fy = np.asarray(d["nerve"]["fiber_x_um"]), np.asarray(d["nerve"]["fiber_y_um"])
        assert np.allclose(fx, xy[:, 0]) and np.allclose(fy, xy[:, 1]), "fibre xy mismatch"
        tm = Z[f"s{s}_target_mask"].astype(bool)
        tids = [int(t) for t in srec["target_ids"]]
        assert np.array_equal(tm, np.isin(fasc, tids)), "target mask != fascicle ids"
        assert np.array_equal(tm, np.asarray(d["nerve"]["target_mask"], bool))
        cen = centroid_fibres(fx, fy, fasc, fascs)
        cidx = np.array([cen[int(q)] for q in fids])
        cfid = fids
        ctm = np.isin(cfid, tids)
        # paper numbers (sweep JSONs)
        si_dense_paper = float(d["rect"]["achievable_si"])
        strat_res = {}
        for r in sp["results"]:
            if r.get("skipped"):
                continue
            key = "centroid" if r["strategy"] == "centroid" else f"random{int(r['n_per_fascicle'])}"
            strat_res[key] = r
        pen = {k: si_dense_paper - float(strat_res[k]["si_transfer"]) for k in STRATS if k in strat_res}
        row = dict(nerve=nerve, species=species, seed=s, n_fibers=F, n_fasc=len(fids), n_target=int(tm.sum()),
                   target_frac=float(tm.mean()), degenerate=bool(tm.mean() > 0.6), n_tgt_fasc=len(tids),
                   n_tgt_fasc_nonempty=int(sum(nf.get(t, 0) > 0 for t in tids)),
                   fibers_per_tgt_fasc=float(tm.sum() / len(tids)),
                   tgt_fasc_area_mean_um2=float(np.mean([area[t] for t in tids])),
                   tgt_fasc_area_sum_um2=float(np.sum([area[t] for t in tids])),
                   si_dense_paper=si_dense_paper,
                   si_sparse_centroid_paper=float(strat_res["centroid"]["si"]),
                   **{f"si_transfer_{k}": float(strat_res[k]["si_transfer"]) for k in strat_res},
                   **{f"pen_{k}": v for k, v in pen.items()},
                   pen_stratavg=float(np.mean(list(pen.values()))), n_strats=len(pen))
        per_design = {}
        for dn in ("dense", "centroid"):
            act = Z[f"s{s}_{dn}_dc"] > 0.5
            th = np.asarray(Z[f"s{s}_{dn}_theta_dc"], float)
            lth = np.log10(np.clip(th, 1e-12, None))
            fin = np.isfinite(th)
            # --- per-fascicle stats
            pf = {}
            for q in fids:
                q = int(q)
                m = fasc == q
                tq = th[m]; fq = fin[m]
                tf = tq[fq]
                nact = int(act[m].sum())
                ci = cen[q]
                rec = dict(nerve=nerve, species=species, seed=s, design=dn, fasc=q, area_um2=area[q], n=nf[q],
                           is_target=bool(q in tids), n_active=nact, frac_active=nact / nf[q],
                           state=state_of(nact, nf[q]), n_inf=int((~fq).sum()), n_low=int((tq <= LO).sum()),
                           th_min=float(tq.min()), th_max=float(tq.max()),
                           th_med=float(np.median(tq)),
                           th_cv=float(tf.std(ddof=1) / tf.mean()) if len(tf) >= 2 else float("nan"),
                           th_ratio=float(tq.max() / tq.min()),
                           sd_log10=float(np.std(np.log10(tf), ddof=1)) if len(tf) >= 2 else float("nan"),
                           iqr_log10=float(np.subtract(*np.percentile(np.log10(tf), [75, 25]))) if len(tf) >= 2 else float("nan"),
                           cen_idx=ci, th_cen=float(th[ci]), cen_active=bool(act[ci]),
                           frac_same_as_cen=float((act[m] == act[ci]).mean()),
                           # margins in log10 theta at alpha = 1: positive = safe
                           margin_off=float(np.log10(tq.min())),          # off-target: >0 -> whole fascicle silent
                           margin_tgt=float(-np.log10(tq.max())),         # target: >0 -> whole fascicle recruited
                           cen_logth=float(np.log10(th[ci])),
                           consist_45_vs_6=int(((tq < 1) != act[m]).sum()))
                pf[q] = rec
                fasc_rows.append(rec)
            # --- between vs within (one-way ANOVA on log10 theta, finite, fascicles with n >= MIN_N_SPREAD)
            okf = [int(q) for q in fids if nf[int(q)] >= MIN_N_SPREAD]
            sel = np.isin(fasc, okf) & fin
            x = lth[sel]; g = fasc[sel]
            gm = x.mean()
            ssb = sum(((g == q).sum()) * (x[g == q].mean() - gm) ** 2 for q in okf if (g == q).any())
            ssw = sum(((x[g == q] - x[g == q].mean()) ** 2).sum() for q in okf if (g == q).any())
            meds = np.array([np.median(x[g == q]) for q in okf if (g == q).any()])
            # --- design-level hard metrics
            si6 = si_hard(act, tm)
            si_th1 = float(si_curve(th, tm, np.array([1.0]))[0])
            smax, astar, alo, ahi = best_scale(th, tm)
            ptgt = np.array([pf[int(q)]["frac_active"] for q in fids if int(q) in tids])
            poff = np.array([pf[int(q)]["frac_active"] for q in fids if int(q) not in tids])
            a_c = act[cidx]
            off_fas = [pf[int(q)] for q in fids if int(q) not in tids]
            tgt_fas = [pf[int(q)] for q in fids if int(q) in tids]
            silent_off = [r_["margin_off"] for r_ in off_fas if r_["n_active"] == 0]
            per_design[dn] = dict(
                act=act, th=th, si6=si6, si_th1=si_th1, si_star=smax, alpha_star=astar, alpha_star_lo=alo,
                alpha_star_hi=ahi, tgt=float(act[tm].mean()), off=float(act[~tm].mean()),
                s_fasc=float(ptgt.mean() - poff.mean()) if len(poff) else float("nan"),
                s_cen=float(a_c[ctm].mean() - a_c[~ctm].mean()) if (~ctm).any() else float("nan"),
                eta2=float(ssb / (ssb + ssw)) if ssb + ssw > 0 else float("nan"),
                sd_within_pooled=float(math.sqrt(ssw / max(len(x) - len(meds), 1))),
                sd_between_meds=float(np.std(meds, ddof=1)) if len(meds) >= 2 else float("nan"),
                n_partial_tgt=sum(r_["state"] == "partial" for r_ in tgt_fas),
                n_partial_off=sum(r_["state"] == "partial" for r_ in off_fas),
                n_full_off=sum(r_["state"] == "all" for r_ in off_fas),
                n_off_fasc=len(off_fas), n_tgt_fasc=len(tgt_fas),
                near_off_margin=float(min(r_["margin_off"] for r_ in off_fas)) if off_fas else float("nan"),
                near_silent_off_margin=float(min(silent_off)) if silent_off else float("nan"),
                med_silent_off_margin=float(np.median(silent_off)) if silent_off else float("nan"),
                n_off_within_01=int(sum(abs(r_["margin_off"]) < 0.1 for r_ in off_fas)),   # within x1.26 of threshold
                tgt_margin_min=float(min(r_["margin_tgt"] for r_ in tgt_fas)),
                cen_tgt_logth_max=float(max(r_["cen_logth"] for r_ in tgt_fas)),
                cen_off_logth_min=float(min(r_["cen_logth"] for r_ in off_fas)) if off_fas else float("nan"),
                frac_fibres_same_as_cen=float(np.mean(np.concatenate([[pf[int(q)]["frac_same_as_cen"]] * nf[int(q)] for q in fids]))),
                consist=int(((th < 1) != act).sum()), n_inf=int((~fin).sum()), n_low=int((th <= LO).sum()))
            # gap clusters vs fascicles
            lab = gap_clusters(th, 0.01)
            p1, p2, ncl = purity(lab, fasc)
            per_design[dn].update(clu_purity=p1, clu_completeness=p2, n_gap_clusters=ncl)
        D, C = per_design["dense"], per_design["centroid"]
        # ---- penalty decomposition on the double-cable hard activations (alpha = 1, 6 ms)
        dSI = D["si6"] - C["si6"]
        n_t, n_o = int(tm.sum()), int((~tm).sum())
        comp = dict(whole_tgt=0.0, whole_off=0.0, partial_tgt=0.0, partial_off=0.0)
        nflip = dict(whole_tgt=0, whole_off=0, partial_tgt=0, partial_off=0, unchanged=0)
        for q in fids:
            q = int(q); m = fasc == q
            nd, nc = int(D["act"][m].sum()), int(C["act"][m].sum())
            if nd == nc:
                nflip["unchanged"] += 1
                continue
            is_t = q in tids
            cval = (nd - nc) / n_t if is_t else -(nd - nc) / n_o
            sd_, sc_ = state_of(nd, nf[q]), state_of(nc, nf[q])
            kind = "whole" if {sd_, sc_} == {"none", "all"} else "partial"
            key = f"{kind}_{'tgt' if is_t else 'off'}"
            comp[key] += cval; nflip[key] += 1
        assert abs(sum(comp.values()) - dSI) < 1e-9, (sum(comp.values()), dSI)
        # three-term decomposition: weighting (fibre vs fascicle weights), representativeness (fascicle-weighted
        # population vs centroid fibres), optimisation (sparse objective: dense design vs centroid design)
        W = (D["si6"] - D["s_fasc"]) - (C["si6"] - C["s_fasc"])
        R = (D["s_fasc"] - D["s_cen"]) - (C["s_fasc"] - C["s_cen"])
        O = D["s_cen"] - C["s_cen"]
        row.update(dict(
            si_dense_dc=D["si6"], si_cen_dc=C["si6"], pen_cen_dc=dSI,
            si_dense_th1=D["si_th1"], si_cen_th1=C["si_th1"],
            tgt_dense=D["tgt"], tgt_cen=C["tgt"], off_dense=D["off"], off_cen=C["off"],
            d_tgt=D["tgt"] - C["tgt"], d_off=C["off"] - D["off"],
            **{f"comp_{k}": v for k, v in comp.items()}, **{f"nflip_{k}": v for k, v in nflip.items()},
            sfasc_dense=D["s_fasc"], sfasc_cen=C["s_fasc"], scen_dense=D["s_cen"], scen_cen=C["s_cen"],
            term_weighting=W, term_represent=R, term_optim=O,
            si_star_dense=D["si_star"], alpha_star_dense=D["alpha_star"],
            alpha_star_dense_lo=D["alpha_star_lo"], alpha_star_dense_hi=D["alpha_star_hi"],
            si_star_cen=C["si_star"], alpha_star_cen=C["alpha_star"],
            alpha_star_cen_lo=C["alpha_star_lo"], alpha_star_cen_hi=C["alpha_star_hi"],
            pen_star=D["si_star"] - C["si_star"],
            **{f"{k}_{dn}": per_design[dn][k] for dn in ("dense", "centroid") for k in
               ("eta2", "sd_within_pooled", "sd_between_meds", "n_partial_tgt", "n_partial_off", "n_full_off",
                "n_off_fasc", "near_off_margin", "near_silent_off_margin", "med_silent_off_margin",
                "n_off_within_01", "tgt_margin_min", "cen_tgt_logth_max", "cen_off_logth_min",
                "frac_fibres_same_as_cen", "consist", "n_inf", "n_low", "clu_purity", "clu_completeness",
                "n_gap_clusters")}))
        tgt_rows.append(row)
        checks.append(dict(seed=s, dsi_dense_vs_paper=abs(D["si6"] - si_dense_paper),
                           dsi_cen_vs_paper=abs(C["si6"] - float(strat_res["centroid"]["si_transfer"])),
                           dscen_vs_sparse_paper=abs(C["s_cen"] - float(strat_res["centroid"]["si"]))))
        if (nerve, s) == FOCUS:
            focus = dict(fasc=fasc.tolist(), x=xy[:, 0].tolist(), y=xy[:, 1].tolist(), tmask=tm.tolist(),
                         cen_idx=[int(i) for i in cidx],
                         theta_dense=[float(v) for v in D["th"]], theta_cen=[float(v) for v in C["th"]],
                         act_dense=D["act"].astype(int).tolist(), act_cen=C["act"].astype(int).tolist(),
                         polygons={int(f["id"]): f["polygon_xy_um"] for f in fascs},
                         outline=nx["nerve_outline_xy_um"])
    out = dict(nerve=nerve, species=species, fasc_rows=fasc_rows, tgt_rows=tgt_rows, checks=checks,
               focus=focus, wall_s=time.time() - t0)
    os.makedirs(f"{OUT}/units", exist_ok=True)
    tmp = f"{OUT}/units/.{nerve}.json.tmp.{os.getpid()}"
    json.dump(out, open(tmp, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, f"{OUT}/units/{nerve}.json")
    return out


# ------------------------------------------------------------------------------------------------ aggregation
def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)


def aggregate(nerves):
    from scipy import stats as ss
    U = [json.load(open(f"{OUT}/units/{n}.json")) for n in nerves]
    T = [r for u in U for r in u["tgt_rows"]]
    FR = [r for u in U for r in u["fasc_rows"]]
    CH = [dict(nerve=u["nerve"], **c) for u in U for c in u["checks"]]
    _write_csv(f"{OUT}/per_target.csv", T)
    _write_csv(f"{OUT}/per_fascicle_design.csv", FR)
    _write_csv(f"{OUT}/checks.csv", CH)
    foc = [u["focus"] for u in U if u["focus"] is not None][0]
    json.dump(foc, open(f"{OUT}/focus_sub54_s0.json", "w"))
    S = {}
    S["checks"] = dict(max_dsi_dense_vs_paper=max(c["dsi_dense_vs_paper"] for c in CH),
                       max_dsi_cen_vs_paper=max(c["dsi_cen_vs_paper"] for c in CH),
                       max_dscen_vs_sparse_paper=max(c["dscen_vs_sparse_paper"] for c in CH),
                       n_targets=len(T), n_nondeg=sum(not r["degenerate"] for r in T),
                       n_nerves=len(U), consist_total_dense=sum(r["consist_dense"] for r in T),
                       consist_total_cen=sum(r["consist_centroid"] for r in T))
    Tn = [r for r in T if not r["degenerate"]]
    sp_of = {u["nerve"]: u["species"] for u in U}

    def per_nerve(key, rows=Tn, agg=np.mean):
        out = {}
        for n in nerves:
            v = [r[key] for r in rows if r["nerve"] == n and r[key] is not None and np.isfinite(r[key])]
            if v:
                out[n] = float(agg(v))
        return out

    def qs(v):
        v = np.asarray([x for x in v if np.isfinite(x)], float)
        if len(v) == 0:
            return dict(n=0)
        return dict(n=int(len(v)), median=float(np.median(v)), q1=float(np.percentile(v, 25)),
                    q3=float(np.percentile(v, 75)), mean=float(v.mean()), min=float(v.min()), max=float(v.max()))

    def by_species(dct):
        return {sp: qs([v for n, v in dct.items() if sp_of[n] == sp]) for sp in ("pig", "human")}

    # ---- reproduction of paper numbers
    pn_cen = per_nerve("pen_centroid"); pn_avg = per_nerve("pen_stratavg"); pn_fpf = per_nerve("fibers_per_tgt_fasc")
    pn_cen_dc = per_nerve("pen_cen_dc")
    xs = [pn_fpf[n] for n in nerves]; ys = [pn_avg[n] for n in nerves]
    rho = ss.spearmanr(xs, ys)
    S["reproduce"] = dict(
        penalty_centroid_per_nerve=by_species(pn_cen), penalty_centroid_dc_rescore_per_nerve=by_species(pn_cen_dc),
        penalty_stratavg_per_nerve=by_species(pn_avg), fibers_per_tgt_fasc_per_nerve=by_species(pn_fpf),
        spearman_stratavg_vs_fpf=dict(r=float(rho.statistic), p=float(rho.pvalue), n=len(xs)),
        spearman_centroid_vs_fpf=dict(r=float(ss.spearmanr(xs, [pn_cen[n] for n in nerves]).statistic),
                                      p=float(ss.spearmanr(xs, [pn_cen[n] for n in nerves]).pvalue)),
        mwu_centroid_species=float(ss.mannwhitneyu([v for n, v in pn_cen.items() if sp_of[n] == "human"],
                                                   [v for n, v in pn_cen.items() if sp_of[n] == "pig"]).pvalue))
    # ---- (1) within vs between spread
    FRs = [r for r in FR if r["n"] >= MIN_N_SPREAD]
    spread = {}
    for sp in ("pig", "human"):
        for dn in ("dense", "centroid"):
            rr = [r for r in FRs if r["species"] == sp and r["design"] == dn and r["n_inf"] == 0 and r["n_low"] == 0]
            spread[f"{sp}_{dn}"] = dict(cv=qs([r["th_cv"] for r in rr]), ratio=qs([r["th_ratio"] for r in rr]),
                                        sd_log10=qs([r["sd_log10"] for r in rr]), n_fasc_design=len(rr))
    for sp in ("pig", "human"):
        for dn in ("dense", "centroid"):
            rr = [r for r in Tn if r["species"] == sp]
            spread[f"{sp}_{dn}"].update(eta2=qs([r[f"eta2_{dn}"] for r in rr]),
                                        sd_within_pooled=qs([r[f"sd_within_pooled_{dn}"] for r in rr]),
                                        sd_between_meds=qs([r[f"sd_between_meds_{dn}"] for r in rr]),
                                        clu_purity=qs([r[f"clu_purity_{dn}"] for r in rr]),
                                        clu_completeness=qs([r[f"clu_completeness_{dn}"] for r in rr]))
    spread["all_cv_le_1pct_frac"] = float(np.mean([r["th_cv"] <= 0.01 for r in FRs if np.isfinite(r["th_cv"])]))
    spread["all_ratio_le_1p05_frac"] = float(np.mean([r["th_ratio"] <= 1.05 for r in FRs if np.isfinite(r["th_ratio"])]))
    S["spread"] = spread
    # ---- (2) focus
    fr = [r for r in FR if r["nerve"] == FOCUS[0] and r["seed"] == FOCUS[1]]
    tr = [r for r in T if r["nerve"] == FOCUS[0] and r["seed"] == FOCUS[1]][0]
    S["focus"] = dict(target=tr, fascicles=fr)
    # ---- (3) mechanism
    mech = {}
    for sp in ("pig", "human", "all"):
        rr = [r for r in Tn if sp == "all" or r["species"] == sp]
        mech[sp] = {k: qs([r[k] for r in rr]) for k in (
            "pen_cen_dc", "d_tgt", "d_off", "comp_whole_tgt", "comp_whole_off", "comp_partial_tgt", "comp_partial_off",
            "term_weighting", "term_represent", "term_optim", "pen_star", "si_star_dense", "si_star_cen",
            "alpha_star_dense", "alpha_star_cen", "near_off_margin_dense", "near_off_margin_centroid",
            "near_silent_off_margin_dense", "near_silent_off_margin_centroid", "med_silent_off_margin_dense",
            "med_silent_off_margin_centroid", "n_off_within_01_dense", "n_off_within_01_centroid",
            "tgt_margin_min_dense", "tgt_margin_min_centroid", "n_partial_tgt_dense", "n_partial_tgt_centroid",
            "n_partial_off_dense", "n_partial_off_centroid", "n_full_off_dense", "n_full_off_centroid",
            "frac_fibres_same_as_cen_dense", "frac_fibres_same_as_cen_centroid", "cen_tgt_logth_max_centroid",
            "cen_off_logth_min_centroid")}
        # share of total positive penalty
        tot = sum(r["pen_cen_dc"] for r in rr)
        mech[sp]["sum_pen"] = tot
        for k in ("comp_whole_tgt", "comp_whole_off", "comp_partial_tgt", "comp_partial_off",
                  "term_weighting", "term_represent", "term_optim"):
            mech[sp][f"share_{k}"] = float(sum(r[k] for r in rr) / tot) if tot else float("nan")
        big = [r for r in rr if r["pen_cen_dc"] > 0.05]
        mech[sp]["n_pen_gt_005"] = len(big)
        if big:
            tb = sum(r["pen_cen_dc"] for r in big)
            for k in ("comp_whole_tgt", "comp_whole_off", "comp_partial_tgt", "comp_partial_off",
                      "term_weighting", "term_represent", "term_optim"):
                mech[sp][f"share_big_{k}"] = float(sum(r[k] for r in big) / tb)
    # paired per-nerve tests of margins (dense vs centroid)
    tests = {}
    for sp in ("pig", "human"):
        for k in ("near_silent_off_margin", "med_silent_off_margin", "n_off_within_01", "n_partial_off",
                  "n_partial_tgt", "tgt_margin_min"):
            a = per_nerve(f"{k}_dense"); b = per_nerve(f"{k}_centroid")
            ns = [n for n in nerves if sp_of[n] == sp and n in a and n in b]
            dif = [a[n] - b[n] for n in ns]
            try:
                p = float(ss.wilcoxon([a[n] for n in ns], [b[n] for n in ns]).pvalue) if any(dif) else 1.0
            except ValueError:
                p = float("nan")
            tests[f"{sp}_{k}"] = dict(n=len(ns), med_dense=float(np.median([a[n] for n in ns])),
                                      med_cen=float(np.median([b[n] for n in ns])), p_wilcoxon=p)
    mech["paired_tests_per_nerve"] = tests
    pn = {k: per_nerve(k) for k in ("pen_cen_dc", "comp_whole_tgt", "comp_whole_off", "comp_partial_tgt",
                                    "comp_partial_off", "term_weighting", "term_represent", "term_optim", "pen_star",
                                    "fibers_per_tgt_fasc", "tgt_fasc_area_mean_um2")}
    mech["per_nerve_species"] = {k: by_species(v) for k, v in pn.items()}
    S["mechanism"] = mech
    # ---- (4) spread vs area / species: one value per fascicle = median over the nerve's designs
    fasc_agg = {}
    for r in FRs:
        if r["n_inf"] or r["n_low"]:
            continue
        key = (r["nerve"], r["fasc"])
        fasc_agg.setdefault(key, dict(nerve=r["nerve"], species=r["species"], fasc=r["fasc"], area_um2=r["area_um2"],
                                      n=r["n"], cv=[], ratio=[], sdl=[], cv_dense=[], cv_cen=[]))
        a = fasc_agg[key]; a["cv"].append(r["th_cv"]); a["ratio"].append(r["th_ratio"]); a["sdl"].append(r["sd_log10"])
        (a["cv_dense"] if r["design"] == "dense" else a["cv_cen"]).append(r["th_cv"])
    FA = []
    for a in fasc_agg.values():
        FA.append(dict(nerve=a["nerve"], species=a["species"], fasc=a["fasc"], area_um2=a["area_um2"], n=a["n"],
                       cv_med=float(np.median(a["cv"])), ratio_med=float(np.median(a["ratio"])),
                       sd_log10_med=float(np.median(a["sdl"])),
                       cv_dense_med=float(np.median(a["cv_dense"])) if a["cv_dense"] else float("nan"),
                       cv_cen_med=float(np.median(a["cv_cen"])) if a["cv_cen"] else float("nan"),
                       n_designs=len(a["cv"])))
    _write_csv(f"{OUT}/per_fascicle_spread.csv", FA)
    area_stats = {}
    for sp in ("pig", "human", "all"):
        rr = [r for r in FA if sp == "all" or r["species"] == sp]
        x = [r["area_um2"] for r in rr]
        for k in ("cv_med", "ratio_med", "sd_log10_med"):
            t_ = ss.spearmanr(x, [r[k] for r in rr])
            area_stats[f"{sp}_{k}_vs_area"] = dict(r=float(t_.statistic), p=float(t_.pvalue), n=len(rr))
        area_stats[f"{sp}_cv_med"] = qs([r["cv_med"] for r in rr])
        area_stats[f"{sp}_area_um2"] = qs(x)
    # per-nerve: median within-fascicle CV vs species
    pnc = {}
    for n in nerves:
        v = [r["cv_med"] for r in FA if r["nerve"] == n]
        if v:
            pnc[n] = float(np.median(v))
    area_stats["per_nerve_cv_med"] = by_species(pnc)
    area_stats["mwu_per_nerve_cv_species_p"] = float(ss.mannwhitneyu(
        [v for n, v in pnc.items() if sp_of[n] == "human"], [v for n, v in pnc.items() if sp_of[n] == "pig"]).pvalue)
    # target-fascicle spread (centroid design) vs penalty, per target and per nerve
    tsp = []
    for r in Tn:
        fr_ = [f for f in FR if f["nerve"] == r["nerve"] and f["seed"] == r["seed"] and f["design"] == "centroid"
               and f["is_target"] and np.isfinite(f["th_cv"])]
        r["tgt_cv_cen"] = float(np.average([f["th_cv"] for f in fr_], weights=[f["n"] for f in fr_])) if fr_ else float("nan")
        tsp.append(r)
    x = [r["tgt_cv_cen"] for r in tsp if np.isfinite(r["tgt_cv_cen"])]
    y = [r["pen_cen_dc"] for r in tsp if np.isfinite(r["tgt_cv_cen"])]
    t_ = ss.spearmanr(x, y)
    area_stats["per_target_tgtCV_vs_pen"] = dict(r=float(t_.statistic), p=float(t_.pvalue), n=len(x))
    for k2 in ("fibers_per_tgt_fasc", "tgt_fasc_area_mean_um2"):
        t_ = ss.spearmanr([r[k2] for r in Tn], [r["pen_cen_dc"] for r in Tn])
        area_stats[f"per_target_{k2}_vs_pen_cen"] = dict(r=float(t_.statistic), p=float(t_.pvalue), n=len(Tn))
        for kk in ("comp_partial_tgt", "comp_whole_tgt", "comp_whole_off", "comp_partial_off",
                   "term_weighting", "term_represent", "term_optim"):
            t_ = ss.spearmanr([r[k2] for r in Tn], [r[kk] for r in Tn])
            area_stats[f"per_target_{k2}_vs_{kk}"] = dict(r=float(t_.statistic), p=float(t_.pvalue))
    pcv = per_nerve("tgt_cv_cen", rows=tsp)
    t_ = ss.spearmanr([pcv[n] for n in nerves if n in pcv], [pn_cen_dc[n] for n in nerves if n in pcv])
    area_stats["per_nerve_tgtCV_vs_pen_cen"] = dict(r=float(t_.statistic), p=float(t_.pvalue))
    S["spread_vs_area"] = area_stats
    _write_csv(f"{OUT}/per_target.csv", T)  # rewrite with tgt_cv_cen where present
    json.dump(S, open(f"{OUT}/stats.json", "w"), indent=1, default=float)
    return S
