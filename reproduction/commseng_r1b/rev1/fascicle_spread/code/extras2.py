"""Stage 3: fascicle granularity of the target (how much target fraction one whole-fascicle flip costs) vs penalty.
granularity = largest share of the target's fibres held by one target fascicle; also 1/n_tgt_fasc and the
off-target analogue (largest off-target fascicle share of off-target fibres).  Writes OUT/stats_extra2.json."""
import json, csv
import numpy as np
from scipy import stats as ss
import fs_analysis as A
OUT = A.OUT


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


def qs(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return dict(n=int(len(v)), median=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


T = rd(f"{OUT}/per_target.csv"); FR = rd(f"{OUT}/per_fascicle_design.csv")
Tn = [r for r in T if not r["degenerate"]]
nerves = sorted({r["nerve"] for r in T}); sp_of = {r["nerve"]: r["species"] for r in T}

for r in Tn:
    f = [x for x in FR if x["nerve"] == r["nerve"] and x["seed"] == r["seed"] and x["design"] == "dense"]
    nt = [x["n"] for x in f if x["is_target"]]; no = [x["n"] for x in f if not x["is_target"]]
    r["gran_tgt"] = max(nt) / sum(nt); r["inv_n_tgt_fasc"] = 1.0 / len(nt)
    r["gran_off"] = max(no) / sum(no) if no else float("nan")
    r["n_tgt_fasc_ne"] = len(nt); r["n_off_fasc_ne"] = len(no)
X = {}
for sp in ("pig", "human"):
    rr = [r for r in Tn if r["species"] == sp]
    X[f"{sp}_target"] = {k: qs([float(r[k]) for r in rr]) for k in ("gran_tgt", "inv_n_tgt_fasc", "gran_off",
                                                                     "n_tgt_fasc_ne", "n_off_fasc_ne", "n_fasc")}
PN = {}
for n in nerves:
    rr = [r for r in Tn if r["nerve"] == n]
    PN[n] = {k: float(np.mean([r[k] for r in rr])) for k in ("gran_tgt", "inv_n_tgt_fasc", "pen_cen_dc", "pen_stratavg",
                                                             "comp_whole_tgt", "fibers_per_tgt_fasc")}
for lvl, rows in (("per_target", Tn), ("per_nerve", list(PN.values()))):
    for xk in ("gran_tgt", "inv_n_tgt_fasc"):
        for yk in ("pen_cen_dc", "pen_stratavg", "comp_whole_tgt"):
            t = ss.spearmanr([r[xk] for r in rows], [r[yk] for r in rows])
            X[f"{lvl}:{xk}~{yk}"] = dict(r=float(t.statistic), p=float(t.pvalue), n=len(rows))
t = ss.spearmanr([PN[n]["fibers_per_tgt_fasc"] for n in nerves], [PN[n]["gran_tgt"] for n in nerves])
X["per_nerve:fibers_per_tgt_fasc~gran_tgt"] = dict(r=float(t.statistic), p=float(t.pvalue))
X["mwu_species_gran_tgt_per_nerve_p"] = float(ss.mannwhitneyu([PN[n]["gran_tgt"] for n in nerves if sp_of[n] == "human"],
                                                             [PN[n]["gran_tgt"] for n in nerves if sp_of[n] == "pig"]).pvalue)
X["per_nerve_gran"] = {sp: qs([PN[n]["gran_tgt"] for n in nerves if sp_of[n] == sp]) for sp in ("pig", "human")}
with open(f"{OUT}/per_target_granularity.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["nerve", "species", "seed", "gran_tgt", "inv_n_tgt_fasc", "gran_off",
                                    "n_tgt_fasc_ne", "n_off_fasc_ne", "pen_cen_dc"])
    for r in Tn:
        w.writerow([r["nerve"], r["species"], int(r["seed"]), r["gran_tgt"], r["inv_n_tgt_fasc"], r["gran_off"],
                    r["n_tgt_fasc_ne"], r["n_off_fasc_ne"], r["pen_cen_dc"]])
json.dump(X, open(f"{OUT}/stats_extra2.json", "w"), indent=1, default=float)
print("EXTRAS2_OK")
