#!/usr/bin/env python3
"""rev1 multi-seed track: merge all sparse-draw realisations into one compact CSV.

Realisations (rng seed -> tree):
  42 (paper, realisation 0)  outputs/duke_sweeps_fixed            centroid + random 1/3/10
   1                         outputs/duke_sweeps_fixed_rs1        centroid + random 1
   2                         outputs/duke_sweeps_fixed_rs2        centroid + random 1
   3                         outputs/rev1/multiseed/sparse_rs3    centroid + random 1 (57 old + completed)
   4                         outputs/rev1/multiseed/sparse_rs4    centroid + random 1/3/10
   5,6,7                     outputs/rev1/multiseed/sparse_rs{K}  centroid + random 3/10
si_dense = rect.achievable_si of the paper dense run (duke_sweeps_fixed data_seed json),
which is the dense_si used by figures_duke_main.py.  Read-only on every source tree.
Writes rev1/results/multiseed/{sparse_realizations.csv, sparse_realizations_qc.csv,
summary.json, DONE}.  Safe to re-run manually: python3 merge.py [--partial]
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import csv, json, os, sys, time

ROOT = _ARCHIVE_ROOT
O = f"{ROOT}/outputs"
RES = f"{ROOT}/rev1/results/multiseed"
CL = f"{ROOT}/rev1/claims/multiseed"
QFILE = f"{ROOT}/rev1/queue/multiseed/units.json"
TREES = [(0, 42, f"{O}/duke_sweeps_fixed"), (1, 1, f"{O}/duke_sweeps_fixed_rs1"),
         (2, 2, f"{O}/duke_sweeps_fixed_rs2")] + \
        [(K, K, f"{O}/rev1/multiseed/sparse_rs{K}") for K in (3, 4, 5, 6, 7)]
MAX_TGT_FRAC = 0.6
COLS = ["realization", "rng_seed", "nerve", "species", "target_seed", "strategy",
        "n_per_fascicle", "n_fibers", "n_target_fibers", "si_sparse", "si_transfer",
        "si_dense", "wall_s"]


def main(partial=False):
    os.umask(0o002)
    q = json.load(open(QFILE))
    nerves = q["nerves"]
    os.makedirs(RES, exist_ok=True)
    rows, qc = [], []
    dense = {}
    for n in nerves:
        for s in range(4):
            d = json.load(open(f"{O}/duke_sweeps_fixed/{n}/data_seed_{s:04d}.json"))
            tm = d["nerve"]["target_mask"]
            dense[(n, s)] = (float(d["rect"].get("achievable_si", abs(d["rect"]["final_si"]))),
                             list(d["cluster"]["target_ids"]),
                             sum(1 for x in tm if x) / max(1, len(tm)))
    fixed_centroid = {}
    for real, rng, tree in TREES:
        for n in nerves:
            for s in range(4):
                p = f"{tree}/{n}/sparse_sampling_seed_{s:04d}.json"
                si_dense, tids, frac = dense[(n, s)]
                rec = {"realization": real, "rng_seed": rng, "nerve": n, "target_seed": s,
                       "tree": os.path.relpath(tree, ROOT), "target_frac": round(frac, 4),
                       "degenerate": frac > MAX_TGT_FRAC}
                if not os.path.exists(p):
                    rec["status"] = "missing"; qc.append(rec); continue
                try:
                    d = json.load(open(p))
                except Exception as e:
                    rec["status"] = f"unreadable:{e}"; qc.append(rec); continue
                rec["status"] = "ok"
                rec["targets_match"] = list(d.get("target_ids", [])) == tids
                rec["pulse"] = f"{d.get('pulse_shape')}/{d.get('pulse_pw_ms')}"
                for e in d["results"]:
                    rows.append({
                        "realization": real, "rng_seed": rng, "nerve": n,
                        "species": "human" if n.startswith("human") else "swine",
                        "target_seed": s, "strategy": e["strategy"],
                        "n_per_fascicle": e["n_per_fascicle"], "n_fibers": e["n_fibers"],
                        "n_target_fibers": e["n_target_fibers"], "si_sparse": e["si"],
                        "si_transfer": e["si_transfer"], "si_dense": si_dense,
                        "wall_s": round(float(e.get("wall_s") or 0.0), 1)})
                    if e["strategy"] == "centroid":
                        if real == 0:
                            fixed_centroid[(n, s)] = e
                        elif (n, s) in fixed_centroid and e.get("amps_mA") is not None:
                            f0 = fixed_centroid[(n, s)]
                            rec["centroid_amps_equal_fixed"] = e["amps_mA"] == f0["amps_mA"]
                            if e["si_transfer"] is not None and f0["si_transfer"] is not None:
                                rec["centroid_dsi_transfer"] = abs(e["si_transfer"] - f0["si_transfer"])
                qc.append(rec)
    # queue status
    st = {"done": 0, "failed": 0, "noresult": 0, "open": 0}
    for u in q["units"]:
        b = f"{CL}/{u['id']}"
        k = ("done" if os.path.exists(b + ".done") else "failed" if os.path.exists(b + ".failed")
             else "noresult" if os.path.exists(b + ".noresult") else "open")
        st[k] += 1
    tmp = f"{RES}/sparse_realizations.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    os.replace(tmp, f"{RES}/sparse_realizations.csv")
    qcols = ["realization", "rng_seed", "nerve", "target_seed", "tree", "status", "target_frac",
             "degenerate", "targets_match", "pulse", "centroid_amps_equal_fixed", "centroid_dsi_transfer"]
    with open(f"{RES}/sparse_realizations_qc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=qcols, extrasaction="ignore"); w.writeheader(); w.writerows(qc)
    cnt = {}
    for r in rows:
        k = f"rng{r['rng_seed']}:{r['strategy']}{r['n_per_fascicle']}"
        cnt[k] = cnt.get(k, 0) + 1
    ceq = [r.get("centroid_amps_equal_fixed") for r in qc if "centroid_amps_equal_fixed" in r]
    summ = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_rows": len(rows),
            "rows_per_realisation_strategy": cnt, "queue_status": st,
            "centroid_amps_equal_fixed": f"{sum(1 for x in ceq if x)}/{len(ceq)}",
            "centroid_max_dsi_transfer": max([r.get("centroid_dsi_transfer", 0) for r in qc] or [0]),
            "targets_mismatch": sum(1 for r in qc if r.get("targets_match") is False),
            "missing_files": sum(1 for r in qc if r["status"] != "ok"), "partial": partial}
    json.dump(summ, open(f"{RES}/summary.json", "w"), indent=1)
    if not partial:
        open(f"{RES}/DONE", "w").write(json.dumps(summ))
    print(json.dumps(summ))


if __name__ == "__main__":
    main(partial="--partial" in sys.argv)
