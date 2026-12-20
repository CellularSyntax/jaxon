#!/usr/bin/env python
"""rev1 n10k track -- merge finished units.

convergence_n10k.csv : SAME 16 columns as rev1/results/convergence/convergence.csv.
    N10k units -> N = 10000 rows (design redrawn_at_N | paper_design_rescored);
    fields of the N = 10000 population are INTERPOLATED (within-fascicle TPS from the
    stored golgi paths), see RUN_INFO.  Paper N = 1000 rows (design "paper",
    outputs/duke_sweeps_fixed) are appended for the same (nerve, seed) pairs.
loo_validation.csv   : LOO units (paper's 1000 fibres with leave-one-out interpolated
    fields) in the same columns + design loo_redrawn | loo_paper_design_rescored.
penalty = si_dense_N - si_transfer.
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import csv
import json
import os

ROOT = _ARCHIVE_ROOT
TR = f"{ROOT}/rev1/n10k"
QDIR, RES, OUTR = f"{TR}/queue", f"{TR}/results", f"{TR}/outputs"
PAPER = f"{ROOT}/outputs/duke_sweeps_fixed"
COLS = ["nerve", "species", "N", "target_seed", "si_dense_N", "strategy", "si_sparse", "si_transfer",
        "penalty", "design", "n_fibers_actual", "n_target_actual", "target_ids", "target_match",
        "si_dense_paper_N1000", "unit"]
units = [ln.split("\t")[0].strip() for ln in open(f"{QDIR}/units.tsv") if ln.strip() and not ln.startswith("#")]
units = [u for u in units if not u.startswith("SMOKE")]
species = lambda n: "human" if n.startswith("human") else "swine"
lab = lambda r: "centroid" if r["strategy"] == "centroid" else f"random{int(r['n_per_fascicle'])}"
rows = {"N10k": [], "LOO": []}
status, pairs = {}, set()
for u in units:
    tag, nerve, s = u.split("__")
    seed = int(s[1:])
    status[u] = "done" if os.path.exists(f"{QDIR}/{u}.done") else ("failed" if os.path.exists(f"{QDIR}/{u}.failed") else "unresolved")
    pairs.add((nerve, seed))
    if status[u] != "done":
        continue
    d = f"{OUTR}/{'N10k' if tag == 'N10k' else 'LOO1000'}/{nerve}"
    ex = json.load(open(f"{d}/rev1_extras_seed_{seed:04d}.json"))
    dn = json.load(open(f"{d}/data_seed_{seed:04d}.json"))
    sp = json.load(open(f"{d}/sparse_sampling_seed_{seed:04d}.json"))
    si_d = dn["rect"]["achievable_si"]
    tm = bool(ex.get("target_match_precheck") and ex.get("target_match_dense_json") and ex.get("target_match_sparse_json"))
    N = 10000 if tag == "N10k" else 1000
    pre = "" if tag == "N10k" else "loo_"
    base = dict(nerve=nerve, species=species(nerve), N=N, target_seed=seed, si_dense_N=si_d,
                n_fibers_actual=ex.get("n_fibers_actual"), n_target_actual=ex.get("n_target_actual"),
                target_ids=" ".join(map(str, ex.get("target_ids", []))), target_match=tm,
                si_dense_paper_N1000=ex["paper_ref"]["si_dense"], unit=u)
    for r in sp["results"]:
        st_ = r["si_transfer"]
        rows[tag].append({**base, "strategy": lab(r), "si_sparse": r["si"], "si_transfer": st_,
                          "penalty": (si_d - st_) if st_ is not None else None,
                          "design": pre + ("redrawn_at_N" if tag == "N10k" else "redrawn")})
    for k, v in (ex.get("paper_design_rescored_at_N") or {}).items():
        if k == "paper_dense_amps" or v is None:
            continue
        rows[tag].append({**base, "strategy": k, "si_sparse": v["si_sparse_paper"], "si_transfer": v["si_transfer_at_N"],
                          "penalty": si_d - v["si_transfer_at_N"], "design": pre + "paper_design_rescored"})
for nerve, seed in sorted(pairs):
    dn = json.load(open(f"{PAPER}/{nerve}/data_seed_{seed:04d}.json"))
    sp = json.load(open(f"{PAPER}/{nerve}/sparse_sampling_seed_{seed:04d}.json"))
    si_d = dn["rect"]["achievable_si"]
    for r in sp["results"]:
        st_ = r["si_transfer"]
        rows["N10k"].append(dict(nerve=nerve, species=species(nerve), N=1000, target_seed=seed, si_dense_N=si_d,
                                 strategy=lab(r), si_sparse=r["si"], si_transfer=st_,
                                 penalty=(si_d - st_) if st_ is not None else None, design="paper",
                                 n_fibers_actual=dn["rect"]["firing"]["n_total"], n_target_actual=dn["rect"]["firing"]["n_target"],
                                 target_ids=" ".join(map(str, dn["cluster"]["target_ids"])), target_match=True,
                                 si_dense_paper_N1000=si_d, unit="paper:duke_sweeps_fixed"))
os.makedirs(RES, exist_ok=True)
for tag, fn in (("N10k", "convergence_n10k.csv"), ("LOO", "loo_validation.csv")):
    rr = sorted(rows[tag], key=lambda r: (r["species"], r["nerve"], r["target_seed"], r["design"], r["strategy"], r["N"]))
    with open(f"{RES}/{fn}.tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rr)
    os.replace(f"{RES}/{fn}.tmp", f"{RES}/{fn}")
json.dump(dict(status=status, n_rows={k: len(v) for k, v in rows.items()}), open(f"{RES}/status.json", "w"), indent=1)
print(f"merged; done={sum(v == 'done' for v in status.values())} failed={sum(v == 'failed' for v in status.values())}")
