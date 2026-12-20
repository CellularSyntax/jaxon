#!/usr/bin/env python
"""rev1 convergence track -- merge all finished units into
rev1/results/convergence/convergence.csv (+ summary + status).

Rows (one per nerve x N x target_seed x strategy x design):
  design = "redrawn_at_N"          driver default: sparse fibres drawn from the
                                   N-fibre dense population, optimised, re-scored
                                   on that N-fibre population.
  design = "paper_design_rescored" the paper's own N=1000 sparse designs
                                   (outputs/duke_sweeps_fixed amps_mA) re-scored on
                                   the N-fibre population (isolates the reference
                                   size from the sparse redraw).
  N = 1000 rows are the paper's outputs/duke_sweeps_fixed values (design "paper").
penalty = si_dense_N - si_transfer.
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import csv
import glob
import json
import os
import statistics as st

ROOT = _ARCHIVE_ROOT
QDIR = f"{ROOT}/rev1/queue/convergence"
RES = f"{ROOT}/rev1/results/convergence"
OUTR = f"{ROOT}/outputs/rev1/convergence"
PAPER = f"{ROOT}/outputs/duke_sweeps_fixed"

units = [ln.split("\t")[0].strip() for ln in open(f"{QDIR}/units.tsv") if ln.strip() and not ln.startswith("#")]
species = lambda n: "human" if n.startswith("human") else "swine"
lab = lambda r: "centroid" if r["strategy"] == "centroid" else f"random{int(r['n_per_fascicle'])}"
COLS = ["nerve", "species", "N", "target_seed", "si_dense_N", "strategy", "si_sparse", "si_transfer",
        "penalty", "design", "n_fibers_actual", "n_target_actual", "target_ids", "target_match",
        "si_dense_paper_N1000", "unit"]
rows, status = [], {}
nerve_seeds = set()
for u in units:
    tag, nerve, s = u.split("__")
    seed = int(s[1:])
    status[u] = "done" if os.path.exists(f"{QDIR}/{u}.done") else ("failed" if os.path.exists(f"{QDIR}/{u}.failed") else "unresolved")
    if tag == "REPRO":
        continue
    nerve_seeds.add((nerve, seed))
    if status[u] != "done":
        continue
    N = int(tag[1:])
    d = f"{OUTR}/{tag}/{nerve}"
    ex = json.load(open(f"{d}/rev1_extras_seed_{seed:04d}.json"))
    dn = json.load(open(f"{d}/data_seed_{seed:04d}.json"))
    sp = json.load(open(f"{d}/sparse_sampling_seed_{seed:04d}.json"))
    si_d = dn["rect"]["achievable_si"]
    tm = bool(ex.get("target_match_precheck") and ex.get("target_match_dense_json") and ex.get("target_match_sparse_json"))
    base = dict(nerve=nerve, species=species(nerve), N=N, target_seed=seed, si_dense_N=si_d,
                n_fibers_actual=ex.get("n_fibers_actual"), n_target_actual=ex.get("n_target_actual"),
                target_ids=" ".join(map(str, ex.get("target_ids", []))), target_match=tm,
                si_dense_paper_N1000=ex["paper_ref"]["si_dense"], unit=u)
    for r in sp["results"]:
        st_ = r["si_transfer"]
        rows.append({**base, "strategy": lab(r), "si_sparse": r["si"], "si_transfer": st_,
                     "penalty": (si_d - st_) if st_ is not None else None, "design": "redrawn_at_N"})
    for k, v in (ex.get("paper_design_rescored_at_N") or {}).items():
        if k == "paper_dense_amps" or v is None:
            continue
        rows.append({**base, "strategy": k, "si_sparse": v["si_sparse_paper"], "si_transfer": v["si_transfer_at_N"],
                     "penalty": si_d - v["si_transfer_at_N"], "design": "paper_design_rescored"})
# paper N=1000 reference rows
for nerve, seed in sorted(nerve_seeds):
    dn = json.load(open(f"{PAPER}/{nerve}/data_seed_{seed:04d}.json"))
    sp = json.load(open(f"{PAPER}/{nerve}/sparse_sampling_seed_{seed:04d}.json"))
    si_d = dn["rect"]["achievable_si"]
    for r in sp["results"]:
        st_ = r["si_transfer"]
        rows.append(dict(nerve=nerve, species=species(nerve), N=1000, target_seed=seed, si_dense_N=si_d,
                         strategy=lab(r), si_sparse=r["si"], si_transfer=st_,
                         penalty=(si_d - st_) if st_ is not None else None, design="paper",
                         n_fibers_actual=dn["rect"]["firing"]["n_total"], n_target_actual=dn["rect"]["firing"]["n_target"],
                         target_ids=" ".join(map(str, dn["cluster"]["target_ids"])), target_match=True,
                         si_dense_paper_N1000=si_d, unit="paper:duke_sweeps_fixed"))
rows.sort(key=lambda r: (r["species"], r["nerve"], r["target_seed"], r["design"], r["strategy"], r["N"]))
os.makedirs(RES, exist_ok=True)
with open(f"{RES}/convergence.csv.tmp", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS)
    w.writeheader()
    w.writerows(rows)
os.replace(f"{RES}/convergence.csv.tmp", f"{RES}/convergence.csv")

# summary: per species x N x strategy x design
grp = {}
for r in rows:
    if r["penalty"] is None:
        continue
    designs = [r["design"]] if r["design"] != "paper" else ["redrawn_at_N", "paper_design_rescored"]
    for dsg in designs:
        grp.setdefault((r["species"], dsg, r["strategy"], r["N"]), []).append(r)
with open(f"{RES}/convergence_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["species", "design", "strategy", "N", "n_units", "median_si_dense", "mean_si_dense",
                "median_penalty", "mean_penalty", "max_penalty"])
    for k in sorted(grp):
        g = grp[k]
        sd = [x["si_dense_N"] for x in g]
        pn = [x["penalty"] for x in g]
        w.writerow([*k, len(g), round(st.median(sd), 4), round(st.mean(sd), 4),
                    round(st.median(pn), 4), round(st.mean(pn), 4), round(max(pn), 4)])
# REPRO + status
repro = {}
for f in glob.glob(f"{OUTR}/repro_N1000/*/rev1_extras_seed_*.json"):
    e = json.load(open(f))
    repro[e["unit"]] = dict(repro_dense_rerun=e.get("repro_dense_rerun"),
                            repro_full_population=e.get("repro_full_population", {}).get("max_abs_diff"))
json.dump(dict(status=status, n_rows=len(rows), repro=repro), open(f"{RES}/convergence_status.json", "w"), indent=1)
print(f"merged {len(rows)} rows; done={sum(v=='done' for v in status.values())} failed={sum(v=='failed' for v in status.values())}")
