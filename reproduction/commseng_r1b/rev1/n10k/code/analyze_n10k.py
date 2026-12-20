"""rev1 n10k -- local analysis of harvested results.
Inputs: RES_DIR (extracted n10k_results.tgz: outputs/N10k, outputs/LOO1000, queue),
        CONV (rev1/results/convergence/convergence.csv, N <= 1000).
Outputs (deliver/): convergence_n10k.csv (16-column convergence schema),
        n10k_loo_si_validation.csv, n10k_paired_vs_1000.csv, n10k_paired_tests.csv.
"""
import json, os, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES_DIR = os.environ.get("RES_DIR", "res")
CONV = os.environ.get("CONV", "data/rev1/results/convergence/convergence.csv")
PAPER = os.environ.get("PAPER", "data/outputs/duke_sweeps_fixed")
OUT = "deliver"
os.makedirs(OUT, exist_ok=True)
COLS = ["nerve", "species", "N", "target_seed", "si_dense_N", "strategy", "si_sparse", "si_transfer",
        "penalty", "design", "n_fibers_actual", "n_target_actual", "target_ids", "target_match",
        "si_dense_paper_N1000", "unit"]
species = lambda n: "human" if n.startswith("human") else "swine"
lab = lambda r: "centroid" if r["strategy"] == "centroid" else f"random{int(r['n_per_fascicle'])}"
STRATS = ["centroid", "random1", "random3", "random10"]


def unit_rows(sub, tag, N, pre):
    rows, meta = [], []
    for ex_p in sorted(glob.glob(f"{RES_DIR}/outputs/{sub}/*/rev1_extras_seed_*.json")):
        ex = json.load(open(ex_p))
        d = os.path.dirname(ex_p)
        seed = ex["seed"]
        dn = json.load(open(f"{d}/data_seed_{seed:04d}.json"))
        sp = json.load(open(f"{d}/sparse_sampling_seed_{seed:04d}.json"))
        si_d = dn["rect"]["achievable_si"]
        tm = bool(ex.get("target_match_precheck") and ex.get("target_match_dense_json") and ex.get("target_match_sparse_json"))
        base = dict(nerve=ex["nerve"], species=species(ex["nerve"]), N=N, target_seed=seed, si_dense_N=si_d,
                    n_fibers_actual=ex["n_fibers_actual"], n_target_actual=ex["n_target_actual"],
                    target_ids=" ".join(map(str, ex["target_ids"])), target_match=tm,
                    si_dense_paper_N1000=ex["paper_ref"]["si_dense"], unit=ex["unit"])
        for r in sp["results"]:
            st = r["si_transfer"]
            rows.append({**base, "strategy": lab(r), "si_sparse": r["si"], "si_transfer": st,
                         "penalty": None if st is None else si_d - st, "design": pre + "redrawn_at_N"})
        for k, v in ex["paper_design_rescored_at_N"].items():
            if k == "paper_dense_amps" or v is None:
                continue
            rows.append({**base, "strategy": k, "si_sparse": v["si_sparse_paper"], "si_transfer": v["si_transfer_at_N"],
                         "penalty": si_d - v["si_transfer_at_N"], "design": pre + "paper_design_rescored"})
        meta.append(dict(unit=ex["unit"], nerve=ex["nerve"], seed=seed, gpu=ex["jax_devices"][0], host=ex["host"],
                         slurm_job=ex.get("slurm_job"), worker=ex.get("worker"), n_fibers=ex["n_fibers_actual"],
                         n_target=ex["n_target_actual"], target_fraction=ex.get("target_fraction"),
                         si_dense=si_d, si_paper_dense_amps_rescored=ex["paper_design_rescored_at_N"]["paper_dense_amps"]["si"],
                         rect_time_s=ex.get("rect_time_s"), rect_iters=ex.get("rect_n_iters_run"),
                         unit_wall_s=ex.get("unit_wall_s"), fd_chunk=ex.get("fd_chunk"),
                         orig_pop_repro_max_dSI=ex["check_original_population"]["max_abs_dSI_vs_paper"],
                         orig_vs_patched_dSI=ex["check_original_population"]["orig_vs_patched_dSI"],
                         peak_mem_GB=(ex.get("mem_end") or {}).get("peak_GB")))
    return pd.DataFrame(rows, columns=COLS), pd.DataFrame(meta)


def paper_rows(pairs):
    rows = []
    for nerve, seed in sorted(pairs):
        dn = json.load(open(f"{PAPER}/{nerve}/data_seed_{seed:04d}.json"))
        sp = json.load(open(f"{PAPER}/{nerve}/sparse_sampling_seed_{seed:04d}.json"))
        si_d = dn["rect"]["achievable_si"]
        for r in sp["results"]:
            st = r["si_transfer"]
            rows.append(dict(nerve=nerve, species=species(nerve), N=1000, target_seed=seed, si_dense_N=si_d,
                             strategy=lab(r), si_sparse=r["si"], si_transfer=st,
                             penalty=None if st is None else si_d - st, design="paper",
                             n_fibers_actual=dn["rect"]["firing"]["n_total"], n_target_actual=dn["rect"]["firing"]["n_target"],
                             target_ids=" ".join(map(str, dn["cluster"]["target_ids"])), target_match=True,
                             si_dense_paper_N1000=si_d, unit="paper:duke_sweeps_fixed"))
    return pd.DataFrame(rows, columns=COLS)


n10k, meta_n = unit_rows("N10k", "N10k", 10000, "")
loo, meta_l = unit_rows("LOO1000", "LOO", 1000, "loo_")
pairs = set(zip(n10k.nerve, n10k.target_seed)) | set(zip(loo.nerve, loo.target_seed))
pap = paper_rows(pairs)
conv_new = pd.concat([n10k, pap]).sort_values(["species", "nerve", "target_seed", "design", "strategy", "N"])
conv_new.to_csv(f"{OUT}/convergence_n10k.csv", index=False)
pd.concat([meta_n.assign(kind="N10k"), meta_l.assign(kind="LOO1000")]).to_csv(f"{OUT}/n10k_unit_meta.csv", index=False)

# ── LOO SI-level validation table ──────────────────────────────────────
k = ["nerve", "target_seed", "strategy"]
P = pap[k + ["si_dense_N", "si_transfer", "penalty"]].rename(columns={"si_dense_N": "si_dense_paper", "si_transfer": "si_transfer_paper", "penalty": "penalty_paper"})
lv = []
for dsg in ["loo_paper_design_rescored", "loo_redrawn_at_N"]:
    x = loo[loo.design == dsg][k + ["si_dense_N", "si_transfer", "penalty"]].merge(P, on=k)
    x["design"] = dsg
    lv.append(x)
lv = pd.concat(lv)
lv["d_si_dense"] = lv.si_dense_N - lv.si_dense_paper
lv["d_si_transfer"] = lv.si_transfer - lv.si_transfer_paper
lv["d_penalty"] = lv.penalty - lv.penalty_paper
lv = lv.merge(meta_l[["nerve", "seed", "si_paper_dense_amps_rescored"]].rename(columns={"seed": "target_seed"}), on=["nerve", "target_seed"])
lv.to_csv(f"{OUT}/n10k_loo_si_validation.csv", index=False)

# ── paired 1e4 vs 1000 ─────────────────────────────────────────────────
pr = []
for dsg in ["paper_design_rescored", "redrawn_at_N"]:
    x = n10k[n10k.design == dsg][k + ["species", "si_dense_N", "si_transfer", "penalty"]].merge(P, on=k)
    x["design"] = dsg
    pr.append(x)
pr = pd.concat(pr)
pr["d_si_dense"] = pr.si_dense_N - pr.si_dense_paper
pr["d_penalty"] = pr.penalty - pr.penalty_paper
pr.to_csv(f"{OUT}/n10k_paired_vs_1000.csv", index=False)


def wil(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    nz = a[np.abs(a) > 1e-12]
    if len(nz) == 0:
        return np.nan
    return float(wilcoxon(a, zero_method="zsplit", alternative="two-sided", method="exact" if len(nz) == len(a) else "auto").pvalue)


tests = []
for dsg in ["paper_design_rescored", "redrawn_at_N"]:
    for st in STRATS + ["all"]:
        x = pr[(pr.design == dsg) & ((pr.strategy == st) if st != "all" else True)]
        tests.append(dict(design=dsg, strategy=st, n=len(x), quantity="penalty",
                          median_1000=x.penalty_paper.median(), median_10k=x.penalty.median(),
                          median_diff=x.d_penalty.median(), mean_diff=x.d_penalty.mean(),
                          min_diff=x.d_penalty.min(), max_diff=x.d_penalty.max(), wilcoxon_p=wil(x.d_penalty)))
sd = pr[(pr.design == "paper_design_rescored") & (pr.strategy == "centroid")]
tests.append(dict(design="dense", strategy="-", n=len(sd), quantity="si_dense", median_1000=sd.si_dense_paper.median(),
                  median_10k=sd.si_dense_N.median(), median_diff=sd.d_si_dense.median(), mean_diff=sd.d_si_dense.mean(),
                  min_diff=sd.d_si_dense.min(), max_diff=sd.d_si_dense.max(), wilcoxon_p=wil(sd.d_si_dense)))
pd.DataFrame(tests).to_csv(f"{OUT}/n10k_paired_tests.csv", index=False)
print(pd.DataFrame(tests).round(4).to_string())
