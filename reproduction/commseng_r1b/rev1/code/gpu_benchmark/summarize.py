"""Collect timings -> benchmark.csv (+ copies into rev1/results/gpu_benchmark when FINAL=1)."""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import sys, os, json, re, glob
import numpy as np, pandas as pd
OUTD = sys.argv[1]
ROOT = _ARCHIVE_ROOT
rows = []
for f in sorted(glob.glob(f"{OUTD}/time_*.json")):
    rows += json.load(open(f))
df = pd.DataFrame(rows)
# CoreNEURON internal solver time: k-th "Solver Time" line in time_<model>.log <-> k-th CoreNEURON psolve row
df["cn_solver_s"] = np.nan
for model in df.model.unique():
    log = f"{OUTD}/time_{model}.log"
    if not os.path.exists(log):
        continue
    st = [float(x) for x in re.findall(r"Solver Time\s*:\s*([0-9.eE+-]+)", open(log).read())]
    idx = df.index[(df.model == model) & (df.engine.str.startswith("cn_"))]
    if len(st) == len(idx):
        df.loc[idx, "cn_solver_s"] = st
    else:
        print(f"WARNING {model}: {len(st)} 'Solver Time' lines vs {len(idx)} CoreNEURON psolves; solver time not assigned")
df.to_csv(f"{OUTD}/timings_raw.csv", index=False)
t = df[~df.warmup.astype(bool)]
agg = t.groupby(["model", "N", "engine", "variant"]).agg(
    n_repeats=("wall_s", "size"), median_wall_s=("wall_s", "median"), min_wall_s=("wall_s", "min"),
    max_wall_s=("wall_s", "max"), median_cn_solver_s=("cn_solver_s", "median"),
    n_fibers_fired=("n_fibers_fired", "last")).reset_index()
if "compile_s" in t:
    comp = t.groupby(["model", "N", "engine", "variant"])["compile_s"].first().reset_index()
    agg = agg.merge(comp, how="left")
# paper CPU baseline (PyFibers serial, single thread) + paper jaxon GPU numbers
paper = json.load(open(f"{ROOT}/outputs/scaling/data_scaling.json"))["models"]
pp = {m["model"]: m for m in paper}
agg["paper_pyfibers_cpu_serial_s"] = [pp[m]["pyfibers"].get(str(n)) for m, n in zip(agg.model, agg.N)]
agg["paper_jaxon_gpu_run_s"] = [pp[m]["jaxley_gpu"]["run"].get(str(n)) for m, n in zip(agg.model, agg.N)]
gpu = open(f"{OUTD}/gpu_info.csv").read().strip().splitlines()[-1] if os.path.exists(f"{OUTD}/gpu_info.csv") else "?"
agg["gpu"] = gpu.split(",")[0]
# speedups (jaxon median / reference median, same model & N)
jx = agg[agg.engine == "jaxon_gpu"].set_index(["model", "N"])["median_wall_s"]
def sp(r, col):
    try:
        return r[col] / jx.loc[(r.model, r.N)]
    except KeyError:
        return np.nan
agg["speedup_jaxon_vs_this_wall"] = [sp(r, "median_wall_s") for _, r in agg.iterrows()]
agg["speedup_jaxon_vs_this_cn_solver"] = [sp(r, "median_cn_solver_s") for _, r in agg.iterrows()]
agg["speedup_jaxon_vs_paper_pyfibers"] = [ (r.paper_pyfibers_cpu_serial_s / jx.loc[(r.model, r.N)]) if (r.paper_pyfibers_cpu_serial_s and (r.model, r.N) in jx.index) else np.nan for _, r in agg.iterrows()]
agg = agg.sort_values(["model", "N", "engine", "variant"])
agg.to_csv(f"{OUTD}/benchmark.csv", index=False)
print(agg.to_string())
if os.environ.get("FINAL") == "1":
    dst = f"{ROOT}/rev1/results/gpu_benchmark"
    agg.to_csv(f"{dst}/benchmark.csv", index=False)
    open(f"{dst}/DONE", "w").write(f"{OUTD}\n")
print("SUMMARY_DONE")
