"""Collect rev1 coreneuron_field outputs -> results/summary/*.csv + summary.json (pandas, jaxfibers.sqsh)."""
import os, re, json, glob
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_af import *  # noqa

S = f"{TRACK}/results/summary"
os.makedirs(S, exist_ok=True)
OLD = pd.read_csv(f"{ROOT}/rev1/results/gpu_benchmark/benchmark_headline.csv")
summary = {}
val_rows, raw = [], []


def solver_times(log):
    return [float(x) for x in re.findall(r"Solver Time\s*:\s*([0-9.eE+-]+)", open(log).read())]


for m in ["Sundt", "Rattay"]:
    U = f"{TRACK}/results/{m}"
    F = np.load(field_path(m))
    prep = json.load(open(f"{U}/prep.json"))
    TD = open(f"{U}/timing_dir.txt").read().strip()
    d = dict(prep=prep)
    # ---- validation thresholds
    thr = {"jaxon_field": F["thr_val_field"], "jaxon_af": F["thr_val_af"]}
    tr = {"jaxon_field": (F["tr_field_hi"], F["tr_field_lo"]), "jaxon_af": (F["tr_af_hi"], F["tr_af_lo"])}
    for e in ["cn_gpu", "neuron_af", "neuron_xc"]:
        z = np.load(f"{U}/val_{e}_{m}.npz")
        thr[e] = z["thr"]
        tr[e] = (z["tr_hi"][:, 1:], z["tr_lo"][:, 1:])   # NEURON records t = 0 first
    for i, p in enumerate(F["val_idx"]):
        r = dict(model=m, nerve=NERVE, contact=CONTACT, pool_index=int(p), thr_pool_jaxon_mA=float(F["thr_pool"][p]))
        for e, v in thr.items():
            r[f"thr_{e}_mA"] = float(v[i])
        for e in ["jaxon_af", "cn_gpu", "neuron_af", "neuron_xc"]:
            r[f"reldiff_{e}_vs_jaxon_field"] = float((thr[e][i] - thr["jaxon_field"][i]) / thr["jaxon_field"][i])
        val_rows.append(r)
    pairs = [("jaxon_field", "jaxon_af"), ("jaxon_field", "cn_gpu"), ("jaxon_field", "neuron_af"),
             ("jaxon_field", "neuron_xc"), ("cn_gpu", "neuron_af"), ("neuron_af", "neuron_xc")]
    d["thr_maxabs_reldiff"] = {f"{a}_vs_{b}": float(np.max(np.abs(thr[b] - thr[a]) / thr[a])) for a, b in pairs}
    d["trace_maxabs_dV_mV"] = {f"{a}_vs_{b}": float(max(np.abs(tr[a][0] - tr[b][0]).max(), np.abs(tr[a][1] - tr[b][1]).max()))
                               for a, b in pairs}
    # ---- N = 1000 batch peaks
    pk = {"jaxon_field": np.load(f"{TD}/jaxon_field_peaks_{m}_N1000.npz")["peak"],
          "cn_gpu": np.load(f"{TD}/batch_peaks_cn_gpu_{m}_N1000.npz")["peak"]}
    for e in ["neuron_af", "neuron_xc"]:
        pk[e] = np.load(f"{U}/batch_peaks_{e}_{m}_N1000.npz")["peak"]
    d["batch_N1000"] = {f"{a}_vs_{b}": dict(max_abs_dpeak_mV=float(np.abs(pk[a] - pk[b]).max()),
                                             fire_agree=int(((pk[a] > AP_THRESH) == (pk[b] > AP_THRESH)).sum()))
                        for a, b in pairs if a in pk and b in pk}
    d["batch_N1000_fired"] = {e: int((v > AP_THRESH).sum()) for e, v in pk.items()}
    # ---- kernel check
    kl = open(f"{U}/kcheck.log").read().splitlines()
    ak = [l for l in kl if "afield" in l]
    d["gpu_kernel_lines_with_afield"] = len(ak)
    d["gpu_kernel_example"] = ak[:3]
    # ---- timings
    rows = json.load(open(f"{TD}/time_cn_{m}.json"))
    st = solver_times(f"{TD}/time_cn_{m}.log")
    assert len(st) == len(rows), (m, len(st), len(rows))
    for r, s in zip(rows, st):
        r["cn_solver_s"] = s; r["condition"] = "field"
    raw += rows
    for r in json.load(open(f"{TD}/time_jaxon_field_{m}.json")):
        r["condition"] = "field"; raw.append(r)
    irows = json.load(open(f"{TD}/intra/time_{m}.json"))
    ist = solver_times(f"{TD}/intra/time_{m}.log")
    icn = [r for r in irows if r["engine"] == "cn_gpu"]
    assert len(ist) == len(icn), (m, len(ist), len(icn))
    for r, s in zip(icn, ist):
        r["cn_solver_s"] = s
    for r in irows:
        r["condition"] = "intracellular_repro"; r["variant"] = "intra|" + r["variant"]; raw.append(r)
    for r in json.load(open(f"{TD}/intra/time_jaxon_{m}.json")):
        r["condition"] = "intracellular_repro"; r["variant"] = "intra|" + r["variant"]; raw.append(r)
    for e in ["neuron_af", "neuron_xc"]:
        for r in json.load(open(f"{U}/time_{e}_{m}.json")):
            r["condition"] = "field"; raw.append(r)
    d["gpu"] = open(f"{TD}/gpu_info.csv").read().strip().splitlines()[-1]
    d["timing_dir"] = TD
    summary[m] = d

pd.DataFrame(val_rows).to_csv(f"{S}/validation_thresholds.csv", index=False)
df = pd.DataFrame(raw)
df.to_csv(f"{S}/timings_raw.csv", index=False)
dfn = df[~df["warmup"].astype(bool)]
agg = (dfn.groupby(["model", "condition", "N", "engine", "variant"])
       .agg(n_repeats=("wall_s", "size"), median_wall_s=("wall_s", "median"), min_wall_s=("wall_s", "min"),
            max_wall_s=("wall_s", "max"), median_cn_solver_s=("cn_solver_s", "median"),
            n_fibers_fired=("n_fibers_fired", "last")).reset_index())
agg.to_csv(f"{S}/benchmark_field_all.csv", index=False)


def med(m, N, eng, var, col="median_wall_s"):
    x = agg[(agg.model == m) & (agg.N == N) & (agg.engine == eng) & (agg.variant == var)]
    return float(x[col].iloc[0]) if len(x) else np.nan


head = []
for m in ["Sundt", "Rattay"]:
    for N in [1000, 10000, 100000]:
        o = OLD[(OLD.model == m) & (OLD.N == N)].iloc[0]
        r = dict(model=m, N=N, gpu=summary[m]["gpu"],
                 jaxon_field_percall_s=med(m, N, "jaxon_gpu", "field|percall_host"),
                 jaxon_field_device_s=med(m, N, "jaxon_gpu", "field|device"),
                 cn_field_psolve_s=med(m, N, "cn_gpu", "field|spikes_only|cell_permute=1"),
                 cn_field_psolve_permute2_s=med(m, N, "cn_gpu", "field|spikes_only|cell_permute=2"),
                 cn_field_solver_s=med(m, N, "cn_gpu", "field|spikes_only|cell_permute=1", "median_cn_solver_s"),
                 cn_field_psolve_recordV_s=med(m, N, "cn_gpu", "field|record_vmid|cell_permute=1"),
                 neuron_cpu_af_1thread_s=med(m, N, "neuron_af", "field|record_vmid"),
                 neuron_cpu_xc_1thread_s=med(m, N, "neuron_xc", "field|record_vmid"),
                 n_fired_jaxon=int(agg[(agg.model == m) & (agg.N == N) & (agg.engine == "jaxon_gpu") & (agg.variant == "field|device")]["n_fibers_fired"].iloc[0]),
                 n_fired_cn=int(agg[(agg.model == m) & (agg.N == N) & (agg.engine == "cn_gpu") & (agg.variant == "field|spikes_only|cell_permute=1")]["n_fibers_fired"].iloc[0]),
                 old_intra_jaxon_s=float(o["jaxon_gpu_median_s"]), old_intra_cn_psolve_s=float(o["coreneuron_gpu_psolve_median_s"]),
                 old_intra_cn_solver_s=float(o["coreneuron_gpu_solver_only_median_s"]))
        r["speedup_jaxon_vs_cn_psolve"] = r["cn_field_psolve_s"] / r["jaxon_field_percall_s"]
        r["speedup_jaxon_vs_cn_solver"] = r["cn_field_solver_s"] / r["jaxon_field_device_s"]
        if N == 1000:
            r["repro_intra_jaxon_s"] = med(m, N, "jaxon_gpu", "intra|peak_vmid")
            r["repro_intra_cn_psolve_s"] = med(m, N, "cn_gpu", "intra|spikes_only|cell_permute=1")
            r["repro_intra_cn_solver_s"] = med(m, N, "cn_gpu", "intra|spikes_only|cell_permute=1", "median_cn_solver_s")
        head.append(r)
pd.DataFrame(head).to_csv(f"{S}/benchmark_field_headline.csv", index=False)
json.dump(summary, open(f"{S}/summary.json", "w"), indent=1, default=float)
print("SUMMARY_DONE")
print(pd.DataFrame(head).to_string())
print(json.dumps({m: {k: summary[m][k] for k in ["thr_maxabs_reldiff", "trace_maxabs_dV_mV", "batch_N1000"]} for m in summary}, indent=1))
