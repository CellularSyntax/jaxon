"""Analysis + figure for rev1 waveform_demo (run locally on fetched results)."""
import glob, json, os, re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

F = "wave_demo/fetched"
HOST_GPU = {"node_02": "A100-SXM4-80GB", "node_03": "B200", "node_15": "H100-80GB",
            "node_11": "A100-PCIe-40GB", "node_00": "A100-SXM4-40GB", "node_01": "A100-SXM4-40GB",
            "node_12": "A16-16GB"}
ARM_LABEL = {"wave_ls": "waveform, line search", "rect_ls": "12 amplitudes, line search",
             "wave_bal": "waveform, Adam", "rect_cont": "12 amplitudes, Adam",
             "wave_free": "waveform, Adam (library, unconstrained)"}
ARMS = list(ARM_LABEL)

rows = []
for f in sorted(glob.glob(f"{F}/units/*.json")):
    d = json.load(open(f))
    if d.get("status") != "ok":
        continue
    h = d["history"]; b = d["best"]; ch = b["charge"]; rc = d["rect_charge"]
    n_vg = h.get("n_vg", len(h["loss"]))
    rows.append(dict(
        unit=d["unit"], nerve=d["nerve"], target_seed=d["seed"], arm=d["arm"], arm_label=ARM_LABEL[d["arm"]],
        dof=d["dof"], K=d["K"], T=d["T"], n_fibers=d["checks"]["n_fibers"], n_target=d["checks"]["n_target"],
        gpu=HOST_GPU.get(d["host"], d["host"]), host=d["host"], fibre_chunk=d.get("chunk"),
        optimizer=("projected normalised GD + backtracking" if d["arm"].endswith("_ls") else "Adam (clip-by-norm 1)"),
        lr_mA=d.get("lr"), lr_rel=(d.get("lr_rel_rect") if d["arm"] == "rect_cont" else d.get("lr_rel_wave")) if not d["arm"].endswith("_ls") else None,
        iters_budget=(d.get("ls", {}).get("iters") if d["arm"].endswith("_ls") else d["iters"]),
        n_evals=len(h["loss"]), n_grad_evals=n_vg, n_fwd_evals=h.get("n_fwd"),
        resumed_from_iter=d.get("resumed_from_iter"),
        si_rect_paper=d["paper_rect"]["si"], si_start=d["sanity"]["si_start"],
        si_best=b["si"], delta_si=b["si"] - d["sanity"]["si_start"], best_iter=b["iter"],
        loss_start=d["sanity"]["loss_start"], loss_best=b["loss"],
        loss_change_pct=100 * (b["loss"] / d["sanity"]["loss_start"] - 1),
        loss_last=h["loss"][-1], si_max_on_trajectory=float(max(h["si"])),
        frac_target_fired_best=b.get("ft"), frac_offtarget_fired_best=b.get("fnt"),
        q_cath_rect_uC=rc["q_pos_total_uC"], q_anod_rect_uC=rc["q_neg_total_uC"],
        q_pos_best_uC=ch["q_pos_total_uC"], q_neg_best_uC=ch["q_neg_total_uC"],
        q_abs_rect_uC=rc["q_abs_total_uC"], q_abs_best_uC=ch["q_abs_total_uC"],
        q_net_max_abs_rect_uC=rc["q_net_max_abs_uC"], q_net_max_abs_best_uC=ch["q_net_max_abs_uC"],
        peak_contact_rect_mA=rc["peak_contact_mA"], peak_contact_best_mA=ch["peak_contact_mA"],
        peak_sum_rect_mA=rc["peak_total_mA"], peak_sum_best_mA=ch["peak_total_mA"],
        s_per_grad_step=d.get("s_per_step_median") or d.get("s_per_step_incl_compile"),
        t_forward_s=d["t_forward_median_s"], fd_forwards_per_step=d["K"] * d["T"] + 1 if d["arm"] != "rect_cont" and d["arm"] != "rect_ls" else d["K"] + 1,
        unit_wall_s=d["unit_wall_s"]))
df = pd.DataFrame(rows)
df["fd_est_s_per_step_unpacked"] = df["fd_forwards_per_step"] * df["t_forward_s"]
df["target"] = df["nerve"].str.replace("human_", "") + " t" + df["target_seed"].astype(str)
df = df.sort_values(["arm", "nerve", "target_seed"]).reset_index(drop=True)
os.makedirs("wave_demo/out", exist_ok=True)
df.to_csv("wave_demo/out/waveform_demo_units.csv", index=False)

# ---- benchmark logs (per GPU) ----
bench = []
for f in glob.glob(f"{F}/bench/bench_*.log"):
    gpu = re.sub(r"bench_NVIDIA_(.*)\.\d+.*", r"\1", os.path.basename(f))
    txt = open(f).read()
    if "ModuleNotFoundError" in txt and "[bench" not in txt:
        continue
    rec = dict(gpu=gpu)
    for ln in txt.splitlines():
        if not ln.startswith("[bench"):
            continue
        body = ln.split("] ", 1)[1]
        m = re.search(r"'tile': (\d+), 'n_sims': (\d+).*?'fwd_s': \[([\d.]+)", body)
        if m:
            rec[f"fwd_tile{m.group(1)}_s"] = float(m.group(3))
            rec[f"s_per_1000_tile{m.group(1)}"] = float(m.group(3)) / int(m.group(1))
        elif "'loss_fast'" in body:
            rec["fwd_inscan_s"] = float(re.search(r"'fwd_s': \[([\d.]+)", body).group(1))
            rec["loss_abs_diff_inscan_vs_lib"] = float(re.search(r"'abs_diff': ([\d.e-]+)", body).group(1))
        elif "'max_abs_diff'" in body:
            rec["grad_lib_s"] = float(re.search(r"'grad_s': \[([\d.]+)", body).group(1))
            rec["grad_rel_diff_inscan_vs_lib"] = float(re.search(r"'rel': ([\d.e-]+)", body).group(1))
        elif "'grad_s'" in body:
            rec["grad_inscan_s"] = float(re.search(r"'grad_s': \[([\d.]+)", body).group(1))
    bench.append(rec)
bench = pd.DataFrame(bench)
KT1 = 12 * 1200 + 1
if len(bench):
    bench["best_s_per_1000_packed"] = bench[[c for c in bench.columns if c.startswith("s_per_1000_tile")]].min(axis=1)
    bench["fd_est_h_unpacked"] = KT1 * bench["fwd_tile1_s"] / 3600
    bench["fd_est_h_packed_best"] = KT1 * bench["best_s_per_1000_packed"] / 3600
    bench["grad_s"] = bench["grad_lib_s"].fillna(bench["grad_inscan_s"])
    bench["ratio_fd_unpacked_over_grad"] = KT1 * bench["fwd_tile1_s"] / bench["grad_s"]
    bench["ratio_fd_packed_over_grad"] = KT1 * bench["best_s_per_1000_packed"] / bench["grad_s"]
    bench.to_csv("wave_demo/out/waveform_demo_timing_bench.csv", index=False)
print(df[["unit", "gpu", "si_start", "si_best", "delta_si", "loss_change_pct", "n_grad_evals"]].to_string())
print(bench.to_string())
