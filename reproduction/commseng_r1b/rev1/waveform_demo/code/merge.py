#!/usr/bin/env python
"""Merge unit JSONs -> results/waveform_demo_units.csv (stdlib only)."""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import csv, glob, json, os
TD = (_ARCHIVE_ROOT + "/rev1/waveform_demo")
rows = []
for f in sorted(glob.glob(f"{TD}/results/units/*.json")):
    if f.endswith(".fatal"):
        continue
    d = json.load(open(f))
    if d.get("status") != "ok":
        continue
    b = d["best"]; ch = b["charge"]; rc = d["rect_charge"]
    rows.append(dict(unit=d["unit"], nerve=d["nerve"], seed=d["seed"], arm=d["arm"], dof=d["dof"],
                     K=d["K"], T=d["T"], iters=d["iters"], lr=d["lr"], n_fibers=d["checks"]["n_fibers"],
                     n_target=d["checks"]["n_target"], si_rect_paper=d["paper_rect"]["si"],
                     si_start=d["sanity"]["si_start"], si_best=b["si"], best_iter=b["iter"],
                     loss_start=d["sanity"]["loss_start"], loss_best=b["loss"],
                     ft_best=b.get("ft"), fnt_best=b.get("fnt"),
                     si_final=d.get("final", {}).get("si"), si_max_traj=d.get("max_si_traj", {}).get("si"),
                     q_pos_rect_uC=rc["q_pos_total_uC"], q_neg_rect_uC=rc["q_neg_total_uC"],
                     q_pos_best_uC=ch["q_pos_total_uC"], q_neg_best_uC=ch["q_neg_total_uC"],
                     q_net_max_abs_best_uC=ch["q_net_max_abs_uC"], peak_rect_mA=rc["peak_contact_mA"],
                     peak_best_mA=ch["peak_contact_mA"], peak_total_rect_mA=rc["peak_total_mA"],
                     peak_total_best_mA=ch["peak_total_mA"], energy_rect=rc["energy_mA2ms"],
                     energy_best=ch["energy_mA2ms"], s_per_step=d.get("s_per_step_median", d.get("s_per_step_incl_compile")),
                     t_forward_s=d["t_forward_median_s"], fd_passes_per_step=d["fd_forward_passes_per_step"],
                     fd_est_s_per_step=d["fd_est_s_per_step"], device=d["device"], host=d["host"],
                     unit_wall_s=d["unit_wall_s"], resumed=d.get("resumed_from_iter")))
out = f"{TD}/results/waveform_demo_units.csv"
with open(out + ".tmp", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
os.replace(out + ".tmp", out)
print("rows", len(rows))
