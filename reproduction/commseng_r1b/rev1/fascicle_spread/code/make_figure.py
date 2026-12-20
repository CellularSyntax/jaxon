# Figure for rev1/fascicle_spread (plotting only; all numbers computed on the cluster).
import json, numpy as np, pandas as pd, matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

R = "fs_res"
apply_figure_style(sizes=(8, 7, 6))
T = pd.read_csv(f"{R}/per_target.csv"); T = T[~T.degenerate.astype(bool)]
PN = pd.read_csv(f"{R}/per_nerve.csv"); FA = pd.read_csv(f"{R}/per_fascicle_spread.csv")
X = json.load(open(f"{R}/stats_extra.json")); F = json.load(open(f"{R}/focus_sub54_s0.json"))
RES = X["theta_resolution_rel"]
SPC = {"pig": "#3B6FB6", "human": "#D9822B"}; SPL = {"pig": "swine", "human": "human"}
C_WT, C_PT, C_WO, C_PO = "#5B2C83", "#B9A3D3", "#1F7A6D", "#9FD3C7"
GREY = "#8C8C8C"

fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.5, left=0.08, right=0.985, top=0.94, bottom=0.08)

# a: sub-54 t0 dense design thresholds by fascicle
ax = fig.add_subplot(gs[0, 0])
th = np.array(F["theta_dense"]); fa = np.array(F["fasc"]); tm = np.array(F["tmask"], bool)
fids = sorted(set(fa), key=lambda q: np.median(th[fa == q]))
rng = np.random.default_rng(0)
for k, q in enumerate(fids):
    m = fa == q; is_t = tm[m].any()
    ax.scatter(th[m], k + rng.uniform(-0.25, 0.25, m.sum()), s=3, lw=0, color=C_WT if is_t else GREY, alpha=0.8, zorder=3)
    ax.text(th[m].max() * 1.035, k, f"{m.sum()}", va="center", fontsize=6, color=C_WT if is_t else "0.35")
pl = X["focus_dense_plateau"]
ax.axvspan(pl["alpha_lo"], pl["alpha_hi"], color="#F2D7A6", zorder=1, lw=0)
ax.axvline(1.0, color="k", lw=0.8, zorder=2)
ax.text(1.0, len(fids) - 0.3, " design\n amplitude", fontsize=6, va="top")
ax.text(pl["alpha_lo"] * 0.985, -1.05, f"best scale\nSI {pl['si']:.2f}", fontsize=6, ha="right", va="top")
ax.set_xscale("log"); ax.set_xlim(0.68, 1.95)
ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.2, 1.5]); ax.set_xticklabels(["0.7", "0.8", "0.9", "1", "1.2", "1.5"])
ax.minorticks_off()
ax.set_yticks(range(len(fids))); ax.set_yticklabels([f"F{q}" for q in fids]); ax.set_ylim(-2.1, len(fids) - 0.2)
ax.set_xlabel("fibre threshold (× dense design)"); ax.set_ylabel("fascicle")
ax.set_title("7 threshold clusters = 7 fascicles", loc="left")
ax.legend(handles=[Line2D([], [], marker="o", lw=0, color=C_WT, ms=3, label="target"),
                   Line2D([], [], marker="o", lw=0, color=GREY, ms=3, label="off-target")],
          loc="lower right", frameon=False, fontsize=6, handletextpad=0.2, borderaxespad=0.1)
panel_letter(ax, "a")

# b: within-fascicle CV vs fascicle area
ax = fig.add_subplot(gs[0, 1])
for sp in ("pig", "human"):
    d = FA[FA.species == sp]
    ax.scatter(d.area_um2 / 1e6, np.maximum(d.cv_med, RES / 4) * 100, s=5, lw=0, alpha=0.55, color=SPC[sp], label=SPL[sp])
ax.axhline(RES * 100, color="k", lw=0.7, ls="--")
ax.text(0.0013, RES * 100 * 1.15, "threshold resolution", fontsize=6, va="bottom")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
ax.set_yticks([0.1, 1, 10]); ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel("fascicle area (mm²)"); ax.set_ylabel("within-fascicle threshold CV (%)")
ax.set_title("Spread grows with area, stays ~1 %", loc="left")
ax.legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.1, markerscale=1.5)
panel_letter(ax, "b")

# c: within vs between spread per design
ax = fig.add_subplot(gs[0, 2])
for sp in ("pig", "human"):
    d = T[T.species == sp]
    for dn, mk in (("dense", "o"), ("centroid", "^")):
        ax.scatter(d[f"sd_between_meds_{dn}"], d[f"sd_within_pooled_{dn}"], s=9, marker=mk, lw=0, alpha=0.7, color=SPC[sp])
lim = [0.004, 1.0]
ax.plot(lim, lim, color=GREY, lw=0.7); ax.text(0.012, 0.03, "within = between", fontsize=6, color="0.35", rotation=45)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"]); ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"])
ax.set_xlabel("between-fascicle SD (log₁₀ threshold)"); ax.set_ylabel("within-fascicle SD (log₁₀ threshold)")
ax.set_title("Fascicles explain 99.9 % of variance", loc="left")
ax.legend(handles=[Line2D([], [], marker="o", lw=0, color="0.4", ms=3, label="dense design"),
                   Line2D([], [], marker="^", lw=0, color="0.4", ms=3, label="centroid design")],
          frameon=False, fontsize=6, loc="upper left", handletextpad=0.1)
panel_letter(ax, "c")

# d: penalty decomposition per nerve (fascicle transitions)
ax = fig.add_subplot(gs[1, 0:2])
P = PN.copy(); P["sp_order"] = P.species.map({"pig": 0, "human": 1})
P = P.sort_values(["sp_order", "pen_cen_dc"]).reset_index(drop=True)
x = np.arange(len(P)) + np.where(P.species == "human", 1.0, 0.0)
comps = [("comp_whole_tgt", C_WT, "whole target fascicle lost"), ("comp_partial_tgt", C_PT, "target fascicle partly lost"),
         ("comp_whole_off", C_WO, "whole off-target fascicle"), ("comp_partial_off", C_PO, "off-target fascicle partly")]
pos = np.zeros(len(P)); neg = np.zeros(len(P))
for k, col, lab in comps:
    v = P[k].values
    ax.bar(x, np.where(v > 0, v, 0), bottom=pos, color=col, width=0.8, label=lab, lw=0); pos += np.where(v > 0, v, 0)
    ax.bar(x, np.where(v < 0, v, 0), bottom=neg, color=col, width=0.8, lw=0); neg += np.where(v < 0, v, 0)
ax.scatter(x, P.pen_cen_dc, s=10, color="k", zorder=4, label="penalty (net)")
ax.scatter(x, P.pen_star, s=12, facecolor="white", edgecolor="k", lw=0.7, zorder=4, label="penalty after best amplitude scale")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks([np.mean(x[P.species == "pig"]), np.mean(x[P.species == "human"])])
ax.set_xticklabels(["swine nerves (n = 18)", "human nerves (n = 11)"])
ax.set_ylabel("centroid penalty (SI)"); ax.set_xlim(-0.8, x.max() + 0.8)
ax.set_title("Human penalty is mostly whole target fascicles left unrecruited", loc="left")
ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=1.0)
ax.set_ylim(-0.06, 0.62)
panel_letter(ax, "d", dx=-0.08)

# e: margins of the nearest silent off-target fascicle
ax = fig.add_subplot(gs[1, 2])
band = np.median([X["knife_edge_band"][f"{s}_centroid_off"]["med_range_dex"] for s in ("pig", "human")])
ax.axvspan(0, band, color="#E6E6E6", lw=0); ax.axhspan(0, band, color="#E6E6E6", lw=0)
for sp in ("pig", "human"):
    d = PN[PN.species == sp]
    ax.scatter(d.near_silent_off_margin_dense, d.near_silent_off_margin_centroid, s=12, color=SPC[sp], lw=0, label=SPL[sp])
lm = [0, 0.32]
ax.plot(lm, lm, color=GREY, lw=0.7); ax.set_xlim(lm); ax.set_ylim(lm)
ax.text(band * 1.3, 0.295, "within-fascicle\nthreshold range", fontsize=6, color="0.35", va="top")
ax.set_xlabel("dense design margin (log₁₀)"); ax.set_ylabel("centroid design margin (log₁₀)")
ax.set_title("No knife edge off target", loc="left")
ax.legend(frameon=False, fontsize=6, loc="lower right", handletextpad=0.1)
panel_letter(ax, "e")

fig.savefig("fascicle_spread/fig_fascicle_spread.png", dpi=300)
fig.savefig("fascicle_spread/fig_fascicle_spread.pdf")
r = fig.canvas.get_renderer()
texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
ov = [(a.get_text()[:25], b.get_text()[:25]) for i, (a, ba) in enumerate(texts) for b, bb in texts[i + 1:] if ba.overlaps(bb)]
print("overlaps:", ov)
