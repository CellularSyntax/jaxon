"""Figure 3 (revision R1): cohort selectivity, portrait layout (180 mm wide).

a  dense vs centroid-sparse activation maps, swine + human example (2x2), each with its
   contact-amplitude grid; cuff ring shows all three contact rows        (R3.4, R2.2, R1.11)
b  dense vs sparse per nerve: median/IQR boxes + paired per-nerve lines, Holm-corrected
   Wilcoxon p (R2.9); total current defined in caption (R2.10)
c  SI_dense / SI_sparse / SI_transfer per sampling level, pooled over five draws (R1.6, R3.M2, R1.9)
d  left: convergence of the penalty with reference-population size (R1.7, R3.M1)
   right: fiber-diameter variability, single diameter vs CV 0.15 (R3.17)
Inputs: ce_data/outputs/duke_sweeps, ce_data/duke_Ves, ce_ms/*.csv, ce_conv/convergence.csv
"""
import json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.gridspec as gs
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from fig1_data_panels import *
import os
BASE = Path(os.environ["JAXON_BASE_DATA"])
SP = {"swine": "#D55E00", "human": "#0072B2"}
GREY = "#555555"

def letter(ax, s, title, dx=-0.18, dy=1.08):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, weight="bold", va="bottom")
    ax.text(dx + 0.07 if dx > -0.5 else dx + 0.12, dy, title, transform=ax.transAxes, fontsize=FS + 0.5, va="bottom")


def tidy(am, ag, dd, ec):
    """Fig-3 sizing of the Fig-1 helpers: drop per-panel notes (stated in the caption), compact amplitudes."""
    for t in list(am.texts):
        if t.get_text().startswith("cuff rings"): t.remove()
    draw_grid(ag, dd, ec)
    for t in list(ag.texts):
        tx = t.get_text()
        if tx.startswith("primary-phase"): t.remove()
        elif tx.startswith("net current"): t.set_text(tx.replace("net current", "net").replace("-0.00", "0.00").replace("+0.00", "0.00")); t.set_position((1.5, -0.8)); t.set_fontsize(FSS - 1)
        elif tx[:1] in "+-" and "." in tx: t.set_text(tx.replace("0.", ".", 1)); t.set_fontsize(FSS - 1.8)

def sparse_run(nerve, seed):
    D, nx, ec = load_run(BASE/"outputs/duke_sweeps", BASE/"duke_Ves", nerve, seed)
    S = json.load(open(f"{BASE}/outputs/duke_sweeps/{nerve}/sparse_sampling_seed_{seed:04d}.json"))
    c = [r for r in S["results"] if r["strategy"] == "centroid"][0]
    Ds = dict(D); Ds["rect"] = {"final_acts": c["transfer"]["final_acts"], "amps_mA": c["amps_mA"], "achievable_si": c["si_transfer"], "final_si": c["si_transfer"]}
    return D, Ds, nx, ec

def build(out, EX, M, PN, CV, FV):
    fig = plt.figure(figsize=(7.09, 9.6))
    outer = gs.GridSpec(4, 1, figure=fig, height_ratios=[2.25, 1.05, 1.05, 1.05], hspace=0.55,
                        left=0.075, right=0.985, top=0.965, bottom=0.045)
    # ---- a: maps ----
    ga = gs.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[0], wspace=0.05, hspace=0.12, height_ratios=[1.55, 1])
    for j, (sp, nv, sd) in enumerate(EX):
        D, Ds, nx, ec = sparse_run(nv, sd)
        for k, (dd, lab) in enumerate([(D, "dense-optimized"), (Ds, "centroid-optimized")]):
            col = 2 * j + k
            am = fig.add_subplot(ga[0, col]); draw_map(am, dd, nx, ec)
            am.set_title(f"{sp.capitalize()}\n{lab}", fontsize=FSS, color=SP[sp], weight="bold", pad=1, linespacing=1.0)
            tidy(am, ag := fig.add_subplot(ga[1, col]), dd, ec)
            if col == 0:
                letter(am, "a", "Dense versus centroid-sparse optimization, one swine and one human target", dx=-0.12, dy=1.12)
    fig.canvas.draw(); yb = min(a.get_position().y0 for a in fig.axes)
    lg = fig.add_axes([0.08, yb - 0.022, 0.9, 0.012]); lg.axis("off")
    h = [Line2D([], [], ls="none", marker="o", ms=4, color=c, label=l) for c, l in
         [(TGT_F, "target, fired"), (TGT_S, "target, silent"), (OFF_F, "off-target, fired"), (OFF_S, "off-target, silent")]]
    h += [Line2D([], [], ls="none", marker="o", ms=5, color=c, mec="#9E9E9E", label=l) for c, l in
          [(CATH, "cathodic"), (ANOD, "anodic"), (OFFC, "inactive")]]
    lg.legend(handles=h, ncol=7, loc="center", frameon=False, fontsize=FSS - 0.5, handletextpad=0.2, columnspacing=0.9)
    # ---- b: dense vs sparse per nerve ----
    gb = gs.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.55)
    mets = [("si", "selectivity index", None), ("on", "on-target fired (%)", None), ("off", "off-target fired (%)", None), ("cur", "total current (mA)", None)]
    raw = [(m, sp, wilcoxon(M[M.species == sp][m + "_d"], M[M.species == sp][m + "_s"]).pvalue) for m, _, _ in mets for sp in ("swine", "human")]
    adj = dict(zip([(m, sp) for m, sp, _ in raw], multipletests([p for *_, p in raw], method="holm")[1]))
    for i, (m, ylab, _) in enumerate(mets):
        ax = fig.add_subplot(gb[0, i])
        for j, sp in enumerate(("swine", "human")):
            g = M[M.species == sp]; x0 = 3 * j
            for k, sfx in enumerate(("_d", "_s")):
                bp = ax.boxplot([g[m + sfx]], positions=[x0 + k], widths=0.6, showfliers=False, patch_artist=True,
                                medianprops=dict(color="k", lw=1.1), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
                bp["boxes"][0].set(facecolor=mpl.colors.to_rgba(SP[sp], 0.35 if k == 0 else 0.08), edgecolor=SP[sp], lw=0.7, hatch=None if k == 0 else "////")
            for _, r in g.iterrows():
                ax.plot([x0, x0 + 1], [r[m + "_d"], r[m + "_s"]], color=SP[sp], lw=0.4, alpha=0.45, zorder=3)
            top = max(g[m + "_d"].max(), g[m + "_s"].max()); p = adj[(m, sp)]
            ax.plot([x0, x0, x0 + 1, x0 + 1], [top * 1.04, top * 1.07, top * 1.07, top * 1.04], color="k", lw=0.5)
            ax.text(x0 + 0.5, top * 1.08, f"p = {p:.3f}" if p >= 0.001 else "p < 0.001", ha="center", va="bottom", fontsize=FSS - 1)
        ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(["D", "S", "D", "S"], fontsize=FSS - 0.5)
        ax.set_ylabel(ylab); ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
        ax.text(0.5, -0.13, "swine", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FSS - 0.5, color=SP["swine"])
        ax.text(3.5, -0.13, "human", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FSS - 0.5, color=SP["human"])
        if i == 0: letter(ax, "b", "Dense (D) versus centroid-sparse (S) designs on the densely sampled population, per nerve", dx=-0.42, dy=1.12)
    # ---- c: SI dense / sparse / transfer per sampling level ----
    gc = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.18)
    levels = ["centroid", "1/fasc", "3/fasc", "10/fasc"]; names = ["centroid", "1 / fasc.", "3 / fasc.", "10 / fasc."]
    pool = PN.groupby(["species", "nerve", "label"])[["si_sparse", "si_transfer", "si_dense"]].mean().reset_index()
    for j, sp in enumerate(("swine", "human")):
        ax = fig.add_subplot(gc[0, j]); g = pool[pool.species == sp]
        dense = g.groupby("nerve").si_dense.first()
        q = np.percentile(dense, [25, 50, 75])
        ax.axhspan(q[0], q[2], color="#BBBBBB", alpha=0.35, lw=0); ax.axhline(q[1], color=GREY, ls="--", lw=0.9)
        for i, lb in enumerate(levels):
            for k, (col, mk, off, lab) in enumerate([("si_sparse", "s", -0.15, "SI$_\\mathrm{sparse}$ (reduced model's own estimate)"),
                                                     ("si_transfer", "o", 0.15, "SI$_\\mathrm{transfer}$ (delivered to dense population)")]):
                v = g[g.label == lb][col]; qq = np.percentile(v, [25, 50, 75])
                ax.errorbar(i + off, qq[1], yerr=[[qq[1] - qq[0]], [qq[2] - qq[1]]], fmt=mk, ms=4.2, color=SP[sp], mfc="white" if k == 0 else SP[sp],
                            mew=0.9, elinewidth=0.9, capsize=2, label=lab if i == 0 else None, zorder=4)
        ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.45, 1.02)
        ax.set_title(f"{sp.capitalize()} ($n$ = {g.nerve.nunique()} nerves)", fontsize=FS, color=SP[sp], pad=2)
        if j == 0:
            ax.set_ylabel("selectivity index"); letter(ax, "c", "Reduced-model estimate versus delivered selectivity (median, IQR; random levels pooled over 5 draws)", dx=-0.2, dy=1.1)
        if j == 0:
            hh, ll = ax.get_legend_handles_labels()
            hh.append(Line2D([], [], color=GREY, ls="--", lw=0.9)); ll.append("SI$_\\mathrm{dense}$ ceiling (median, IQR band)")
            ax.legend(hh, ll, loc="lower right", frameon=False, fontsize=FSS - 1, handlelength=1.4, borderaxespad=0.2)
        else:
            ax.set_yticklabels([])
    # ---- d: convergence + fiber variability ----
    gd = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[3], wspace=0.35)
    ax = fig.add_subplot(gd[0, 0])
    cv = pd.concat([CV[CV.design == "paper_design_rescored"], CV[CV.design == "paper"].assign(N=1000)])
    for (nv, sp), g in cv[cv.strategy == "centroid"].groupby(["nerve", "species"]):
        m = g.groupby("N").penalty.mean(); ax.plot(m.index, m.values, color=SP[sp], marker="o", ms=3, lw=1)
    ax.set_xscale("log"); ax.set_xticks([125, 250, 500, 1000]); ax.set_xticklabels(["125", "250", "500", "1000"]); ax.minorticks_off()
    ax.set_xlabel("reference population (fibers per nerve)"); ax.set_ylabel("centroid deployment penalty")
    ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.legend(handles=[Line2D([], [], color=SP[s], marker="o", ms=3, label=f"{s} (3 nerves)") for s in ("swine", "human")],
              frameon=False, loc="center right", fontsize=FSS - 0.5)
    letter(ax, "d", "Robustness: reference size (left) and fiber-diameter variability (right)", dx=-0.2, dy=1.1)
    ax = fig.add_subplot(gd[0, 1])
    for j, sp in enumerate(("swine", "human")):
        g = FV[FV.species == sp]; x0 = 3 * j
        for k, col in enumerate(("pen_0", "pen_15")):
            bp = ax.boxplot([g[col]], positions=[x0 + k], widths=0.6, showfliers=False, patch_artist=True,
                            medianprops=dict(color="k", lw=1.1), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
            bp["boxes"][0].set(facecolor=mpl.colors.to_rgba(SP[sp], 0.35 if k == 0 else 0.08), edgecolor=SP[sp], lw=0.7)
        for _, r in g.iterrows(): ax.plot([x0, x0 + 1], [r.pen_0, r.pen_15], color=SP[sp], lw=0.4, alpha=0.45)
        p = wilcoxon(g.pen_0, g.pen_15).pvalue; top = max(g.pen_0.max(), g.pen_15.max())
        ax.plot([x0, x0, x0 + 1, x0 + 1], [top + 0.02, top + 0.035, top + 0.035, top + 0.02], color="k", lw=0.5)
        ax.text(x0 + 0.5, top + 0.04, f"p = {p:.3f}", ha="center", va="bottom", fontsize=FSS - 1)
    ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(["single D", "CV 0.15", "single D", "CV 0.15"], fontsize=FSS - 0.5)
    ax.text(0.5, -0.25, "swine", transform=ax.get_xaxis_transform(), ha="center", fontsize=FSS - 0.5, color=SP["swine"])
    ax.text(3.5, -0.25, "human", transform=ax.get_xaxis_transform(), ha="center", fontsize=FSS - 0.5, color=SP["human"])
    ax.set_ylabel("centroid deployment penalty"); ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", bbox_inches="tight", dpi=300)
    return fig
