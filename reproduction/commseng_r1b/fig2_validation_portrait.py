"""Figure 2 (revision R1): jaxon validation and throughput, portrait layout.

Full page width (180 mm), true-size fonts. Rows:
  a  AP + gating per model; jaxon solid, NEURON open markers (R2.3)
  b  strength-duration curves, diameter colour bars (R3.11)
  c  threshold parity (log-log) + per-model |err| with 1 % acceptance line (R2.4, R3.12)
  d  conduction velocity (A- and C-fibers)
  e  wall time and speedup vs single-process PyFibers (compile excluded, R2.7)
Per-waveform / per-diameter error breakdown -> Supplementary figure (R1.11).
Inputs: outputs/{mrg,sundt,sweeney,rattay}_validation/*.json, outputs/scaling/data_scaling.json
"""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gs
from matplotlib.lines import Line2D

import os
DATA = Path(os.environ["JAXON_BASE_DATA"]) / "outputs"
MODELS = ["MRG", "Sundt", "Sweeney", "Rattay"]
COL = {"MRG": "#0072B2", "Sundt": "#D55E00", "Sweeney": "#009E73", "Rattay": "#CC79A7"}
GATE = {"m": "#E41A1C", "h": "#4DAF4A", "mp": "#984EA3", "s": "#FF7F00", "n": "#377EB8", "l": "#A65628"}
GREY, LGREY, ACC = "#3B3B3B", "#AAAAAA", "#C0392B"
FS, FSS = 7.5, 6.5
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FSS,
    "ytick.labelsize": FSS, "legend.fontsize": FSS, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})

def load(model, kind):
    return json.load(open(DATA / f"{model.lower()}_validation" / f"data_{model.lower()}_{kind}.json"))

def letter(ax, s, title, dx=-0.30, dy=1.10):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, weight="bold", va="bottom", ha="left")
    ax.text(dx + 0.12, dy, title, transform=ax.transAxes, fontsize=FS + 0.5, va="bottom", ha="left")

def infer_pw(model, trace, sd):
    thr, diam = abs(float(trace["threshold_extra_mA"])), float(trace["diameter"])
    k = next(k for k in sd if abs(float(k) - diam) < 0.1)
    best = min(((abs(abs(v["jax"]) - thr), float(pw)) for p in sd[k].values() for pw, v in p.items()
                if isinstance(v, dict) and "jax" in v))
    return best[1]

def rows_all():
    out = []
    for m in MODELS:
        for dk, byp in load(m, "sd").items():
            for p, bpw in byp.items():
                for pw, v in bpw.items():
                    if isinstance(v, dict) and "jax" in v and np.isfinite(v["jax"]) and np.isfinite(v["pyfibers"]) and v["pyfibers"] != 0:
                        out.append(dict(model=m, diam=float(dk), pulse=p, pw=float(pw),
                                        jax=abs(v["jax"]), nrn=abs(v["pyfibers"]), err=abs(v["err_pct"])))
    return out

def build(out_stem):
    fig = plt.figure(figsize=(7.09, 9.3))
    outer = gs.GridSpec(4, 1, figure=fig, height_ratios=[1.55, 1.05, 1.25, 1.1], hspace=0.62,
                        left=0.085, right=0.985, top=0.955, bottom=0.05)
    # ---- a: traces ----
    ga = gs.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[0], hspace=0.12, wspace=0.18, height_ratios=[1, 0.8])
    T0, TMAX = 1.0, 8.0
    for i, m in enumerate(MODELS):
        d, sd = load(m, "traces"), load(m, "sd")
        av, ag = fig.add_subplot(ga[0, i]), fig.add_subplot(ga[1, i])
        tj, vj = np.asarray(d["t_extra_jax"]), np.asarray(d["vm_extra_jax"])
        tn, vn = np.asarray(d["t_extra_nrn"]), np.asarray(d["vm_extra_nrn"])
        mj, mn = tj <= TMAX, tn <= TMAX
        stride = max(1, int(mn.sum() / 40))
        av.plot(tj[mj], vj[mj], color=COL[m], lw=1.2, zorder=3)
        av.plot(tn[mn][::stride], vn[mn][::stride], ls="none", marker="o", ms=2.4, mfc="white", mec=GREY, mew=0.5, zorder=4)
        pw = infer_pw(m, d, sd); rest, top = vj[mj][0], vj[mj].max(); hgt = top - rest
        ts = np.linspace(0, TMAX, 4000); st = np.full_like(ts, rest); st[(ts >= T0) & (ts < T0 + pw)] -= 0.12 * hgt
        av.plot(ts, st, color="k", lw=0.8, zorder=5)
        av.set_ylim(rest - 0.2 * hgt, top + 0.06 * hgt); av.set_xlim(0, TMAX); av.set_xticklabels([])
        av.set_title(m, color=COL[m], fontsize=FS, weight="bold", pad=2); av.text(0.98, 0.95, f"{d['diameter']:g} µm\n{pw:g} ms pulse", transform=av.transAxes, ha="right", va="top", fontsize=FSS - 0.5, color=GREY)
        for g, y in d["gates_extra_jax"].items():
            y = np.asarray(y); ag.plot(tj[mj], y[mj], color=GATE[g], lw=1.0, label=g)
            if g in d["gates_extra_nrn"]:
                yn = np.asarray(d["gates_extra_nrn"][g]); ag.plot(tn[mn][::stride], yn[mn][::stride], ls="none", marker="o", ms=2.0, mfc="white", mec=GATE[g], mew=0.5)
        ag.set_xlim(0, TMAX); ag.set_ylim(-0.03, 1.03); ag.set_xlabel("time (ms)")
        ag.legend(frameon=False, loc=("lower right" if m == "Sundt" else "upper right"), bbox_to_anchor=((1.0, 0.08) if m == "Sundt" else (1.0, 1.0)),
                  ncol=2, handlelength=0.9, columnspacing=0.5, labelspacing=0.15, fontsize=FSS - 0.5)
        if i == 0:
            av.set_ylabel("$V_m$ (mV)"); ag.set_ylabel("gating variable")
            letter(av, "a", "Membrane potential and gating, suprathreshold extracellular pulse", dx=-0.36, dy=1.16)
        else:
            av.set_yticklabels([]); ag.set_yticklabels([])
    fig.legend(handles=[Line2D([], [], color=GREY, lw=1.2, label="jaxon"),
                        Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=GREY, label="NEURON (PyFibers)"),
                        Line2D([], [], color="k", lw=0.8, label="stimulus (schematic)")],
               loc="upper right", bbox_to_anchor=(0.995, 1.0), ncol=3, frameon=False, fontsize=FSS)
    # ---- b: strength-duration ----
    gb = gs.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.42)
    for i, m in enumerate(MODELS):
        ax = fig.add_subplot(gb[0, i]); sd = load(m, "sd")
        diams = sorted(float(k) for k in sd)
        lo, hi = (5.0, 16.0) if m in ("MRG", "Sweeney") else (0.2, 1.6)
        norm = mpl.colors.Normalize(lo, hi); cmap = mpl.cm.viridis
        for D in diams:
            k = next(k for k in sd if abs(float(k) - D) < 1e-6); p = "mono_c" if "mono_c" in sd[k] else next(iter(sd[k]))
            pws = sorted(float(x) for x in sd[k][p]); g = lambda pw, f: abs(sd[k][p][next(x for x in sd[k][p] if abs(float(x) - pw) < 1e-9)][f])
            c = cmap(norm(D))
            ax.plot(pws, [g(x, "jax") for x in pws], color=c, lw=1.0, marker="o", ms=2.2)
            ax.plot(pws, [g(x, "pyfibers") for x in pws], ls="none", marker="x", ms=3.2, mew=0.6, color="k", alpha=0.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("pulse width (ms)")
        ax.set_title(m, color=COL[m], fontsize=FS, weight="semibold", pad=3)
        if len(diams) > 1:
            cax = ax.inset_axes([0.62, 0.80, 0.34, 0.05]); cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal")
            cb.set_ticks([lo, hi]); cb.ax.tick_params(labelsize=FSS - 1, length=1.5, pad=1); cb.set_label("diameter (µm)", fontsize=FSS - 1, labelpad=1)
        else:
            ax.text(0.96, 0.62, f"D = {diams[0]:g} µm", transform=ax.transAxes, ha="right", fontsize=FSS - 0.5)
            ax.legend(handles=[Line2D([], [], color=GREY, marker="o", ms=2.5, lw=1, label="jaxon"),
                               Line2D([], [], ls="none", marker="x", ms=3.5, color="k", label="NEURON")],
                      loc="upper right", frameon=False, fontsize=FSS - 0.5, handlelength=1.4)
        if i == 0:
            ax.set_ylabel("threshold (mA)"); letter(ax, "b", "Strength–duration curves (monophasic cathodic)", dx=-0.36)
    # ---- c: thresholds ----
    rows = rows_all()
    gc = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.32, width_ratios=[1, 1.15])
    ax = fig.add_subplot(gc[0, 0])
    for m in MODELS:
        x = [r["nrn"] for r in rows if r["model"] == m]; y = [r["jax"] for r in rows if r["model"] == m]
        ax.scatter(x, y, s=7, alpha=0.6, color=COL[m], edgecolors="none", label=m)
    xa = np.array([r["nrn"] for r in rows]); ya = np.array([r["jax"] for r in rows])
    lo, hi = xa.min() * 0.6, xa.max() * 1.6; ax.plot([lo, hi], [lo, hi], color=GREY, ls="--", lw=0.7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    r2 = 1 - np.sum((ya - xa) ** 2) / np.sum((ya - ya.mean()) ** 2); med = np.median([r["err"] for r in rows])
    ax.text(0.04, 0.96, f"$n$ = {len(rows)}\n$R^2$ = {r2:.5f}\nmedian |err| = {med:.2f} %", transform=ax.transAxes, va="top", fontsize=FSS)
    ax.legend(frameon=False, loc="lower right", markerscale=1.6, handletextpad=0.2, fontsize=FSS)
    ax.set_xlabel("NEURON threshold (mA)"); ax.set_ylabel("jaxon threshold (mA)")
    letter(ax, "c", "Activation thresholds, all 943 configurations", dx=-0.32, dy=1.06)
    ax2 = fig.add_subplot(gc[0, 1]); rng = np.random.default_rng(0)
    for i, m in enumerate(MODELS):
        e = np.array([max(r["err"], 1e-4) for r in rows if r["model"] == m])
        bp = ax2.boxplot([e], positions=[i], widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color="k", lw=1.2), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        bp["boxes"][0].set(facecolor=mpl.colors.to_rgba(COL[m], 0.25), edgecolor=COL[m], lw=0.7)
        ax2.scatter(i + rng.uniform(-0.17, 0.17, e.size), e, s=3, color=COL[m], alpha=0.5, edgecolors="none", zorder=3)
        tl = getattr(ax2, "_tl", []); tl.append(f"{m}\nn = {e.size}\n{100*np.mean(e <= 1):.1f} % ≤ 1 %"); ax2._tl = tl
    ax2.axhline(1.0, color=ACC, ls=":", lw=1.1); ax2.text(3.45, 1.08, "1 % acceptance", color=ACC, ha="right", va="bottom", fontsize=FSS)
    ax2.set_yscale("log"); ax2.set_ylim(2e-4, 5); ax2.set_xticks(range(4)); ax2.set_xticklabels(ax2._tl, fontsize=FSS - 0.5); ax2.set_ylabel("|threshold error| (%)")
    # ---- d / e ----
    gd = gs.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[3], wspace=0.5)
    for j, (ms, t) in enumerate([(["MRG", "Sweeney"], "A-fibers"), (["Sundt", "Rattay"], "C-fibers")]):
        ax = fig.add_subplot(gd[0, j])
        for m in ms:
            cv = load(m, "cv"); ds = sorted(float(k) for k in cv); kk = lambda D: next(k for k in cv if abs(float(k) - D) < 1e-6)
            ax.plot(ds, [cv[kk(D)]["jax"] for D in ds], color=COL[m], marker="o", ms=3, label=m)
            ax.plot(ds, [cv[kk(D)]["pyfibers"] for D in ds], ls="none", marker="x", ms=4, mew=0.6, color="k", alpha=0.7)
        ax.set_xlabel("fiber diameter (µm)"); ax.set_ylim(bottom=0); ax.legend(frameon=False, loc="lower right", fontsize=FSS)
        ax.set_title(t, fontsize=FS, pad=3)
        if j == 0: ax.set_ylabel("conduction velocity (m/s)"); letter(ax, "d", "Conduction velocity", dx=-0.42, dy=1.13)
    sc = json.load(open(DATA / "scaling" / "data_scaling.json"))
    at, asp = fig.add_subplot(gd[0, 2]), fig.add_subplot(gd[0, 3])
    for e in sc["models"]:
        m = e["model"]
        if m not in MODELS: continue
        N = np.array([int(n) for n in e["N"]]); py = np.array([e["pyfibers"][str(n)] for n in N]); jx = np.array([e["jaxley_gpu"]["run"][str(n)] for n in N])
        at.plot(N, jx, color=COL[m], marker="o", ms=2.6); at.plot(N, py, color=COL[m], ls="--", marker="x", ms=3, alpha=0.6)
        asp.plot(N, py / jx, color=COL[m], marker="o", ms=2.6, label=m)
    for a in (at, asp): a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("fibers, N"); a.set_xticks([1, 1e1, 1e2, 1e3, 1e4, 1e5])
    at.set_ylabel("wall time (s)"); asp.set_ylabel("speedup vs PyFibers"); asp.axhline(1, color=GREY, ls=":", lw=0.6)
    at.legend(handles=[Line2D([], [], color=GREY, marker="o", ms=2.6, label="jaxon, A100"), Line2D([], [], color=GREY, ls="--", marker="x", ms=3, alpha=0.6, label="PyFibers, 1 process")],
              frameon=False, loc="upper left", fontsize=FSS - 0.5, handlelength=1.6, borderaxespad=0.1)
    asp.legend(frameon=False, loc="upper left", fontsize=FSS - 0.5, ncol=1, handlelength=1.0, labelspacing=0.2, borderaxespad=0.1)
    letter(at, "e", "Throughput (compile time excluded)", dx=-0.42, dy=1.13)
    fig.savefig(f"{out_stem}.pdf"); fig.savefig(f"{out_stem}.png", dpi=300)
    return fig

def build_supp(out_stem):
    """Per-waveform and per-diameter-class threshold error (moved from Fig 2c, R1.11)."""
    rows = rows_all()
    lab = {"bi_ac": "biphasic\nanodic-first", "bi_ca": "biphasic\ncathodic-first", "exp": "exponential", "gaussian": "Gaussian",
           "mono_a": "mono.\nanodic", "mono_c": "mono.\ncathodic", "sawtooth": "sawtooth", "sine": "sinusoidal"}
    bins = [("<1.5", lambda d: d < 1.5), ("1.5–5", lambda d: 1.5 <= d < 5), ("5–8", lambda d: 5 <= d < 8), ("8–12", lambda d: 8 <= d < 12), ("12–16", lambda d: d >= 12)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.09, 2.6), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.25))
    rng = np.random.default_rng(1)
    for ax, groups in [(a1, [(lab[p], [r for r in rows if r["pulse"] == p]) for p in lab]), (a2, [(b + " µm", [r for r in rows if f(r["diam"])]) for b, f in bins])]:
        for i, (name, rr) in enumerate(groups):
            e = np.array([max(r["err"], 1e-4) for r in rr])
            ax.boxplot([e], positions=[i], widths=0.5, showfliers=False, medianprops=dict(color="k", lw=1.1), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
            ax.scatter(i + rng.uniform(-0.18, 0.18, e.size), e, s=2.5, c=[COL[r["model"]] for r in rr], alpha=0.5, edgecolors="none", zorder=3)
            ax.text(i, 1.3e-4, f"n={e.size}", ha="center", fontsize=FSS - 1)
        ax.axhline(1, color=ACC, ls=":", lw=1.1); ax.set_yscale("log"); ax.set_ylim(1e-4, 5)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0].replace("\n", " ") for g in groups], fontsize=FSS - 0.5, rotation=35, ha="right", rotation_mode="anchor")
    a1.set_ylabel("|threshold error| (%)"); a1.set_title("by stimulus waveform", loc="left", fontsize=FS); a2.set_title("by fiber-diameter class", loc="left", fontsize=FS)
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3, color=COL[m], label=m) for m in MODELS] + [Line2D([], [], color=ACC, ls=":", lw=1.1, label="1 % acceptance")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=FSS)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight"); fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    return fig
