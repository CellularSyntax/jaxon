"""Figure 1 data panels (revision R1), rendered as separate files for compositing.

d1  activation map: one cohort optimization (cross-section, fibers coloured by target/fired),
    cuff ring drawn with ALL THREE contact rows as concentric arcs (fixes R3.4 mismatch)
d2  contact-amplitude grid for the same run (signed amplitude of the primary phase, mA)
d3  stimulus waveform, unit amplitude, high resolution (R3.4)
d4  speedup vs single-process PyFibers (same data as Fig 2e)
b1/b2  extracellular potential and activating function along two fibers (R3.2), from paths_Ve.npz
Inputs: outputs/duke_sweeps_fixed/<nerve>/data_seed_<s>.json, duke_Ves/<nerve>/{nerve_xsec,electrode_config}.json
"""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Wedge, Circle
from matplotlib.lines import Line2D

FS, FSS = 7.5, 6.5
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FSS, "ytick.labelsize": FSS, "legend.fontsize": FSS,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
TGT_F, TGT_S, OFF_F, OFF_S = "#1A7340", "#C8E6C9", "#C0392B", "#E0E0E0"
CATH, ANOD, OFFC = "#0E7C7B", "#D97706", "#F2F2F2"
COMPASS = {0: "E", 90: "N", 180: "W", 270: "S"}
ROWLAB = {-1.35: "−z", 0.0: "0", 1.35: "+z"}

def load_run(root, ves, nerve, seed):
    D = json.load(open(Path(root) / nerve / f"data_seed_{seed:04d}.json"))
    nx = json.load(open(Path(ves) / nerve / "nerve_xsec.json"))
    ec = json.load(open(Path(ves) / nerve / "electrode_config.json"))
    return D, nx, ec

def amp_colour(a, vmax):
    if abs(a) < 1e-6: return OFFC
    base = CATH if a < 0 else ANOD
    t = 0.35 + 0.65 * min(abs(a) / vmax, 1.0)
    return mpl.colors.to_hex(np.array(mpl.colors.to_rgb("white")) * (1 - t) + np.array(mpl.colors.to_rgb(base)) * t)

def draw_map(ax, D, nx, ec, title=None):
    out = np.asarray(nx["nerve_outline_xy_um"], float)
    ax.add_patch(Polygon(out, closed=True, fc="#FFF8E1", ec="#555555", lw=0.6, zorder=1))
    tgt = set(D["cluster"]["target_ids"])
    for f in nx["fascicles"]:
        P = np.asarray(f["polygon_xy_um"], float)
        ax.add_patch(Polygon(P, closed=True, fc="#FAFAFA", ec=("k" if int(f["id"]) in tgt else "#9E9E9E"),
                             lw=(0.9 if int(f["id"]) in tgt else 0.4), zorder=2))
    n = D["nerve"]; x, y = np.asarray(n["fiber_x_um"]), np.asarray(n["fiber_y_um"])
    tm = np.asarray(n["target_mask"], bool); fired = np.asarray(D["rect"]["final_acts"]) > 0.5
    for m, c, z in [(~tm & ~fired, OFF_S, 3), (tm & ~fired, TGT_S, 4), (~tm & fired, OFF_F, 5), (tm & fired, TGT_F, 6)]:
        ax.scatter(x[m], y[m], s=1.6, c=c, edgecolors="none", zorder=z)
    # cuff: three concentric rows of arcs (inner = -z, middle = 0, outer = +z)
    amps = np.asarray(D["rect"]["amps_mA"], float); vmax = max(np.abs(amps).max(), 1e-6)
    R = ec["patches"][0]["R"] * 1e6; w = 55.0; gap = 12.0
    zs = sorted({round(p["z"] * 1e3, 2) for p in ec["patches"]})
    ax.add_patch(Circle((0, 0), R - 15, fc="#EAF4FB", ec="none", zorder=0))
    for k, p in enumerate(ec["patches"]):
        row = zs.index(round(p["z"] * 1e3, 2)); r_out = R + (row + 1) * w + row * gap
        ph, dph = np.degrees(p["phi"]), np.degrees(p["dphi"])
        ax.add_patch(Wedge((0, 0), r_out, ph - dph / 2, ph + dph / 2, width=w, fc=amp_colour(amps[k], vmax), ec="#9E9E9E", lw=0.3, zorder=7))
    rmax = R + 3 * w + 2 * gap
    for ph, lab in COMPASS.items():
        ax.text(*(rmax + 120) * np.array([np.cos(np.radians(ph)), np.sin(np.radians(ph))]), lab, ha="center", va="center", fontsize=FSS, weight="bold")
    ax.plot([-rmax, -rmax + 500], [-rmax - 60] * 2, color="k", lw=1.2); ax.text(-rmax + 250, -rmax - 110, "500 µm", ha="center", va="top", fontsize=FSS)
    ax.text(rmax + 220, -rmax - 110, "cuff rings, inner to outer:\n−z, 0, +z contact row", ha="right", va="top", fontsize=FSS - 1, color="#555555")
    si = float(D["rect"].get("achievable_si", D["rect"]["final_si"]))
    ax.text(rmax + 40, rmax + 40, f"SI = {si:.3f}", ha="right", va="top", fontsize=FSS)
    if title: ax.set_title(title, fontsize=FS, pad=2)
    ax.set_xlim(-rmax - 220, rmax + 220); ax.set_ylim(-rmax - 260, rmax + 220); ax.set_aspect("equal"); ax.axis("off")

def draw_grid(ax, D, ec):
    amps = np.asarray(D["rect"]["amps_mA"], float); vmax = max(np.abs(amps).max(), 1e-6)
    zs = sorted({round(p["z"] * 1e3, 2) for p in ec["patches"]}); cols = [0, 90, 180, 270]
    for k, p in enumerate(ec["patches"]):
        cx = cols.index(int(round(np.degrees(p["phi"])) % 360)); ry = 2 - zs.index(round(p["z"] * 1e3, 2))
        a = amps[k]; ax.add_patch(Circle((cx, ry), 0.38, fc=amp_colour(a, vmax), ec="#9E9E9E", lw=0.4))
        if abs(a) > 1e-6:
            ax.text(cx, ry, f"{a:+.2f}", ha="center", va="center", fontsize=FSS - 0.5, color="white" if abs(a) / vmax > 0.5 else "k", weight="bold")
    for i, ph in enumerate(cols): ax.text(i, 2.65, COMPASS[ph], ha="center", va="bottom", fontsize=FSS, weight="bold")
    for j, z in enumerate(zs[::-1]): ax.text(-0.7, j if False else 2 - zs.index(z), ROWLAB.get(z, f"{z:g}"), ha="right", va="center", fontsize=FSS)
    ax.text(1.5, -0.75, "primary-phase current (mA)\n− cathodic, + anodic", ha="center", va="top", fontsize=FSS - 0.5)
    ax.text(1.5, -1.45, f"net current {amps.sum():+.2f} mA", ha="center", va="top", fontsize=FSS - 0.5, color="#555555")
    ax.set_xlim(-1.1, 3.5); ax.set_ylim(-1.9, 3.0); ax.set_aspect("equal"); ax.axis("off")

def draw_waveform(ax, pw, ratio):
    t = [-0.3, 0, 0, pw, pw, pw * (1 + ratio), pw * (1 + ratio), pw * (1 + ratio) + 0.4]
    yv = [0, 0, 1, 1, -1 / ratio, -1 / ratio, 0, 0]
    ax.plot(t, yv, color="k", lw=1.2); ax.axhline(0, color="#AAAAAA", lw=0.5, zorder=0)
    ax.fill_between([0, pw], 0, 1, color="#BBBBBB", alpha=0.4, lw=0); ax.fill_between([pw, pw * (1 + ratio)], 0, -1 / ratio, color="#BBBBBB", alpha=0.4, lw=0)
    ax.text(pw / 2, 1.06, f"{pw:g} ms", ha="center", va="bottom", fontsize=FSS)
    ax.text(pw * (1 + ratio / 2), -1 / ratio - 0.08, f"{pw*ratio:g} ms at −1/{ratio:g}", ha="center", va="top", fontsize=FSS)
    ax.set_xlabel("time (ms)"); ax.set_ylabel("current / $I_k$"); ax.set_ylim(-0.55, 1.3); ax.set_yticks([-1 / ratio, 0, 1]); ax.set_yticklabels([f"−{1/ratio:g}", "0", "1"])
    ax.set_title("asymmetric charge-balanced pulse", fontsize=FS, pad=2)

def legend_fig(path):
    fig = plt.figure(figsize=(4.6, 0.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    h = [Line2D([], [], ls="none", marker="o", ms=4, color=c, label=l) for c, l in
         [(TGT_F, "target fiber, fired"), (TGT_S, "target fiber, silent"), (OFF_F, "off-target fiber, fired"), (OFF_S, "off-target fiber, silent")]]
    h += [Line2D([], [], ls="none", marker="o", ms=5, color=c, mec="#9E9E9E", label=l) for c, l in [(CATH, "cathodic contact"), (ANOD, "anodic contact"), (OFFC, "inactive contact")]]
    ax.legend(handles=h, ncol=4, frameon=False, loc="center", fontsize=FSS - 0.5, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=600); plt.close(fig)
