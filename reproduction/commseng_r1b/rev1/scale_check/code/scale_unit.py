"""rev1/scale_check: are the paper's deployment penalties biased because designs are not at their best
overall amplitude?  One call = one nerve, one phase.

  python scale_unit.py p1 <nerve>   dense + centroid designs (all target seeds).  Thresholds theta_i along each
                                    design ray are READ from rev1/double_cable/results/rescore/<nerve>_acts.npz
                                    (dc model, 4.5 ms window, 12-step log bisection on [5e-3, 30], <0.3 %).
  python scale_unit.py p2 <nerve>   random 1/3/10 per fascicle designs (paper rng 42).  Thresholds are COMPUTED
                                    here (dc model, full 6 ms hard-evaluation window, 11-step log bisection on
                                    [0.2, 5], rel. precision 0.16 %).

For every design: hard SI(s) on the dense population and on the design's OWN (sparse) population follows from
theta (fibre i active at scale s iff s > theta_i); best scales (theta-predicted) are found with and without the
paper's +-2 mA amplitude clip; then EVERY candidate scale {1, s*'s, 0.9, 1.1} is VERIFIED by a direct forward
simulation with the paper's 6 ms hard criterion (s = 1 must reproduce the stored per-fibre activations / SI).
Forward model: rev1/double_cable sc_model.batch_m_max_fd_pin with variant 'dc' (= the package double cable;
verified there against batch_integrate_m_max).  Nothing in the repo or other tracks is modified.
Writes $SCK_OUT/<phase>/<nerve>.json + <nerve>.npz.
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = _ARCHIVE_ROOT
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from experiments_v2.duke_loader import load_duke_sample, cluster_target_mask
from jaxfibers.stim.batch_solve import initial_states_batch, FiberStatics
from jaxfibers.optim.losses import activation_proxy_batch, selectivity_index
import sc_model as SC

SWEEP = Path(f"{ROOT}/outputs/duke_sweeps_fixed")
DC_RES = Path(f"{ROOT}/rev1/double_cable/results/rescore")
OUT = Path(os.environ.get("SCK_OUT", f"{ROOT}/rev1/scale_check/results"))
DT, T_STOP, DELAY, PW, ASYM = 0.005, 6.0, 1.0, 0.5, 4.0
CLIP = 2.0                                   # paper AMP_CLIP = (-2, +2) mA
S_LO, S_HI = 0.2, 5.0                        # scale search range (both phases)
N_ITER = int(os.environ.get("SCK_THETA_ITER", "11"))
GRID = (0.9, 1.1)
CH = int(os.environ.get("SCK_CHUNK", "24"))  # designs*scales per packed forward (x ~1000 fibres)


def pulse_mask():
    n = int(T_STOP / DT)
    t = (np.arange(n) + 1) * DT
    p = np.zeros(n)
    p[(t >= DELAY) & (t < DELAY + PW)] = 1.0
    p[(t >= DELAY + PW) & (t < DELAY + PW * (1 + ASYM))] = -1.0 / ASYM
    return p


def cat_fs(parts):
    return FiberStatics(*[jnp.concatenate([getattr(p, f) for p in parts], 0) for f in FiberStatics._fields])


def sparse_indices(duke, n_per_fascicle, rng_seed=42):
    """Index-only copy of selectivity_sweep_duke._sparse_subsample_duke (same rng consumption order)."""
    fasc_id, fasc_meta, nerve = duke["fasc_id"], duke["fasc_meta"], duke["nerve_geom"]
    fx, fy = nerve.fiber_x_um, nerve.fiber_y_um
    rng = np.random.default_rng(int(rng_seed))
    picked = []
    for fid in np.unique(fasc_id):
        idx_f = np.where(fasc_id == fid)[0]
        if len(idx_f) == 0:
            continue
        if n_per_fascicle == "centroid":
            meta = next((m for m in fasc_meta if m["id"] == fid), None)
            if meta is not None:
                cx, cy = float(meta["centroid_xy_um"][0]), float(meta["centroid_xy_um"][1])
            else:
                cx, cy = float(fx[idx_f].mean()), float(fy[idx_f].mean())
            picked.append(int(idx_f[int(np.argmin(np.hypot(fx[idx_f] - cx, fy[idx_f] - cy)))]))
        else:
            n = min(int(n_per_fascicle), len(idx_f))
            picked.extend(int(i) for i in rng.choice(idx_f, size=n, replace=False))
    return np.sort(np.array(picked, dtype=int))


def si_from_theta(theta, t, s):
    a = theta < s
    return float(a[t].mean() - a[~t].mean())


def best_scale(theta, t, s_lo, s_hi):
    """theta-predicted best scale on [s_lo, s_hi]; s = 1 kept if it is optimal, else the geometric midpoint of the
    optimal interval nearest (in log s) to 1."""
    b = np.unique(theta[np.isfinite(theta) & (theta > s_lo) & (theta < s_hi)])
    e = np.concatenate([[s_lo], b, [s_hi]])
    mid = np.sqrt(e[:-1] * e[1:])
    act = theta[None, :] < mid[:, None]
    si = act[:, t].mean(1) - act[:, ~t].mean(1)
    smax = si.max()
    opt = np.where(si >= smax - 1e-12)[0]
    si1 = si_from_theta(theta, t, 1.0)
    k1 = int(np.searchsorted(e, 1.0, side="left") - 1)       # interval with e[k] < 1 <= e[k+1]
    if 0 <= k1 < len(mid) and k1 in set(opt.tolist()) and s_lo <= 1.0 <= s_hi:
        return dict(s=1.0, si_pred=float(smax), si1_pred=si1, lo=float(e[k1]), hi=float(e[k1 + 1]),
                    n_opt=int(len(opt)), at_one=True)
    le = np.log(e)
    d = np.where(le[1:] < 0, -le[1:], np.where(le[:-1] > 0, le[:-1], 0.0))
    k = int(opt[np.argmin(d[opt])])
    return dict(s=float(mid[k]), si_pred=float(smax), si1_pred=si1, lo=float(e[k]), hi=float(e[k + 1]),
                n_opt=int(len(opt)), at_one=False)


def main(phase, nerve):
    t0 = time.time()
    (OUT / phase).mkdir(parents=True, exist_ok=True)
    duke = load_duke_sample(f"{ROOT}/duke_Ves/{nerve}", fiber_diam_um=5.7, n_nodes=21, verbose=False)
    geoms = duke["geoms"]; F = len(geoms)
    Ve_unit = jnp.asarray(duke["Ve_unit"], dtype=jnp.float64)
    node_idx = jnp.asarray(duke["node_indices"], dtype=jnp.int32)
    s0 = initial_states_batch(geoms)
    fs = SC.stack_statics(geoms, DT, "dc")
    pin = fs.is_node
    bias = jax.vmap(lambda f: SC.bias_nA(f, "dc"))(fs)
    pm = jnp.asarray(pulse_mask())
    idx = {"centroid": sparse_indices(duke, "centroid")}
    for k in (1, 3, 10):
        idx[f"random{k}"] = sparse_indices(duke, k)
    dcz = np.load(DC_RES / f"{nerve}_acts.npz") if phase == "p1" else None

    # ---- designs
    D = []
    for s in range(4):
        fd = SWEEP / nerve / f"data_seed_{s:04d}.json"
        if not fd.exists():
            continue
        d = json.load(open(fd)); sp = json.load(open(SWEEP / nerve / f"sparse_sampling_seed_{s:04d}.json"))
        assert list(sp["target_ids"]) == list(d["cluster"]["target_ids"])
        tmask = np.asarray(cluster_target_mask(duke["nerve_geom"], duke["fasc_id"], duke["fasc_meta"],
                                               d["cluster"]["target_ids"]), bool)
        base = dict(seed=s, n_target=int(tmask.sum()), target_frac=float(tmask.mean()),
                    degenerate=bool(tmask.mean() > 0.6), si_dense_paper=float(d["rect"]["achievable_si"]))
        if phase == "p1":
            D.append(dict(base, design="dense", amps=np.asarray(d["rect"]["amps_mA"], float), tmask=tmask,
                          own=np.arange(F), stored_acts=np.asarray(d["rect"]["final_acts"], float),
                          si_stored=float(d["rect"]["achievable_si"]), si_own_stored=float(d["rect"]["achievable_si"]),
                          theta=np.asarray(dcz[f"s{s}_dense_theta_dc"], float)))
        rnd = [r for r in sp["results"] if r["strategy"] == "random"]
        cands = ([("centroid", [r for r in sp["results"] if r["strategy"] == "centroid"][0])] if phase == "p1"
                 else [(f"random{r['n_per_fascicle']}", r) for r in rnd])
        for name, r in cands:
            if r.get("skipped") or r.get("amps_mA") is None:
                D.append(dict(base, design=name, skipped=True)); continue
            keep = idx[name]
            chk = dict(n_fibers_match=int(len(keep) == r["n_fibers"]),
                       n_target_match=int(int(tmask[keep].sum()) == r["n_target_fibers"]))
            sa = np.asarray(r["final_acts"], float); ta = np.asarray(r["transfer"]["final_acts"], float)
            chk["sparse_acts_vs_transfer_maxabs"] = float(np.max(np.abs(sa - ta[keep]))) if len(sa) == len(keep) else np.inf
            chk["sparse_si_recomputed_absdiff"] = abs(selectivity_index(sa, tmask[keep]) - float(r["si"])) if len(sa) == len(keep) else np.inf
            rec = dict(base, design=name, amps=np.asarray(r["amps_mA"], float), tmask=tmask, own=keep,
                       stored_acts=ta, si_stored=float(r["si_transfer"]), si_own_stored=float(r["si"]), idx_check=chk)
            if phase == "p1":
                rec["theta"] = np.asarray(dcz[f"s{s}_centroid_theta_dc"], float)
            D.append(rec)
    A = [x for x in D if not x.get("skipped")]
    for k, x in enumerate(A):
        x["_k"] = k
    nD = len(A)
    Vc = jnp.stack([jnp.einsum("k,kfn->fn", -jnp.asarray(x["amps"], dtype=jnp.float64), Ve_unit) for x in A])
    print(f"[{nerve} {phase}] {nD} designs, F={F}, load {time.time() - t0:.0f}s, devices {jax.devices()}", flush=True)

    def packed(n):
        return (cat_fs([fs] * n), tuple(jnp.tile(x, (n, 1)) for x in s0), jnp.tile(pin, (n, 1)),
                jnp.tile(bias, (n, 1)), jnp.tile(node_idx, (n, 1)))

    def acts(P, di, alpha):
        fsb, s0b, pb, bb, nidx = P
        vc = Vc[jnp.asarray(di)].reshape(len(di) * F, -1) * jnp.repeat(jnp.asarray(alpha, jnp.float64), F)[:, None]
        mm = SC.batch_m_max_fd_pin(fsb, s0b, vc, pm, pb, bb)
        return np.asarray(activation_proxy_batch(mm, nidx)).reshape(len(di), F)

    timing = {}
    # ---- thresholds (p2): log bisection on [S_LO, S_HI] with the full 6 ms window, all designs in one batch
    if phase == "p2":
        t1 = time.time()
        P = packed(nD); di = np.arange(nD)
        lo = np.full((nD, F), S_LO); hi = np.full((nD, F), S_HI)

        def run(alpha):
            out = np.zeros((nD, F), bool)
            # alpha per (design, fibre): run with per-fibre scaling
            fsb, s0b, pb, bb, nidx = P
            vc = Vc.reshape(nD * F, -1) * jnp.asarray(alpha.reshape(-1), jnp.float64)[:, None]
            mm = SC.batch_m_max_fd_pin(fsb, s0b, vc, pm, pb, bb)
            return np.asarray(activation_proxy_batch(mm, nidx)).reshape(nD, F) > 0.5
        f_hi = run(hi); f_lo = run(lo)
        for it in range(N_ITER):
            mid = np.sqrt(lo * hi); f = run(mid)
            hi = np.where(f, mid, hi); lo = np.where(f, lo, mid)
            print(f"[{nerve} p2] bisection {it + 1}/{N_ITER} {time.time() - t1:.0f}s", flush=True)
        th = np.sqrt(lo * hi)
        th = np.where(f_lo, S_LO, th); th = np.where(~f_hi, np.inf, th)
        for k, x in enumerate(A):
            x["theta"] = th[k]
        timing["theta_s"] = time.time() - t1
        del P

    # ---- theta-predicted best scales
    for x in A:
        th, t, own = x["theta"], x["tmask"], x["own"]
        s_clip = min(S_HI, CLIP / float(np.max(np.abs(x["amps"]))))
        x["s_clip"] = s_clip
        x["best"] = {"dense_clip": best_scale(th, t, S_LO, s_clip), "dense_unc": best_scale(th, t, S_LO, S_HI),
                     "own_clip": best_scale(th[own], t[own], S_LO, s_clip), "own_unc": best_scale(th[own], t[own], S_LO, S_HI)}
        sc = [1.0] + [b["s"] for b in x["best"].values()] + list(GRID)
        x["scales"] = sorted({round(v, 12) for v in sc})

    # ---- verification forwards (6 ms, hard), packed CH (design, scale) pairs per pass
    t1 = time.time()
    pairs = [(k, s) for k, x in enumerate(A) for s in x["scales"]]
    P = packed(CH)
    res_acts = {}
    for c0 in range(0, len(pairs), CH):
        chunk = pairs[c0:c0 + CH]
        pad = chunk + [chunk[-1]] * (CH - len(chunk))
        a = acts(P, [p[0] for p in pad], [p[1] for p in pad])
        for j, p in enumerate(chunk):
            res_acts[p] = a[j]
        print(f"[{nerve} {phase}] verify {min(c0 + CH, len(pairs))}/{len(pairs)} {time.time() - t1:.0f}s", flush=True)
    timing["verify_s"] = time.time() - t1

    # ---- assemble
    out = dict(nerve=nerve, phase=phase, species="human" if nerve.startswith("human") else "pig", n_fibers=F,
               devices=str(jax.devices()), clip_mA=CLIP, s_range=[S_LO, S_HI], grid=list(GRID),
               theta_source=("double_cable rescore npz (dc, 4.5 ms, 12-step bisection on [5e-3,30])" if phase == "p1"
                             else f"computed (dc, 6 ms, {N_ITER}-step bisection on [{S_LO},{S_HI}])"),
               sparse_sizes={k: int(len(v)) for k, v in idx.items()}, designs=[])
    npz = {}
    for k, x in enumerate(D):
        if x.get("skipped"):
            out["designs"].append({kk: vv for kk, vv in x.items() if kk in ("seed", "design", "n_target", "target_frac",
                                   "degenerate", "si_dense_paper", "skipped")}); continue
        kA = x["_k"]
        t, own = x["tmask"], x["own"]
        a1 = res_acts[(kA, 1.0)]
        rec = {kk: x[kk] for kk in ("seed", "design", "n_target", "target_frac", "degenerate", "si_dense_paper",
                                    "si_stored", "si_own_stored", "s_clip")}
        rec["amps_mA"] = x["amps"].tolist(); rec["n_own"] = int(len(own)); rec["n_own_target"] = int(t[own].sum())
        rec["idx_check"] = x.get("idx_check")
        rec["s1_check"] = dict(si_fwd=selectivity_index(a1, t), si_absdiff=abs(selectivity_index(a1, t) - x["si_stored"]),
                               max_abs_dact=float(np.max(np.abs(a1 - x["stored_acts"]))),
                               n_flip=int(((a1 > 0.5) != (x["stored_acts"] > 0.5)).sum()),
                               si_own_fwd=selectivity_index(a1[own], t[own]),
                               si_own_absdiff=abs(selectivity_index(a1[own], t[own]) - x["si_own_stored"]),
                               theta_vs_fwd_mismatch=int(((x["theta"] < 1.0) != (a1 > 0.5)).sum()))
        th = x["theta"]
        rec["theta_stats"] = dict(n_inf=int(np.isinf(th).sum()), n_low=int((th <= S_LO).sum()),
                                  med_tgt=float(np.median(th[t])), med_off=float(np.median(th[~t])))
        rec["best"] = x["best"]
        rec["evals"] = []
        for s in x["scales"]:
            a = res_acts[(kA, s)]; h = a > 0.5
            rec["evals"].append(dict(s=s, feasible=bool(s <= x["s_clip"] + 1e-12),
                                     si=selectivity_index(a, t), frac_tgt=float(h[t].mean()), frac_off=float(h[~t].mean()),
                                     si_own=selectivity_index(a[own], t[own]),
                                     si_pred=si_from_theta(th, t, s), si_own_pred=si_from_theta(th[own], t[own], s),
                                     n_mismatch_theta=int(((th < s) != h).sum())))
            npz[f"s{x['seed']}_{x['design']}_hard_{s:.6f}"] = h.astype(np.uint8)
        npz[f"s{x['seed']}_{x['design']}_theta"] = th
        npz[f"s{x['seed']}_{x['design']}_own"] = own
        npz[f"s{x['seed']}_target_mask"] = t
        out["designs"].append(rec)
        print(f"[{nerve} {phase} s{x['seed']} {x['design']}] SI1 fwd={rec['s1_check']['si_fwd']:.4f} stored={x['si_stored']:.4f}"
              f" flips={rec['s1_check']['n_flip']}  s*dense={x['best']['dense_clip']['s']:.4f}"
              f" pred={x['best']['dense_clip']['si_pred']:.4f}  s*own={x['best']['own_clip']['s']:.4f}", flush=True)
    out["timing"] = dict(timing, wall_s=time.time() - t0)
    np.savez_compressed(OUT / phase / f"{nerve}.npz", **npz)
    tmp = OUT / phase / f".{nerve}.json.tmp"
    json.dump(out, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, OUT / phase / f"{nerve}.json")
    print("SCALE_OK", phase, nerve, f"{out['timing']['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
