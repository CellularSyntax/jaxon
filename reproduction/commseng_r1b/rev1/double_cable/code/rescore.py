"""Step 2: re-score the stored cohort designs (duke_sweeps_fixed) under the double cable and the
single-cable reductions.  One call = one nerve (all target seeds).

For each seed: the dense-optimised amps (data_seed_NNNN.json rect.amps_mA) and the centroid-optimised amps
(sparse_sampling_seed_NNNN.json, strategy 'centroid') are applied to the full ~1000-fibre population with the
paper's cohort pulse (biphasic_asym: 0.5 ms cathodic, 2.0 ms recharge at 1/4, delay 1 ms, T 6 ms, dt 5 us) and
evaluated with dc / sc_area / sc_jaxley (single cables rest-balanced, see sc_model).
Per-fibre activation thresholds along each design's amplitude ray (theta: active when alpha*amps is applied with
alpha > theta; log-bisection, 12 steps, on [5e-3, 30] (dc) / [1e-5, 3] (sc_area), rel. precision <0.3 %;
simulated to 4.5 ms = 1 ms after the end of the recharge phase) are computed for dc and sc_area.  Consistency of
theta < 1 with the 6-ms hard evaluation is recorded per design.
The forward pass is latency-bound (sequential time x Thomas scans), so all designs x models of a nerve are
packed into ONE vmapped batch per bisection step (per-fibre pin mask).
Sanity: (i) the dc activations reproduce the stored per-fibre activations of the paper tree; (ii) for seed 0 /
dense the exact package path (batch_integrate_m_max with the einsum Ve_seq of _eval_amps_on_dense) is run too.
Usage: python rescore.py <nerve>      writes $DC_OUT/rescore/<nerve>.json + <nerve>_acts.npz
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = os.environ.get("DC_ROOT", _ARCHIVE_ROOT)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from experiments_v2.duke_loader import load_duke_sample, cluster_target_mask
from jaxfibers.stim.batch_solve import initial_states_batch, batch_integrate_m_max, FiberStatics
from jaxfibers.optim.losses import activation_proxy_batch, selectivity_index
import sc_model as SC

SWEEP = Path(os.environ.get("DC_SWEEP_ROOT", f"{ROOT}/outputs/duke_sweeps_fixed"))
OUT = Path(os.environ.get("DC_OUT", f"{ROOT}/rev1/double_cable/results")) / "rescore"
OUT.mkdir(parents=True, exist_ok=True)
DT, T_STOP, DELAY, PW, ASYM = 0.005, 6.0, 1.0, 0.5, 4.0
MODELS = ["dc", "sc_area", "sc_jaxley"]
THR_MODELS = ["dc", "sc_area"]
N_ITER = int(os.environ.get("DC_THETA_ITER", "12"))
BRACKET = {"dc": (5e-3, 30.0), "sc_area": (1e-5, 3.0)}        # per-model alpha search ranges
T_THETA = float(os.environ.get("DC_THETA_T", "4.5"))           # ms; theta passes stop 1 ms after the recharge


def pulse_mask():
    n = int(T_STOP / DT)
    t = (np.arange(n) + 1) * DT
    p = np.zeros(n)
    p[(t >= DELAY) & (t < DELAY + PW)] = 1.0
    p[(t >= DELAY + PW) & (t < DELAY + PW * (1 + ASYM))] = -1.0 / ASYM
    return p


def cat_fs(parts):
    return FiberStatics(*[jnp.concatenate([getattr(p, f) for p in parts], 0) for f in FiberStatics._fields])


def main(nerve):
    t0 = time.time()
    duke = load_duke_sample(f"{ROOT}/duke_Ves/{nerve}", fiber_diam_um=5.7, n_nodes=21, verbose=True)
    geoms = duke["geoms"]
    F = len(geoms)
    Ve_unit = jnp.asarray(duke["Ve_unit"], dtype=jnp.float64)
    node_idx = jnp.asarray(duke["node_indices"], dtype=jnp.int32)
    s0 = initial_states_batch(geoms)
    fs = {m: SC.stack_statics(geoms, DT, m) for m in MODELS}
    pin = {m: jnp.ones_like(fs[m].is_node) if SC.PIN_ALL[m] else fs[m].is_node for m in MODELS}
    bias = {m: jax.vmap(lambda f, m=m: SC.bias_nA(f, m))(fs[m]) for m in MODELS}
    pm = jnp.asarray(pulse_mask())

    # ---- collect designs
    designs, meta = [], []
    for s in range(int(os.environ.get("DC_MAX_SEEDS", "4"))):
        fd = SWEEP / nerve / f"data_seed_{s:04d}.json"
        if not fd.exists():
            continue
        d = json.load(open(fd))
        sp = json.load(open(SWEEP / nerve / f"sparse_sampling_seed_{s:04d}.json"))
        assert list(sp["target_ids"]) == list(d["cluster"]["target_ids"])
        tmask = cluster_target_mask(duke["nerve_geom"], duke["fasc_id"], duke["fasc_meta"], d["cluster"]["target_ids"])
        cen = [r for r in sp["results"] if r["strategy"] == "centroid"][0]
        meta.append(dict(seed=s, target_ids=d["cluster"]["target_ids"], tmask=tmask))
        designs.append((s, "dense", d["rect"]["amps_mA"], np.asarray(d["rect"]["final_acts"]), float(d["rect"]["achievable_si"])))
        designs.append((s, "centroid", cen["amps_mA"], np.asarray(cen["transfer"]["final_acts"]), float(cen["si_transfer"])))
    nD = len(designs)
    Vc = jnp.stack([jnp.einsum("k,kfn->fn", -jnp.asarray(a, dtype=jnp.float64), Ve_unit) for _, _, a, _, _ in designs])

    def packed(models):
        """Batch layout: model-major, then design, then fibre."""
        fsb = cat_fs([cat_fs([fs[m]] * nD) for m in models])
        s0b = tuple(jnp.concatenate([jnp.tile(x, (nD, 1))] * len(models), 0) for x in s0)
        pb = jnp.concatenate([jnp.tile(pin[m], (nD, 1)) for m in models], 0)
        bb = jnp.concatenate([jnp.tile(bias[m], (nD, 1)) for m in models], 0)
        vc = jnp.concatenate([Vc.reshape(nD * F, -1)] * len(models), 0)
        nidx = jnp.tile(node_idx, (nD * len(models), 1))
        return fsb, s0b, pb, bb, vc, nidx

    pm_th = pm[: int(round(T_THETA / DT))]

    def acts_scaled(P, alpha, pulse=pm):
        fsb, s0b, pb, bb, vc, nidx = P
        mm = SC.batch_m_max_fd_pin(fsb, s0b, jnp.asarray(alpha)[:, None] * vc, pulse, pb, bb)
        return np.asarray(activation_proxy_batch(mm, nidx))

    # ---- hard evaluation at alpha = 1, all models in one pass
    t1 = time.time()
    P3 = packed(MODELS)
    A = acts_scaled(P3, np.ones(len(MODELS) * nD * F)).reshape(len(MODELS), nD, F)
    t_hard = time.time() - t1
    print(f"[{nerve}] hard pass {nD} designs x {len(MODELS)} models x {F} fibres: {t_hard:.0f}s", flush=True)
    del P3

    # ---- exact package path for seed-0 dense (reproduction of _eval_amps_on_dense)
    res = dict(nerve=nerve, species="human" if nerve.startswith("human") else "pig", n_fibers=F,
               seeds=[], devices=str(jax.devices()), t_hard_s=t_hard)
    t1 = time.time()
    u = jnp.asarray(designs[0][2], dtype=jnp.float64)[:, None] * pm[None, :]
    a_pkg = np.asarray(activation_proxy_batch(
        batch_integrate_m_max(fs["dc"], s0, jnp.einsum("kt,kfn->ftn", -u, Ve_unit), DT), node_idx))
    res["pkg_exact_s0dense_vs_paper_max_abs_dact"] = float(np.max(np.abs(a_pkg - designs[0][3])))
    res["pkg_exact_s0dense_vs_paper_flips"] = int(((a_pkg > 0.5) != (designs[0][3] > 0.5)).sum())
    res["fd_vs_pkg_exact_s0dense_max_abs_dact"] = float(np.max(np.abs(a_pkg - A[0, 0])))
    res["t_pkg_s"] = time.time() - t1

    # ---- per-fibre thresholds (dc, sc_area) by log-bisection, one packed pass per step
    t1 = time.time()
    P2 = packed(THR_MODELS)
    B = len(THR_MODELS) * nD * F
    LO0 = np.concatenate([np.full(nD * F, BRACKET[m][0]) for m in THR_MODELS])
    HI0 = np.concatenate([np.full(nD * F, BRACKET[m][1]) for m in THR_MODELS])
    lo, hi = LO0.copy(), HI0.copy()
    f_hi = acts_scaled(P2, hi, pm_th) > 0.5
    f_lo = acts_scaled(P2, lo, pm_th) > 0.5
    for it in range(N_ITER):
        mid = np.sqrt(lo * hi)
        f = acts_scaled(P2, mid, pm_th) > 0.5
        hi = np.where(f, mid, hi); lo = np.where(f, lo, mid)
    th = np.sqrt(lo * hi)
    th = np.where(f_lo, LO0, th)              # censored low (active at the lower bracket)
    th = np.where(~f_hi, np.inf, th)          # censored high (inactive at the upper bracket)
    TH = th.reshape(len(THR_MODELS), nD, F)
    res["t_theta_s"] = time.time() - t1
    print(f"[{nerve}] theta bisection ({N_ITER + 2} packed passes): {res['t_theta_s']:.0f}s", flush=True)

    # ---- assemble
    npz = {}
    for mi, mt in enumerate(meta):
        s, tmask = mt["seed"], mt["tmask"]
        rec = dict(seed=s, target_ids=mt["target_ids"], n_target=int(tmask.sum()),
                   target_frac=float(tmask.mean()), degenerate=bool(tmask.mean() > 0.6), designs={})
        npz[f"s{s}_target_mask"] = tmask
        for di, (s_, dn, amps, acts_paper, si_paper) in enumerate(designs):
            if s_ != s:
                continue
            out = dict(amps_mA=list(amps), si_paper=si_paper)
            for k, m in enumerate(MODELS):
                a = A[k, di]; h = a > 0.5
                out[m] = dict(si=selectivity_index(a, tmask), frac_tgt=float(h[tmask].mean()),
                              frac_off=float(h[~tmask].mean()), n_active=int(h.sum()))
                npz[f"s{s}_{dn}_{m}"] = a.astype(np.float32)
            hp = acts_paper > 0.5; hd = A[0, di] > 0.5
            out["dc_vs_paper"] = dict(n_flip=int((hd != hp).sum()), max_abs_dact=float(np.max(np.abs(A[0, di] - acts_paper))),
                                      si_abs_diff=abs(out["dc"]["si"] - si_paper))
            for k, m in enumerate(THR_MODELS):
                t_ = TH[k, di]
                npz[f"s{s}_{dn}_theta_{m}"] = t_
                out[f"theta_{m}"] = dict(n_inf=int(np.isinf(t_).sum()), n_low=int((t_ <= BRACKET[m][0]).sum()),
                                        consistency_vs_alpha1=int(((t_ < 1) != (A[MODELS.index(m), di] > 0.5)).sum()))
            for k, m in enumerate(MODELS[1:], start=1):
                hm = A[k, di] > 0.5
                out[f"flip_{m}"] = dict(n=int((hd != hm).sum()), frac=float((hd != hm).mean()),
                                        dc_on_sc_off=int((hd & ~hm).sum()), dc_off_sc_on=int((~hd & hm).sum()),
                                        tgt=int((hd != hm)[tmask].sum()), off=int((hd != hm)[~tmask].sum()))
            rec["designs"][dn] = out
            print(f"[{nerve} s{s} {dn}] " + "  ".join(f"{m}:SI={out[m]['si']:.4f}" for m in MODELS)
                  + f"  paper={si_paper:.4f}  dc-vs-paper flips={out['dc_vs_paper']['n_flip']}"
                  f"  theta med dc={np.median(TH[0, di][np.isfinite(TH[0, di])]):.3g}"
                  f" sc={np.median(TH[1, di][np.isfinite(TH[1, di])]):.3g}", flush=True)
        res["seeds"].append(rec)
    res["wall_s"] = time.time() - t0
    np.savez_compressed(OUT / f"{nerve}_acts.npz", **npz)
    tmp = OUT / f".{nerve}.json.tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT / f"{nerve}.json")
    print("RESCORE_OK", nerve, f"{res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
