#!/usr/bin/env python
"""rev1 waveform_rerun -- one unit.

BASE__<nerve>__s<seed>__<start>
    start design a (r0 = paper FD-Adam rect optimum; p1/p2 = r0 + 25 % RMS Gaussian
    perturbation; cold = uniform cathodic, same norm), cold-start thresholds of ALL 1000
    fibres along the ray u = a x pulse (rtol 1e-7), best hard scale s_b (exact theta-indicator
    max), direct-forward hard SI at s_b and at s = 1, threshold-cluster margin, tau schedule.
    r0 additionally checks that s = 1 reproduces the paper's rect SI exactly.
OPT__<nerve>__s<seed>__<arm>__<start>     arm in {wave, rect}
    monotone normalised ascent on J*_tau (gradlib.objective_and_grad; IFT gradients of
    per-fibre thresholds; envelope-optimal scale), started from the BASE design rescaled to s_b.
      wave : u in R^{12 x 1200}; gradient and step projected onto zero net charge per contact
             (and orthogonal to u: J* is scale invariant), ||u||_F held fixed.
      rect : the same algorithm on the 12 amplitudes of the cohort pulse (matching control).
    alpha0 = 0.05 ||u||, x1.5 on accept (cap 0.3), /2 on reject; a tau phase ends when
    alpha < AMIN or after PER_TAU accepted steps; tau0 = clip(gap/2, 0.005, 0.1) annealed x0.5
    to 0.005; evaluation budget MAX_EVAL threshold passes.  Final: tight thresholds of all
    fibres, best hard scale, hard SI by DIRECT forward simulation of all 1000 fibres.
"""
import os, sys, time, json, pickle, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wrlib as WR
import wavelib as WL

UNIT = sys.argv[1]
parts = UNIT.split("__")
KIND, NERVE, SEED = parts[0], parts[1], int(parts[2][1:])
ARM = parts[3] if KIND == "OPT" else None
START = parts[-1]
TD = WL.TRACK_DIR
RES = f"{TD}/results/{UNIT}"
os.makedirs(RES, exist_ok=True)
T0 = time.time()
CFG = json.load(open(f"{TD}/code/config.json"))


def log(*a):
    print(f"[{UNIT} {time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s]", *a, flush=True)


import numpy as np
import jax, jax.numpy as jnp
import gradlib as GL

sw, seed_in, paper, checks, FASC = WR.load_unit2(NERVE, SEED, verbose=False)
pulse = np.asarray(seed_in["pulse_mask"], float)
K = int(np.asarray(seed_in["Ve_unit"]).shape[0]); T = len(pulse)
lim = WL.gpu_mem().get("limit_GB", 0)
CHUNK = int(os.environ.get("WR_CHUNK", 1000 if lim > 100 else (500 if lim > 60 else 250)))
TILE = int(os.environ.get("WR_TILE", 8000 if lim > 60 else 4000))
eng = GL.Engine(seed_in["fs_batch"], seed_in["s0_batch"], seed_in["Ve_unit"], seed_in["node_indices"],
                sw.DT, seed_in["target_mask"], weights=seed_in["weights"], chunk=CHUNK, fwd_tile=TILE,
                soft_T=float(os.environ.get("JAXLEY_FIBERS_SOFT_TEMPERATURE", "0.1")), verbose=False)
tm = eng.tmask
META = dict(unit=UNIT, nerve=NERVE, seed=SEED, arm=ARM, start=START, device=str(jax.devices()[0]),
            device_kind=jax.devices()[0].device_kind, host=os.uname().nodename,
            slurm_job=os.environ.get("SLURM_JOB_ID"), user=os.environ.get("SUBMIT_USER"),
            chunk=CHUNK, tile=TILE, gpu_limit_GB=lim, checks=checks, cfg=CFG,
            paper_si=paper["rect"]["achievable_si"], paper_amps_mA=paper["rect"]["amps_mA"])
log("meta", {k: META[k] for k in ("device_kind", "host", "slurm_job", "chunk", "tile")}, checks)
assert checks["target_match"], "target ids differ from paper"


def fwd_si(U):
    """Direct forward of all fibres for each config U[c] -> hard SI [C], fires [C, N]."""
    U = np.asarray(U, float); C = len(U)
    me = eng.ends_sims(U, np.repeat(np.arange(C), eng.N), np.tile(np.arange(eng.N), C), np.ones(C * eng.N))
    me = me.reshape(C, eng.N, 2)
    return eng.hard_si_from_ends(me), eng.fires(me)


# ======================================================================== BASE
def unit_BASE():
    a = WR.start_amps(paper, NERVE, SEED, START)
    u = a[:, None] * pulse[None, :]
    out = dict(meta=META, a_start=a.tolist(),
               q_net_start=float(np.abs(u.sum(1)).max() * sw.DT))
    if START == "r0":
        si1, _ = fwd_si(u[None])
        out["si_s1_fwd"] = float(si1[0])
        log(f"paper reproduction: SI(s=1) fwd {si1[0]:.10f} paper {paper['rect']['achievable_si']:.10f}")
        assert abs(si1[0] - paper["rect"]["achievable_si"]) < 1e-9, "paper rect SI not reproduced"
    grid = np.geomspace(1e-4, 10.0, 51) if START == "cold" else None   # uniform start fires below 0.1x
    thr = eng.thresholds(u, rtol=float(CFG["base_rtol"]), log=log, grid=grid)
    mi = WR.margin_info(thr["theta"], thr["status"], tm, FASC)
    sb = mi["s_best"]
    si, F = fwd_si(np.array([sb * u, u]))
    out.update(margin=mi, s_best=sb, si_theta_best=mi["si_theta"], si_fwd_best=float(si[0]),
               si_fwd_s1=float(si[1]), fire_t=float(F[0][tm].mean()), fire_o=float(F[0][~tm].mean()),
               theta_sims=thr["sims"], theta_wall_s=thr["wall"],
               taus=WR.tau_schedule(2 * CFG["cold_tau0"] if START == "cold" else mi["log_gap"], CFG["tau_min"], CFG["tau_max"]),
               charge=WL.charge_stats(sb * u, sw.DT))
    log("BASE", {k: v for k, v in out.items() if k not in ("meta", "charge")})
    np.savez_compressed(f"{RES}/base.npz", a_scaled=sb * a, theta=thr["theta"] / sb, status=thr["status"],
                        theta_raw=thr["theta"])
    out["wall_s"] = time.time() - T0; out["n_sims"] = eng.n_fwd_sims; out["mem"] = WL.gpu_mem()
    WL.dump(f"{RES}/BASE.json", out)


# ======================================================================== OPT
def unit_OPT():
    bdir = f"{TD}/results/BASE__{NERVE}__s{SEED}__{START}"
    B = json.load(open(f"{bdir}/BASE.json")); bz = np.load(f"{bdir}/base.npz")
    CK = f"{RES}/state.pkl"
    TAUS = list(B["taus"])
    MAX_EVAL = int(CFG["max_eval_cold"] if START == "cold" else (CFG.get("max_eval_pert", CFG["max_eval"]) if START.startswith("p") else CFG["max_eval"]))
    PER_TAU, A0, AMAX, AMIN = int(CFG["per_tau"]), float(CFG["a0"]), float(CFG["amax"]), float(CFG["amin"])
    a_start = np.asarray(bz["a_scaled"], float)
    u_start = a_start[:, None] * pulse[None, :]
    if os.path.exists(CK):
        S = pickle.load(open(CK, "rb")); log("resume at eval", S["n_eval"], "tau index", S["ti"])
    else:
        S = dict(u=u_start.copy(), a=a_start.copy(), thr=dict(theta=np.asarray(bz["theta"], float),
                 status=np.asarray(bz["status"], int)), ti=0, alpha=A0, n_eval=0, n_grad=0,
                 n_at_tau=0, H=[], best=None, t_eval=0.0, t_grad=0.0, sims=0)
    nu = np.linalg.norm(u_start); na = np.linalg.norm(a_start)

    def rtol_for(tau):
        return max(float(CFG["rtol_min"]), float(CFG["rtol_per_tau"]) * tau)

    def evaluate(u, thr, tau):
        t = time.time()
        ob = GL.objective_and_grad(eng, u, thr, tau)
        S["t_grad"] += time.time() - t; S["n_grad"] += 1
        mi = WR.margin_info(thr["theta"], thr["status"], tm)
        return ob, mi

    def record_best(u, a, mi):
        if S["best"] is None or mi["si_theta"] > S["best"]["si_theta"] + 1e-12:
            S["best"] = dict(u=u.copy(), a=None if a is None else a.copy(), si_theta=mi["si_theta"],
                             s_best=mi["s_best"], n_eval=S["n_eval"])

    def save():
        pickle.dump(S, open(CK + ".tmp", "wb")); os.replace(CK + ".tmp", CK)

    done = S["ti"] >= len(TAUS) or S["n_eval"] >= MAX_EVAL
    if not done:
        ob, mi = evaluate(S["u"], S["thr"], TAUS[S["ti"]])
        record_best(S["u"], S["a"], mi)
        log(f"start J {ob['J']:.5f} tau {TAUS[S['ti']]} s* {ob['s']:.4f} hardSI@best {mi['si_theta']:.4f} "
            f"gap {mi['log_gap']:.4f} n_ok {len(ob['ok_idx'])}")
    while S["n_eval"] < MAX_EVAL and S["ti"] < len(TAUS):
        tau = TAUS[S["ti"]]
        u, a, thr = S["u"], S["a"], S["thr"]
        G = np.asarray(ob["grad"], float)
        ok_idx = ob["ok_idx"]; NV = ob["normals"]
        if NV is None or len(ok_idx) == 0:
            raise RuntimeError("no fibre with a bracketed threshold -- cannot form a gradient")
        bad = ~np.all(np.isfinite(NV.reshape(len(ok_idx), -1)), axis=1)
        if bad.any() or not np.all(np.isfinite(G)):         # drop fibres with non-finite IFT normals
            NV = np.where(bad[:, None, None], 0.0, NV)
            G = np.einsum("n,nkt->kt", ob["lam"][ok_idx], NV)
            log(f"WARNING non-finite normals for {int(bad.sum())} fibres; dropped")
        gabs = np.abs(G - G.mean(1, keepdims=True)).ravel()
        gstat = dict(n_bad=int(bad.sum()), g_top10_mass=float(np.sort(gabs ** 2)[-10:].sum() / max((gabs ** 2).sum(), 1e-300)),
                     argmax_kt=[int(x) for x in np.unravel_index(int(np.argmax(gabs)), G.shape)])
        if ARM == "rect":
            g = G @ pulse
            ah = a / np.linalg.norm(a); g = g - (g @ ah) * ah
            d = g / max(np.linalg.norm(g), 1e-300)
            nr = np.einsum("nkt,t->nk", NV, pulse)
        else:
            G = G - G.mean(1, keepdims=True)                     # zero net charge per contact
            uh = u / np.linalg.norm(u); G = G - np.sum(G * uh) * uh   # orthogonal to u (stays zero-net)
            D = G / max(np.linalg.norm(G), 1e-300)
        acc = False
        while not acc and S["alpha"] >= AMIN and S["n_eval"] < MAX_EVAL:
            if ARM == "rect":
                at = a + S["alpha"] * na * d; at = at / np.linalg.norm(at) * na
                ut = at[:, None] * pulse[None, :]
                sh = nr @ (at - a)
            else:
                at = None
                ut = u + S["alpha"] * nu * D; ut = ut / np.linalg.norm(ut) * nu
                sh = np.einsum("nkt,kt->n", NV, ut - u)
            shift = np.zeros(eng.N); shift[ok_idx] = sh
            t = time.time()
            R = WR.thresholds_warm(eng, ut, thr["theta"], thr["status"], shift, ob["log_s"], tau, rtol_for(tau), win_tau=float(CFG.get("win_tau", 25.0)))
            t_th = time.time() - t; S["t_eval"] += t_th; S["sims"] += R["sims"]
            S["n_eval"] += 1
            thr_t = dict(theta=R["theta"], status=R["status"])
            ls, Jt = GL.best_scale(WR.logtheta_for_J(R["theta"], R["status"]), tm, tau)
            mi_t = WR.margin_info(R["theta"], R["status"], tm)
            if Jt > ob["J"] + 1e-12:
                acc = True
                S["u"], S["a"], S["thr"] = ut, at, thr_t
                ob, mi = evaluate(ut, thr_t, tau)
                record_best(ut, at, mi)
                S["alpha"] = min(S["alpha"] * 1.5, AMAX)
            else:
                S["alpha"] *= 0.5
            stc = {int(k): int((R["status"] == k).sum()) for k in (0, 1, 2)}
            if Jt < 0.5 * ob["J"] or not np.all(np.isfinite(ut)):
                np.savez_compressed(f"{RES}/badtrial_{S['n_eval']}.npz", ut=ut, u=u, G=G, theta=R["theta"], status=R["status"], shift=shift)
                log("bad trial", stc, gstat, "ut finite", bool(np.all(np.isfinite(ut))))
            S["H"].append(dict(n_eval=S["n_eval"], tau=tau, accepted=acc, status_counts=stc, gstat=gstat, alpha=S["alpha"], J_trial=Jt, J=ob["J"],
                               s_star=ob["s"], si_theta_trial=mi_t["si_theta"], si_theta=mi["si_theta"],
                               s_best=mi["s_best"], gap=mi["log_gap"], t_theta_s=t_th, sims=R["sims"],
                               n_inwin=R["n_inwin"], n_cold=R["n_cold"], bisect=R["n_bisect"],
                               max_abs_shift=float(np.abs(sh).max())))
            log(f"eval {S['n_eval']} tau {tau:.4g} acc {acc} J {ob['J']:.5f} (trial {Jt:.5f}) s* {ob['s']:.4f} "
                f"SI {mi['si_theta']:.4f} (trial {mi_t['si_theta']:.4f}) gap {mi['log_gap']:.4f} alpha {S['alpha']:.3g} "
                f"th {t_th:.0f}s sims {R['sims']} inwin {R['n_inwin']}")
            save()
        S["n_at_tau"] += 1
        if (not acc) or S["n_at_tau"] >= PER_TAU:
            S["ti"] += 1; S["alpha"] = A0; S["n_at_tau"] = 0
            if S["ti"] < len(TAUS) and S["n_eval"] < MAX_EVAL:
                ob, mi = evaluate(S["u"], S["thr"], TAUS[S["ti"]])
            log("tau ->", TAUS[S["ti"]] if S["ti"] < len(TAUS) else "done")
        save()
    # ---------------- final verification
    uF = S["u"]
    t = time.time()
    thrF = WR.thresholds_warm(eng, uF, S["thr"]["theta"], S["thr"]["status"], None, 0.0, 1.0, 1e-6, log=log)
    t_fin_th = time.time() - t
    miF = WR.margin_info(thrF["theta"], thrF["status"], tm, FASC)
    cfgs = [miF["s_best"] * uF, u_start]
    bestS = S["best"]
    use_best = bestS is not None and bestS["si_theta"] > miF["si_theta"] + 1e-12
    if use_best:
        cfgs.append(bestS["s_best"] * bestS["u"])
    si, F = fwd_si(np.array(cfgs))
    uS = miF["s_best"] * uF
    fin = dict(si_start_fwd=float(si[1]), si_start_base=B["si_fwd_best"], si_final_fwd=float(si[0]),
               si_final_theta=miF["si_theta"], s_final=miF["s_best"], margin_final=miF,
               margin_start=B["margin"], gain_vs_start=float(si[0] - si[1]),
               fire_t=float(F[0][tm].mean()), fire_o=float(F[0][~tm].mean()),
               best_accepted_si_theta=None if bestS is None else bestS["si_theta"],
               best_accepted_n_eval=None if bestS is None else bestS["n_eval"],
               best_accepted_si_fwd=float(si[2]) if use_best else float(si[0]),
               n_eval=S["n_eval"], n_grad=S["n_grad"], n_accept=int(sum(h["accepted"] for h in S["H"])),
               tau_index_reached=S["ti"], taus=TAUS, converged=S["ti"] >= len(TAUS),
               t_eval_s=S["t_eval"], t_grad_s=S["t_grad"], t_final_theta_s=t_fin_th,
               charge_final=WL.charge_stats(uS, sw.DT), charge_start=WL.charge_stats(u_start, sw.DT),
               q_net_final_max_abs_uC=float(np.abs(uS.sum(1)).max() * sw.DT),
               peak_final_mA=float(np.abs(uS).max()), peak_start_mA=float(np.abs(u_start).max()),
               rel_change_fro=float(np.linalg.norm(uF / np.linalg.norm(uF) - u_start / np.linalg.norm(u_start))))
    log("FINAL", {k: v for k, v in fin.items() if not k.startswith(("charge", "margin"))})
    np.savez_compressed(f"{RES}/final.npz", u_final=uF, u_final_scaled=uS, u_start=u_start,
                        theta_final=thrF["theta"], status_final=thrF["status"],
                        a_final=np.zeros(0) if S["a"] is None else S["a"])
    WL.dump(f"{RES}/OPT.json", dict(meta=META, final=fin, history=S["H"], wall_s=time.time() - T0,
                                    n_sims=eng.n_fwd_sims, mem=WL.gpu_mem()))


try:
    {"BASE": unit_BASE, "OPT": unit_OPT}[KIND]()
    open(f"{RES}/DONE", "w").write(time.strftime("%F %T"))
    log("DONE", f"{time.time() - T0:.0f}s")
except Exception:
    traceback.print_exc()
    sys.exit(1)
