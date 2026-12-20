#!/usr/bin/env python
"""rev1 waveform_demo -- step 1 calibration on ONE human nerve / target.

  0. sanity: re-score the paper's rect optimum (duke_sweeps_fixed rect.amps_mA x
     cohort pulse) on the full population -> must reproduce rect.achievable_si.
  1. timing + memory: forward and value_and_grad at N=all fibres, T=T_STOP/DT,
     trying chunk sizes CALIB_CHUNKS (0 = no chunking) until one fits.
  2. gradient check: autodiff directional derivative g.d vs central FD
     (L(u+eps d)-L(u-eps d))/(2 eps) on random waveform directions d at the
     rect start (firing regime), several eps.
  3. short pilots (CALIB_PILOT_ITERS each): charge-balanced projected Adam on
     u[K,T] for lr in CALIB_LRS; rect-continuation control (12 amplitudes, exact
     gradient, Adam lr 5e-3); and the unmodified library
     run_waveform_optimization (unconstrained) for a few iterations.
Writes rev1/waveform_demo/results/calib/<nerve>__s<seed>.json
"""
import os, sys, time, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wavelib as WL

NERVE = os.environ.get("CALIB_NERVE", "human_sub-54_sam-2")
SEED = int(os.environ.get("CALIB_SEED", "0"))
CHUNKS = [int(x) for x in os.environ.get("CALIB_CHUNKS", "0,500,250").split(",")]
LRS = [float(x) for x in os.environ.get("CALIB_LRS", "5e-4,2e-3").split(",")]
PILOT = int(os.environ.get("CALIB_PILOT_ITERS", "25"))
LIB_ITERS = int(os.environ.get("CALIB_LIB_ITERS", "4"))
RECT_LR = float(os.environ.get("CALIB_RECT_LR", "5e-3"))
SKIP_GC = os.environ.get("CALIB_SKIP_GC", "0") == "1"
CHUNK_FIXED = os.environ.get("CALIB_CHUNKS", "")
OUTD = f"{WL.TRACK_DIR}/results/calib"
os.makedirs(OUTD, exist_ok=True)
OUT = f"{OUTD}/{NERVE}__s{SEED}{os.environ.get('CALIB_TAG', '')}.json"
R = dict(nerve=NERVE, seed=SEED, host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"))


def save():
    WL.dump(OUT, R)


def log(*a):
    print(f"[calib {time.strftime('%H:%M:%S')}]", *a, flush=True)


try:
    import numpy as np
    import jax, jax.numpy as jnp
    import optax
    R["device"] = str(jax.devices()[0])
    sw, seed_in, paper, checks = WL.load_unit(NERVE, SEED)
    R["checks"] = checks
    log("checks", checks)
    amps = np.asarray(paper["rect"]["amps_mA"], float)
    pulse = np.asarray(seed_in["pulse_mask"], float)
    dt = sw.DT
    u0 = amps[:, None] * pulse[None, :]
    R["pulse"] = dict(n_cath=int((pulse > 0).sum()), n_anod=int((pulse < 0).sum()),
                      sum=float(pulse.sum()), T=len(pulse))
    R["rect_charge"] = WL.charge_stats(u0, dt)

    # 0. sanity: paper SI reproduction (cohort evaluator)
    t0 = time.time()
    si_drv, _ = sw._eval_amps_on_dense(amps, seed_in, dt)
    R["sanity"] = dict(paper_si=paper["rect"]["achievable_si"], rescored_si_driver=si_drv,
                       abs_diff=abs(si_drv - paper["rect"]["achievable_si"]),
                       wall_s=time.time() - t0)
    log("sanity", R["sanity"]); save()

    # 1. timing / memory
    obj = None
    R["timing"] = []
    for ch in CHUNKS:
        try:
            ob = WL.make_objective(seed_in, chunk=ch)
            t0 = time.time(); L0, m0 = ob["fwd"](u0); t_fc = time.time() - t0
            tf = []
            for _ in range(3):
                t0 = time.time(); ob["fwd"](u0); tf.append(time.time() - t0)
            t0 = time.time(); Lg, g0, mg = ob["vg"](u0); t_gc = time.time() - t0
            tg = []
            for _ in range(2):
                t0 = time.time(); ob["vg"](u0); tg.append(time.time() - t0)
            si0, _ = ob["hard_si"](m0)
            rec = dict(chunk=ch, n_chunks=ob["n_chunks"], fwd_compile_s=t_fc, fwd_s=tf,
                       vg_compile_s=t_gc, vg_s=tg, loss0=L0, loss0_vg=Lg, si0=si0,
                       grad_norm=float(jnp.linalg.norm(g0)), mem=WL.gpu_mem(), ok=True)
            R["timing"].append(rec); log("timing", rec); save()
            obj = ob; g_start = np.asarray(g0); L_start = L0; si_start = si0
            break
        except Exception as e:
            msg = str(e)[:300]
            R["timing"].append(dict(chunk=ch, ok=False, err=msg, mem=WL.gpu_mem()))
            log("chunk", ch, "FAILED", msg); save()
            jax.clear_caches()
    if obj is None:
        raise RuntimeError("no chunk size fits")
    K, T = u0.shape
    R["dof"] = K * T

    # 2. gradient check on random directions
    rng = np.random.default_rng(0)
    on = np.zeros(T, bool); on[(pulse != 0)] = True
    dirs = {}
    for i in range(3):
        d = rng.standard_normal((K, T)); d -= d.mean(1, keepdims=True); dirs[f"rand_full_{i}"] = d
    for i in range(2):
        d = rng.standard_normal((K, T)) * on[None, :]; dirs[f"rand_pulsewin_{i}"] = d
    d = rng.standard_normal((K, 1)) * pulse[None, :]; dirs["rect_amp_dir"] = d
    dirs["neg_grad"] = -g_start
    gc = []
    for name, d in (dirs.items() if not SKIP_GC else []):
        d = d / np.abs(d).max()            # max |d| = 1 -> eps is the peak current change (mA)
        ad = float((g_start * d).sum())
        row = dict(dir=name, ad=ad, fd={})
        for eps in (1e-3, 1e-4, 1e-5):
            Lp, _ = obj["fwd"](u0 + eps * d); Lm, _ = obj["fwd"](u0 - eps * d)
            fd = (Lp - Lm) / (2 * eps)
            row["fd"][str(eps)] = dict(fd=fd, rel_err=abs(fd - ad) / max(abs(ad), 1e-30))
        gc.append(row); log("gradcheck", row)
    R["gradcheck"] = gc; save()

    # 3. pilots
    def project(u, lo=-2.0, hi=2.0):
        for _ in range(50):
            u = u - u.mean(1, keepdims=True)
            if np.abs(u).max() <= hi + 1e-12:
                break
            u = np.clip(u, lo, hi)
        return u

    def run_wave_bal(lr, iters):
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
        u = u0.copy(); st = opt.init(jnp.asarray(u)); hist = []
        for i in range(iters):
            t0 = time.time()
            L, g, m = obj["vg"](u)
            si, acts = obj["hard_si"](m)
            upd, st = opt.update(g, st)
            u = project(np.asarray(optax.apply_updates(jnp.asarray(u), upd)))
            hist.append(dict(i=i, loss=L, si=si, wall=time.time() - t0,
                             fnt=float((acts > .5)[~seed_in["target_mask"]].mean()),
                             ft=float((acts > .5)[seed_in["target_mask"]].mean()),
                             peak=float(np.abs(u).max()), qnet=float(np.abs(u.sum(1)).max() * dt)))
            log(f"wave_bal lr={lr:g}", hist[-1])
        return hist

    def run_rect_cont(lr, iters):
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
        a = amps.copy(); st = opt.init(jnp.asarray(a)); hist = []
        P = jnp.asarray(pulse)
        for i in range(iters):
            t0 = time.time()
            L, gu, m = obj["vg"](a[:, None] * pulse[None, :])
            ga = jnp.asarray(gu) @ P           # chain rule du/da_k = pulse
            si, acts = obj["hard_si"](m)
            upd, st = opt.update(ga, st)
            a = np.clip(np.asarray(optax.apply_updates(jnp.asarray(a), upd)), -2, 2)
            hist.append(dict(i=i, loss=L, si=si, wall=time.time() - t0,
                             fnt=float((acts > .5)[~seed_in["target_mask"]].mean()),
                             ft=float((acts > .5)[seed_in["target_mask"]].mean())))
            log(f"rect_cont lr={lr:g}", hist[-1])
        return hist

    R["pilots"] = {}
    for lr in LRS:
        R["pilots"][f"wave_bal_lr{lr:g}"] = run_wave_bal(lr, PILOT); save()
    if RECT_LR > 0:
        R["pilots"][f"rect_cont_lr{RECT_LR:g}"] = run_rect_cont(RECT_LR, PILOT); save()

    if LIB_ITERS > 0:
        try:
            from jaxfibers.optim.optimizer import run_waveform_optimization
            t0 = time.time()
            res = run_waveform_optimization(
                fiber_statics_batch=seed_in["fs_batch"], state0_batch=seed_in["s0_batch"],
                Ve_unit=jnp.asarray(seed_in["Ve_unit"], jnp.float64),
                node_indices=seed_in["node_indices"], target_mask=seed_in["target_mask"],
                weights=seed_in["weights"], dt=dt, T=T, n_steps=LIB_ITERS, lr=LRS[0],
                u_init=u0, u_clip=(-2.0, 2.0), early_stop_si=1.01, verbose=True)
            R["library"] = dict(ok=True, wall_s=time.time() - t0, iters=LIB_ITERS,
                                loss=res["history"]["loss"], si=res["history"]["si"],
                                mem=WL.gpu_mem())
        except Exception as e:
            R["library"] = dict(ok=False, err=str(e)[:400], mem=WL.gpu_mem())
        log("library", R["library"]); save()
    R["status"] = "ok"; save(); log("DONE")
except Exception:
    R["status"] = "error"; R["traceback"] = traceback.format_exc(); save()
    traceback.print_exc(); sys.exit(1)
