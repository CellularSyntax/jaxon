#!/usr/bin/env python
"""rev1 waveform_demo -- run ONE unit  <nerve>__s<seed>__<arm>.

arms
  wave_bal   autodiff Adam on the full u[K,T] waveform (K*T DOF), start = paper
             rect optimum (rect.amps_mA x cohort pulse); after every step u is
             projected onto zero net charge per contact (subtract per-contact
             time mean) and clipped to the cohort amplitude box +-2 mA
             (alternating projection).  PRIMARY arm.
  rect_cont  CONTROL: same objective, same optimizer, same iteration budget, but
             only the 12 rect amplitudes are free (u = a x pulse), exact gradient
             (du/da_k = pulse).  Separates 'shape' gains from 'more optimisation'.
  wave_free  the unmodified library jaxfibers.optim.optimizer.run_waveform_optimization
             (unconstrained u, clip +-2 mA) -- net charge reported, not enforced.

Objective (all arms) = the library's waveform objective (wq_loss on the soft
activation proxy, class-balanced weights).  Reported SI = cohort hard SI on the
full population.  Iterate reported = minimum-loss iterate (library convention).

Resumable: state is checkpointed every CKPT_EVERY iterations.
Exit codes: 0 ok, 43 sanity (paper SI reproduction) failed, other = crash.
"""
import os, sys, time, json, pickle, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wavelib as WL

UNIT = sys.argv[1]
NERVE, S, ARM = UNIT.split("__")
SEED = int(S[1:])
ITERS = int(os.environ.get("WAVE_ITERS", "150"))
LR_WAVE = float(os.environ.get("WAVE_LR_DEMO", "5e-4"))
LR_RECT = float(os.environ.get("RECT_LR_DEMO", "5e-3"))
CHUNK_ENV = os.environ.get("WAVE_CHUNK", "auto")
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "5"))
SAVE_U_EVERY = int(os.environ.get("SAVE_U_EVERY", "25"))
RES = f"{WL.TRACK_DIR}/results/units"
CK = f"{WL.TRACK_DIR}/results/ckpt"
os.makedirs(RES, exist_ok=True); os.makedirs(CK, exist_ok=True)
OUT = f"{RES}/{UNIT}.json"
CKP = f"{CK}/{UNIT}.pkl"
T0 = time.time()


def log(*a):
    print(f"[{UNIT} {time.strftime('%H:%M:%S')}]", *a, flush=True)


try:
    import numpy as np
    import jax, jax.numpy as jnp
    import optax
    sw, seed_in, paper, checks = WL.load_unit(NERVE, SEED, verbose=False)
    dt = sw.DT
    tmask = np.asarray(seed_in["target_mask"], bool)
    amps = np.asarray(paper["rect"]["amps_mA"], float)
    pulse = np.asarray(seed_in["pulse_mask"], float)
    u0 = amps[:, None] * pulse[None, :]
    K, T = u0.shape
    # amplitude-relative learning rates: Adam's per-coordinate step ~ lr, so the
    # step is set relative to the start's peak contact current (nerves differ 15x)
    A_PK = float(np.abs(amps).max())
    if os.environ.get("WAVE_LR_REL"):
        LR_WAVE = float(os.environ["WAVE_LR_REL"]) * A_PK
    if os.environ.get("RECT_LR_REL"):
        LR_RECT = float(os.environ["RECT_LR_REL"]) * A_PK
    R = dict(lr_rel_wave=os.environ.get("WAVE_LR_REL"), lr_rel_rect=os.environ.get("RECT_LR_REL"), amp_peak_start_mA=A_PK, unit=UNIT, nerve=NERVE, seed=SEED, arm=ARM, iters=ITERS,
             lr=(LR_RECT if ARM == "rect_cont" else LR_WAVE),
             K=K, T=T, dof=(K if ARM == "rect_cont" else K * T), checks=checks,
             device=str(jax.devices()[0]), host=os.uname().nodename,
             slurm_job=os.environ.get("SLURM_JOB_ID"), worker=os.environ.get("WORKER_ID"),
             paper_rect=dict(si=paper["rect"]["achievable_si"], amps_mA=amps.tolist(),
                             n_steps=paper["rect"].get("n_steps"), time_s=paper["rect"].get("time_s")),
             rect_charge=WL.charge_stats(u0, dt))
    if not checks["target_match"]:
        R["fatal"] = "target mismatch"; WL.dump(OUT + ".fatal", R); sys.exit(43)

    if CHUNK_ENV == "auto":       # full batch needs ~36 GB; 40 GB cards -> 2 chunks of 500
        lim = WL.gpu_mem().get("limit_GB", 0)
        CHUNK = 0 if lim > 45 else (500 if lim > 20 else 250)
    else:
        CHUNK = int(CHUNK_ENV)
    R["chunk"] = CHUNK
    obj = WL.make_objective(seed_in, chunk=CHUNK)

    # sanity: our forward of the rect start reproduces the paper SI
    L0, m0 = obj["fwd"](u0)
    si0, acts0 = obj["hard_si"](m0)
    R["sanity"] = dict(paper_si=paper["rect"]["achievable_si"], si_start=si0,
                       abs_diff=abs(si0 - paper["rect"]["achievable_si"]), loss_start=L0)
    log("sanity", R["sanity"])
    if R["sanity"]["abs_diff"] > 0.02:
        R["fatal"] = "paper SI not reproduced"; WL.dump(OUT + ".fatal", R); sys.exit(43)

    def fire(acts):
        f = acts > 0.5
        return float(f[tmask].mean()), float(f[~tmask].mean())

    def project(u, lo=-2.0, hi=2.0):
        for _ in range(50):
            u = u - u.mean(1, keepdims=True)
            if np.abs(u).max() <= hi + 1e-12:
                break
            u = np.clip(u, lo, hi)
        return np.clip(u, lo, hi)

    if ARM in ("wave_ls", "rect_ls"):
        # Projected, max-norm-normalised gradient descent with backtracking
        # (monotone: a trial step is accepted only if the loss decreases).
        # Identical algorithm for the K*T waveform and the 12 rect amplitudes.
        WAVE = ARM == "wave_ls"
        NIT = int(os.environ.get("LS_ITERS", "60"))
        A0 = float(os.environ.get("LS_ALPHA0", "0.05")); AMAX = float(os.environ.get("LS_ALPHA_MAX", "0.25"))
        AMIN = float(os.environ.get("LS_ALPHA_MIN", "1e-4")); NBT = int(os.environ.get("LS_MAX_HALVINGS", "6"))
        R["ls"] = dict(iters=NIT, alpha0=A0, alpha_max=AMAX, alpha_min=AMIN, max_halvings=NBT,
                       step_unit_mA=A_PK, rule="x <- P(x - alpha*A_pk*d), d = Pg/max|Pg|, accept iff L decreases")
        R["lr"] = None
        to_u = (lambda x: x) if WAVE else (lambda x: x[:, None] * pulse[None, :])
        P = jnp.asarray(pulse)
        if os.path.exists(CKP):
            st = pickle.load(open(CKP, "rb")); x, alpha, i0, H = st["x"], st["alpha"], st["i"], st["H"]
            R["resumed_from_iter"] = i0; log("resume at iter", i0)
            L, gu, m = obj["vg"](to_u(x))
        else:
            x = u0.copy() if WAVE else amps.copy(); alpha = A0; i0 = 0
            H = dict(loss=[], si=[], ft=[], fnt=[], wall=[], peak=[], qnet_max=[], qabs=[], alpha=[],
                     n_trials=[], accepted=[], n_vg=0, n_fwd=0, t_vg=[], t_fwd=[])
            t0 = time.time(); L, gu, m = obj["vg"](to_u(x)); H["t_vg"].append(time.time() - t0); H["n_vg"] += 1

        def record(x, L, m, acc, ntr, t0):
            si, acts = obj["hard_si"](m); ft, fnt = fire(acts); cs = WL.charge_stats(to_u(x), dt)
            H["loss"].append(L); H["si"].append(si); H["ft"].append(ft); H["fnt"].append(fnt)
            H["peak"].append(cs["peak_contact_mA"]); H["qnet_max"].append(cs["q_net_max_abs_uC"])
            H["qabs"].append(cs["q_abs_total_uC"]); H["alpha"].append(alpha); H["n_trials"].append(ntr)
            H["accepted"].append(acc); H["wall"].append(time.time() - t0)
            return si, ft, fnt
        if i0 == 0:
            record(x, L, m, True, 0, time.time())
        for i in range(max(i0, 1), NIT + 1):
            t0 = time.time()
            g = np.asarray(gu) if WAVE else np.asarray(jnp.asarray(gu) @ P)
            if WAVE:
                g = g - g.mean(1, keepdims=True)          # tangent to the zero-net-charge plane
            d = g / max(np.abs(g).max(), 1e-300)
            acc = False; ntr = 0
            while ntr < NBT + 1 and alpha >= AMIN:
                xt = x - alpha * A_PK * d
                xt = project(xt) if WAVE else np.clip(xt, -2.0, 2.0)
                tt = time.time(); Lt, mt = obj["fwd"](to_u(xt)); H["t_fwd"].append(time.time() - tt); H["n_fwd"] += 1
                ntr += 1
                if Lt < L:
                    acc = True; break
                alpha *= 0.5
            if acc:
                x = xt
                tt = time.time(); L, gu, m = obj["vg"](to_u(x)); H["t_vg"].append(time.time() - tt); H["n_vg"] += 1
                alpha = min(alpha * 1.5, AMAX)
            si, ft, fnt = record(x, L, m, acc, ntr, t0)
            log(f"it {i} loss {L:.6f} SI {si:+.3f} ft {ft:.3f} fnt {fnt:.3f} alpha {alpha:.2e} acc {acc} trials {ntr} "
                f"peak {H['peak'][-1]:.3f} qnet {H['qnet_max'][-1]:.1e} dt {H['wall'][-1]:.0f}s")
            tmp = CKP + ".tmp"
            pickle.dump(dict(x=np.asarray(x), alpha=alpha, i=i + 1, H=H), open(tmp, "wb")); os.replace(tmp, CKP)
            if not acc and alpha < AMIN:
                log("step size below alpha_min -> converged/stalled"); break
            if si >= 1.0:
                log("SI = 1 reached -> stop"); break
        ib = int(np.argmin(H["loss"]))
        R["history"] = H
        u_best = to_u(x)
        si_b, acts_b = obj["hard_si"](m)
        R["best"] = dict(iter=ib, loss=float(H["loss"][-1]), si=si_b, ft=fire(acts_b)[0], fnt=fire(acts_b)[1],
                         charge=WL.charge_stats(u_best, dt))
        R["final"] = dict(iter=len(H["loss"]) - 1, loss=H["loss"][-1], si=H["si"][-1], ft=H["ft"][-1], fnt=H["fnt"][-1])
        R["max_si_traj"] = dict(si=float(max(H["si"])), iter=int(np.argmax(H["si"])))
        R["s_per_step_median"] = float(np.median(H["t_vg"][1:] if len(H["t_vg"]) > 2 else H["t_vg"]))
        R["n_accepted"] = int(sum(H["accepted"][1:]))
        if not WAVE:
            R["best"]["amps_mA"] = np.asarray(x).tolist()
        np.save(f"{RES}/{UNIT}__u_best.npy", u_best)
    elif ARM == "wave_free":
        from jaxfibers.optim.optimizer import run_waveform_optimization
        t0 = time.time()
        res = run_waveform_optimization(
            fiber_statics_batch=seed_in["fs_batch"], state0_batch=seed_in["s0_batch"],
            Ve_unit=jnp.asarray(seed_in["Ve_unit"], jnp.float64),
            node_indices=seed_in["node_indices"], target_mask=seed_in["target_mask"],
            weights=seed_in["weights"], dt=dt, T=T, n_steps=ITERS, lr=LR_WAVE,
            u_init=u0, u_clip=(-2.0, 2.0), early_stop_si=1.0, early_stop_patience=0,
            verbose=True)
        wall = time.time() - t0
        u_best = np.asarray(res["u"])
        Lb, mb = obj["fwd"](u_best); sib, actsb = obj["hard_si"](mb)
        R["history"] = dict(loss=res["history"]["loss"], si=res["history"]["si"])
        R["best"] = dict(iter=int(res["best_iter"]), loss=Lb, si=sib, si_library=res["best_si"],
                         ft=fire(actsb)[0], fnt=fire(actsb)[1], charge=WL.charge_stats(u_best, dt))
        R["wall_total_opt_s"] = wall
        R["s_per_step_incl_compile"] = wall / max(len(res["history"]["loss"]), 1)
        np.save(f"{RES}/{UNIT}__u_best.npy", u_best)
    else:
        if ARM == "wave_bal":
            x0 = u0.copy(); lr = LR_WAVE
            to_u = lambda x: x
        elif ARM == "rect_cont":
            x0 = amps.copy(); lr = LR_RECT
            to_u = lambda x: x[:, None] * pulse[None, :]
        else:
            raise ValueError(ARM)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
        if os.path.exists(CKP):
            st = pickle.load(open(CKP, "rb"))
            x, ostate, i0, H, best = st["x"], st["ostate"], st["i"], st["H"], st["best"]
            R["resumed_from_iter"] = i0
            log("resume at iter", i0)
        else:
            x = x0; ostate = opt.init(jnp.asarray(x0)); i0 = 0
            H = dict(loss=[], si=[], ft=[], fnt=[], wall=[], peak=[], qnet_max=[], qabs=[])
            best = dict(loss=np.inf, iter=-1, x=x0)
        P = jnp.asarray(pulse)
        for i in range(i0, ITERS + 1):          # ITERS updates, ITERS+1 evaluations
            t0 = time.time()
            u = to_u(x)
            L, gu, m = obj["vg"](u)
            si, acts = obj["hard_si"](m)
            ft, fnt = fire(acts)
            cs = WL.charge_stats(u, dt)
            H["loss"].append(L); H["si"].append(si); H["ft"].append(ft); H["fnt"].append(fnt)
            H["peak"].append(cs["peak_contact_mA"]); H["qnet_max"].append(cs["q_net_max_abs_uC"])
            H["qabs"].append(cs["q_abs_total_uC"])
            if L < best["loss"]:
                best = dict(loss=L, iter=i, x=np.array(x), si=si, ft=ft, fnt=fnt)
            if i < ITERS:
                g = gu if ARM == "wave_bal" else (jnp.asarray(gu) @ P)
                upd, ostate = opt.update(g, ostate)
                xn = np.asarray(optax.apply_updates(jnp.asarray(x), upd))
                x = project(xn) if ARM == "wave_bal" else np.clip(xn, -2.0, 2.0)
            H["wall"].append(time.time() - t0)
            if i % 5 == 0 or i == ITERS:
                log(f"it {i} loss {L:.5f} SI {si:+.3f} ft {ft:.3f} fnt {fnt:.3f} "
                    f"peak {cs['peak_contact_mA']:.3f} qnet {cs['q_net_max_abs_uC']:.2e} "
                    f"dt {H['wall'][-1]:.1f}s best {best['loss']:.5f}@{best['iter']}")
            if (i % CKPT_EVERY == 0) or i == ITERS:
                tmp = CKP + ".tmp"
                pickle.dump(dict(x=np.asarray(x), ostate=jax.tree_util.tree_map(np.asarray, ostate), i=i + 1, H=H, best=best), open(tmp, "wb"))
                os.replace(tmp, CKP)
            if SAVE_U_EVERY and i % SAVE_U_EVERY == 0:
                np.save(f"{RES}/{UNIT}__u_it{i:04d}.npy", to_u(x))
            if si >= 1.0:
                log("SI = 1 reached -> stop"); break
        u_best = to_u(best["x"])
        R["history"] = H
        R["best"] = dict(iter=best["iter"], loss=best["loss"], si=best["si"], ft=best["ft"],
                         fnt=best["fnt"], charge=WL.charge_stats(u_best, dt))
        R["final"] = dict(iter=len(H["loss"]) - 1, loss=H["loss"][-1], si=H["si"][-1],
                          ft=H["ft"][-1], fnt=H["fnt"][-1])
        R["max_si_traj"] = dict(si=float(max(H["si"])), iter=int(np.argmax(H["si"])))
        w = np.asarray(H["wall"][2:]) if len(H["wall"]) > 3 else np.asarray(H["wall"])
        R["s_per_step_median"] = float(np.median(w))
        R["s_per_step_first"] = float(H["wall"][0])
        if ARM == "rect_cont":
            R["best"]["amps_mA"] = np.asarray(best["x"]).tolist()
        np.save(f"{RES}/{UNIT}__u_best.npy", u_best)

    # forward timing at this population (for the FD-equivalent cost estimate)
    tf = []
    for _ in range(3):
        t0 = time.time(); obj["fwd"](u0); tf.append(time.time() - t0)
    R["t_forward_s"] = tf
    R["t_forward_median_s"] = float(np.median(tf))
    R["fd_forward_passes_per_step"] = K * T + 1
    R["fd_est_s_per_step"] = float(np.median(tf)) * (K * T + 1)
    R["mem"] = WL.gpu_mem()
    R["unit_wall_s"] = time.time() - T0
    R["status"] = "ok"
    WL.dump(OUT, R)
    log("DONE", R["best"]["si"], "in", f"{R['unit_wall_s']:.0f}s")
except SystemExit:
    raise
except Exception:
    traceback.print_exc()
    sys.exit(1)
