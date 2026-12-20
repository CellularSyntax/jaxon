#!/usr/bin/env python
"""rev1 waveform_demo -- timing benchmark (forward + gradient) on one unit.

(a) library objective (Ve_seq materialised, batch_integrate_m_max) at N=1000:
    forward and value_and_grad wall-clock;
(b) forward throughput when more fibre-simulations are packed into one pass
    (fibres tiled x2, x4, x13) -> best-case cost of one FD forward if K*T
    perturbations were packed (lower bound for the FD estimate);
(c) an algebraically identical variant that forms Ve(t) = -sum_k u_k(t) Ve_k
    inside the scan step (no [N,T,n_comp] tensor); checked against (a) for
    loss/gradient equality and timed.
Writes results/bench/<tag>.json
"""
import os, sys, time, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wavelib as WL
sys.path.insert(0, WL.ROOT)

NERVE = os.environ.get("BENCH_NERVE", "human_sub-54_sam-2")
SEED = int(os.environ.get("BENCH_SEED", "0"))
TILES = [int(x) for x in os.environ.get("BENCH_TILES", "1:2:4:13").split(":")]
OUTD = f"{WL.TRACK_DIR}/results/bench"; os.makedirs(OUTD, exist_ok=True)
R = dict(nerve=NERVE, seed=SEED, job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename)


def log(*a):
    print(f"[bench {time.strftime('%H:%M:%S')}]", *a, flush=True)


try:
    import numpy as np
    import jax, jax.numpy as jnp
    from jaxley.solver_gate import solve_gate_exponential
    from jaxfibers.stim.batch_solve import batch_integrate_m_max, FiberStatics
    from jaxfibers.stim import batch_solve as BS
    from jaxfibers.stim.extracellular_coupled import _be_step
    from jaxfibers.channels.mrg_axnode import AxnodeMyel
    from jaxfibers.optim import optimizer as O
    dev = str(jax.devices()[0]); R["device"] = dev
    OUT = f"{OUTD}/{NERVE}__s{SEED}__{dev.replace(' ', '_').replace(':', '')}.json"
    sw, seed_in, paper, checks = WL.load_unit(NERVE, SEED, verbose=False)
    dt = sw.DT
    amps = np.asarray(paper["rect"]["amps_mA"], float)
    pulse = np.asarray(seed_in["pulse_mask"], float)
    u0 = jnp.asarray(amps[:, None] * pulse[None, :])
    K, T = u0.shape
    Ve = jnp.asarray(seed_in["Ve_unit"], jnp.float64)
    fs = seed_in["fs_batch"]; s0 = seed_in["s0_batch"]
    nidx = jnp.asarray(seed_in["node_indices"], jnp.int32)
    tgt = jnp.asarray(seed_in["target_mask"], jnp.float64)
    w = jnp.asarray(seed_in["weights"], jnp.float64)
    N = Ve.shape[1]

    def lib_loss(u, fs, s0, Ve, nidx, tgt, w):
        Ve_seq = jnp.einsum("kt,kfn->ftn", -u, Ve)
        m = batch_integrate_m_max(fs, s0, Ve_seq, dt)
        return O.wq_loss(O.activation_proxy_batch(m, nidx), tgt, w)

    # (c) in-scan field variant: same step as batch_solve._integrate_one_fiber_m_max
    def one_fiber(fs1, st0, Vek, u):
        n = fs1.is_node.shape[0]
        uprev = jnp.concatenate([jnp.zeros((K, 1)), u[:, :-1]], axis=1)

        @jax.checkpoint
        def step(carry, s):
            Vi, Vp, st, m_max = carry
            M, H, MP, S = st
            Vm = Vi - Vp
            (a_m, b_m), (a_h, b_h), (a_mp, b_mp), (a_s, b_s) = AxnodeMyel._alpha_beta(Vm, BS._CELSIUS)
            M2 = solve_gate_exponential(M, dt, a_m, b_m)
            H2 = solve_gate_exponential(H, dt, a_h, b_h)
            MP2 = solve_gate_exponential(MP, dt, a_mp, b_mp)
            S2 = solve_gate_exponential(S, dt, a_s, b_s)
            g_na = BS._GNABAR * M2 ** 3 * H2
            g_nap = BS._GNAPBAR * MP2 ** 3
            g_k = BS._GKBAR * S2
            A_in = fs1.A_in_cm2
            g_pas_us = fs1.g_pas * A_in * 1e6
            g_node = (g_na + g_nap + g_k + BS._GL) * A_in * 1e6
            i_node = ((g_na + g_nap) * (Vm - BS._ENA) + g_k * (Vm - BS._EK) + BS._GL * (Vm - BS._EL)) * A_in * 1e6
            i_pas = g_pas_us * (Vm - BS.V_REST)
            g_eff = jnp.where(fs1.is_node, g_node, g_pas_us)
            i_ion = jnp.where(fs1.is_node, i_node, i_pas)
            ve_s = -(u[:, s] @ Vek); ve_p = -(uprev[:, s] @ Vek)
            Vi2, Vp2 = _be_step(Vi, Vp, ve_s, ve_p, g_eff, i_ion, fs1.Cm_dt, fs1.Cmy_dt, fs1.gmy,
                                fs1.Gi_diag, fs1.Gp_diag, fs1.Up, fs1.Low, fs1.is_node)
            return (Vi2, Vp2, (M2, H2, MP2, S2), jnp.maximum(m_max, M2)), None

        Vi0 = jnp.full(n, BS.V_REST, dtype=jnp.float64)
        (_, _, _, mf), _ = jax.lax.scan(step, (Vi0, jnp.zeros(n), st0, jnp.zeros(n)), jnp.arange(T))
        return mf

    def fast_loss(u, fs, s0, Ve, nidx, tgt, w):
        m = jax.vmap(lambda f, s, v: one_fiber(f, s, v, u))(fs, s0, jnp.swapaxes(Ve, 0, 1))
        return O.wq_loss(O.activation_proxy_batch(m, nidx), tgt, w)

    def timeit(f, *a, n=2):
        t0 = time.time(); jax.block_until_ready(f(*a)); tc = time.time() - t0
        ts = []
        for _ in range(n):
            t0 = time.time(); jax.block_until_ready(f(*a)); ts.append(time.time() - t0)
        return tc, ts

    def save():
        WL.dump(OUT, R)

    # (a)/(b) library forward at tiled batch sizes
    R["fwd_tiles"] = []
    lf = jax.jit(lib_loss)
    for tl in TILES:
        try:
            idx = jnp.asarray(np.tile(np.arange(N), tl))
            args = (FiberStatics(*[f[idx] for f in fs]), tuple(s[idx] for s in s0), Ve[:, idx, :], nidx[idx], tgt[idx], w[idx] / tl)
            tc, ts = timeit(lf, u0, *args)
            R["fwd_tiles"].append(dict(tile=tl, n_sims=N * tl, compile_s=tc, fwd_s=ts, s_per_1000=float(np.median(ts)) / tl, mem=WL.gpu_mem()))
            log(R["fwd_tiles"][-1]); save()
            del args
        except Exception as e:
            R["fwd_tiles"].append(dict(tile=tl, err=str(e)[:200])); log("tile", tl, "failed"); save(); break
    args = (fs, s0, Ve, nidx, tgt, w)
    # (c) fast variant: equality + timing (forward + grad)
    ff = jax.jit(fast_loss)
    tc, ts = timeit(ff, u0, *args)
    L_lib = float(lf(u0, *args)); L_fast = float(ff(u0, *args))
    R["fast_fwd"] = dict(compile_s=tc, fwd_s=ts, loss_lib=L_lib, loss_fast=L_fast, abs_diff=abs(L_lib - L_fast))
    log(R["fast_fwd"]); save()
    gf = jax.jit(jax.grad(fast_loss))
    tc, ts = timeit(gf, u0, *args, n=2)
    g_fast = np.asarray(gf(u0, *args))
    R["fast_grad"] = dict(compile_s=tc, grad_s=ts, mem=WL.gpu_mem())
    log(R["fast_grad"]); save()
    try:
        gl = jax.jit(jax.grad(lib_loss))
        tc, ts = timeit(gl, u0, *args, n=1)
        g_lib = np.asarray(gl(u0, *args))
        R["lib_grad"] = dict(compile_s=tc, grad_s=ts, max_abs_diff=float(np.abs(g_lib - g_fast).max()),
                             rel=float(np.abs(g_lib - g_fast).max() / np.abs(g_lib).max()), mem=WL.gpu_mem())
    except Exception as e:
        R["lib_grad"] = dict(err=str(e)[:300])
    log(R["lib_grad"]); R["status"] = "ok"; save()
except Exception:
    R["status"] = "error"; R["traceback"] = traceback.format_exc()
    try:
        WL.dump(f"{OUTD}/{NERVE}__s{SEED}__error.json", R)
    except Exception:
        pass
    traceback.print_exc(); sys.exit(1)
