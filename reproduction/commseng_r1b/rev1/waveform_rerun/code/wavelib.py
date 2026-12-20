"""rev1 waveform_demo -- shared helpers (runs inside jaxfibers.sqsh).

Loads one (nerve, target-seed) exactly as the paper driver does
(experiments_v2/selectivity_sweep_duke.py, frozen cohort env), and exposes

  * the IDENTICAL differentiable waveform objective used by
    jaxfibers.optim.optimizer.run_waveform_optimization
    (Ve = einsum(-u, Ve_unit) -> batch_integrate_m_max [per-step jax.checkpoint]
     -> optimizer.activation_proxy_batch [soft T from env] -> optimizer.wq_loss
     with the cohort's class-balanced weights),
    optionally evaluated in fibre chunks with gradient accumulation (the loss is
    a weighted SUM over fibres, so chunking is exact);
  * the cohort's hard SI evaluator (losses.activation_proxy_batch, threshold 0.5,
    identical to selectivity_sweep_duke._eval_amps_on_dense).

Nothing here modifies the repository; outputs go to rev1/waveform_demo.
"""
from __future__ import annotations

import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json
import os
import sys

ROOT = _ARCHIVE_ROOT
TRACK_DIR = f"{ROOT}/rev1/waveform_rerun"
PAPER_ROOT = f"{ROOT}/outputs/duke_sweeps_fixed"


def setup_env(nerve: str, seed: int):
    os.environ.update(
        DUKE_SAMPLE_DIR=f"{ROOT}/duke_Ves/{nerve}",
        SEED_START=str(seed), SEED_END=str(seed + 1),
        MAX_FIBERS="0", SUBSAMPLE_SEED="0",
        DUKE_SWEEP_ROOT=f"{TRACK_DIR}/scratch_driver_out",
        JAXLEY_FIBERS_OUTPUT_DIR=f"{TRACK_DIR}/scratch_driver_out/{nerve}",
        SPARSE_SAMPLING_SWEEP="false", WAVEFORM_OPT_ENABLED="false",
    )
    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)


def load_unit(nerve: str, seed: int, verbose=True):
    """Return (sw module, seed_in, paper_json, checks dict)."""
    setup_env(nerve, seed)
    import numpy as np
    import experiments_v2.selectivity_sweep_duke as sw
    duke = sw.load_duke_sample(
        sw.SAMPLE_PATH, fiber_diam_um=sw.FIBER_DIAMETER_UM, n_nodes=sw.N_NODES,
        max_fibers=None, subsample_seed=sw.SUBSAMPLE_SEED,
        diam_cv=sw.FIBER_DIAM_CV, diam_seed=sw.FIBER_DIAM_SEED, verbose=verbose)
    seed_in = sw._build_seed(duke, seed, verbose=verbose)
    paper = json.load(open(f"{PAPER_ROOT}/{nerve}/data_seed_{seed:04d}.json"))
    ci = seed_in["cluster_info"]
    checks = dict(
        target_ids=[int(t) for t in ci["target_ids"]],
        target_match=(sorted(int(t) for t in ci["target_ids"])
                      == sorted(int(t) for t in paper["cluster"]["target_ids"])),
        n_fibers=int(seed_in["nerve"].n_fibers),
        n_target=int(np.asarray(seed_in["target_mask"]).sum()),
        pulse_shape=sw.PULSE_SHAPE, pw_ms=sw.PW_MS, asym=sw.ASYM_RATIO,
        dt=sw.DT, t_stop=sw.T_STOP, T=int(seed_in["N_STEPS"]),
        soft_T=float(os.environ.get("JAXLEY_FIBERS_SOFT_TEMPERATURE", "0")),
        paper_pulse_shape=paper.get("pulse_shape"), paper_pw=paper.get("pulse_pw_ms"),
    )
    return sw, seed_in, paper, checks


def make_objective(seed_in, chunk: int = 0):
    """Return dict of callables on u[K,T] (mA):
       vg(u)   -> (loss, grad, m_max_full)      exact autodiff, chunked if chunk>0
       fwd(u)  -> (loss, m_max_full)            forward only
       hard_si(m_max) -> (SI, acts)             cohort definition
    """
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jaxfibers.stim.batch_solve import batch_integrate_m_max, FiberStatics
    from jaxfibers.optim import optimizer as O
    from jaxfibers.optim.losses import activation_proxy_batch as hard_proxy, selectivity_index

    Ve = jnp.asarray(seed_in["Ve_unit"], jnp.float64)          # [K, N, n_comp]
    K, N, ncomp = Ve.shape
    fs = seed_in["fs_batch"]; s0 = seed_in["s0_batch"]
    nidx = jnp.asarray(seed_in["node_indices"], jnp.int32)
    tgt = jnp.asarray(seed_in["target_mask"], jnp.float64)
    w = jnp.asarray(seed_in["weights"], jnp.float64)
    dt = float(os.environ.get("DT", "0.005"))
    tmask = np.asarray(seed_in["target_mask"], bool)

    def _loss_part(u, fs_c, s0_c, Ve_c, nidx_c, tgt_c, w_c):
        Ve_seq = jnp.einsum("kt,kfn->ftn", -u, Ve_c)
        m_max = batch_integrate_m_max(fs_c, s0_c, Ve_seq, dt)
        acts = O.activation_proxy_batch(m_max, nidx_c)
        return O.wq_loss(acts, tgt_c, w_c), m_max

    vg_part = jax.jit(jax.value_and_grad(_loss_part, has_aux=True))
    fwd_part = jax.jit(_loss_part)

    if chunk <= 0 or chunk >= N:
        chunks = [(np.arange(N), N)]
    else:
        nc = int(np.ceil(N / chunk))
        chunks = []
        for c in range(nc):
            idx = np.arange(c * chunk, min((c + 1) * chunk, N))
            nreal = len(idx)
            if nreal < chunk:   # pad with copies of fibre 0 at weight 0 (exact)
                idx = np.concatenate([idx, np.zeros(chunk - nreal, int)])
            chunks.append((idx, nreal))

    def _slice(idx, nreal):
        j = jnp.asarray(idx)
        fs_c = FiberStatics(*[f[j] for f in fs])
        s0_c = tuple(s[j] for s in s0)
        wc = w[j]
        if nreal < len(idx):
            wc = wc.at[nreal:].set(0.0)
        return fs_c, s0_c, Ve[:, j, :], nidx[j], tgt[j], wc

    sliced = [(_slice(i, n), n) for i, n in chunks]

    def vg(u):
        u = jnp.asarray(u, jnp.float64)
        L = 0.0; g = jnp.zeros_like(u); ms = []
        for args, nreal in sliced:
            (l, m), gg = vg_part(u, *args)
            L = L + l; g = g + gg; ms.append(m[:nreal])
        g = jax.block_until_ready(g)
        return float(L), g, jnp.concatenate(ms, 0)

    def fwd(u):
        u = jnp.asarray(u, jnp.float64)
        L = 0.0; ms = []
        for args, nreal in sliced:
            l, m = fwd_part(u, *args)
            L = L + l; ms.append(m[:nreal])
        m = jax.block_until_ready(jnp.concatenate(ms, 0))
        return float(L), m

    def hard_si(m_max):
        acts = np.asarray(hard_proxy(m_max, nidx))
        return float(selectivity_index(acts, tmask)), acts

    return dict(vg=vg, fwd=fwd, hard_si=hard_si, K=K, N=N, ncomp=ncomp,
                n_chunks=len(chunks), chunk=chunk)


def gpu_mem():
    try:
        import jax
        st = jax.devices()[0].memory_stats() or {}
        return dict(peak_GB=float(st.get("peak_bytes_in_use", 0)) / 1e9,
                    limit_GB=float(st.get("bytes_limit", 0)) / 1e9)
    except Exception:
        return {}


def charge_stats(u, dt):
    """Per-contact charge bookkeeping. u in mA, dt in ms -> charge in uC (mA*ms)."""
    import numpy as np
    u = np.asarray(u, float)
    pos = np.clip(u, 0, None).sum(1) * dt
    neg = np.clip(u, None, 0).sum(1) * dt
    net = u.sum(1) * dt
    return dict(
        q_pos_uC=pos.tolist(), q_neg_uC=neg.tolist(), q_net_uC=net.tolist(),
        q_abs_total_uC=float(np.abs(u).sum() * dt),
        q_pos_total_uC=float(pos.sum()), q_neg_total_uC=float(neg.sum()),
        q_net_max_abs_uC=float(np.abs(net).max()),
        peak_contact_mA=float(np.abs(u).max()),
        peak_total_mA=float(np.abs(u).sum(0).max()),     # max_t sum_k |u_k(t)|
        energy_mA2ms=float((u ** 2).sum() * dt),          # unit-resistance energy proxy
    )


def dump(path, obj):
    import numpy as np
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else
                  (float(o) if isinstance(o, np.generic) else str(o)))
    os.replace(tmp, path)
