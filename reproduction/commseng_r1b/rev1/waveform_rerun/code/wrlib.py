"""rev1 waveform_rerun -- helpers on top of grad_diagnosis/gradlib.py (copied verbatim).

* load_unit2      : wavelib.load_unit + the per-fibre fascicle ids of the duke sample
* start_amps      : the start designs (r0 = paper FD-Adam rect optimum, p1/p2 = Gaussian
                    perturbations of r0 at 25 % of the RMS amplitude, cold = uniform cathodic, same L2 norm as r0)
* thresholds_warm : warm-started per-fibre thresholds along a ray with a precision window
                    (tight bisection only for fibres whose log-threshold lies within
                    max(25 tau, 0.05) of the operating log-scale; others stop at the 0.4 % bracket)
* margin_info     : threshold-cluster structure around the best hard scale
"""
from __future__ import annotations
import os, sys, zlib, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wavelib as WL          # noqa: E402
import gradlib as GL          # noqa: E402

PERT_SIGMA = 0.25
AMP_INIT = -0.08


def load_unit2(nerve, seed, verbose=False):
    WL.setup_env(nerve, seed)
    import experiments_v2.selectivity_sweep_duke as sw
    duke = sw.load_duke_sample(
        sw.SAMPLE_PATH, fiber_diam_um=sw.FIBER_DIAMETER_UM, n_nodes=sw.N_NODES,
        max_fibers=None, subsample_seed=sw.SUBSAMPLE_SEED,
        diam_cv=sw.FIBER_DIAM_CV, diam_seed=sw.FIBER_DIAM_SEED, verbose=verbose)
    seed_in = sw._build_seed(duke, seed, verbose=verbose)
    paper = json.load(open(f"{WL.PAPER_ROOT}/{nerve}/data_seed_{seed:04d}.json"))
    ci = seed_in["cluster_info"]
    checks = dict(target_match=(sorted(int(t) for t in ci["target_ids"])
                                == sorted(int(t) for t in paper["cluster"]["target_ids"])),
                  n_fibers=int(seed_in["nerve"].n_fibers),
                  n_target=int(np.asarray(seed_in["target_mask"]).sum()),
                  pulse_shape=sw.PULSE_SHAPE, pw_ms=sw.PW_MS, asym=sw.ASYM_RATIO,
                  dt=sw.DT, t_stop=sw.T_STOP, T=int(seed_in["N_STEPS"]))
    fasc = np.asarray(duke["fasc_id"]) if "fasc_id" in duke else None
    return sw, seed_in, paper, checks, fasc


def start_amps(paper, nerve, seed, start):
    a0 = np.asarray(paper["rect"]["amps_mA"], float)
    if start == "r0":
        return a0.copy()
    if start == "cold":      # uniform cathodic (sign of AMP_INIT), same L2 norm as r0
        return np.full_like(a0, np.sign(AMP_INIT) * np.linalg.norm(a0) / np.sqrt(len(a0)))
    rng = np.random.default_rng(zlib.crc32(f"{nerve}|{seed}|{start}".encode()))
    rms = np.sqrt(np.mean(a0 ** 2))
    return a0 + PERT_SIGMA * rms * rng.normal(size=a0.shape)


def thresholds_warm(eng, u, theta, status, shift, ls_ref, tau, rtol_in, log=None, win_tau=25.0):
    """Thresholds of all N fibres for shape u, warm-started from the previous ray.

    theta/status : previous thresholds (gradlib conventions; status 2 = no firing up to 10)
    shift        : predicted change of log theta (IFT first order) for status-0 fibres
    ls_ref       : current operating log-scale (precision window centre)
    """
    N = eng.N
    theta = np.asarray(theta, float); status = np.asarray(status, int)
    shift = np.zeros(N) if shift is None else np.asarray(shift, float)
    out_th = theta.copy(); out_st = status.copy()
    X = np.asarray(u, float)[None]
    cold = np.zeros(N, bool)
    i2 = np.where(status == 2)[0]; i1 = np.where(status == 1)[0]
    chk = np.concatenate([i2, i1]).astype(int)
    if len(chk):
        sc = np.concatenate([np.full(len(i2), 10.0), np.full(len(i1), 0.1)])
        me = eng.ends_sims(X, np.zeros(len(chk), int), chk, sc)
        f = eng.fires(me)
        cold[i2[f[:len(i2)]]] = True            # now fires at 10 -> threshold moved into range
        cold[i1[~f[len(i2):]]] = True           # no longer fires at 0.1
    ok = status == 0
    pred = np.where(ok, theta * np.exp(shift), np.nan)
    W = max(win_tau * tau, 0.05)
    inwin = ok & (np.abs(np.log(np.where(ok, pred, 1.0)) - ls_ref) < W)
    fib = np.where(ok | cold)[0]
    warm = np.where(cold[fib], np.nan, pred[fib])
    dl = np.maximum(2e-3, 0.5 * np.abs(shift[fib]))
    rt = np.where(inwin[fib] | cold[fib], rtol_in, 4e-3)
    R = eng.thresholds_sims(X, np.zeros(len(fib), int), fib, warm=warm, warm_delta=dl, rtol=rt, log=log)
    out_th[fib] = R["theta"]; out_st[fib] = R["status"]
    return dict(theta=out_th, status=out_st, sims=R["sims"] + len(chk), wall=R["wall"],
                n_inwin=int(inwin.sum()), n_cold=int(cold.sum()), n_bisect=R["n_bisect"])


def logtheta_for_J(theta, status):
    return np.log(np.where(status == 2, 10.0 * np.e ** 3, theta))


def margin_info(theta, status, tmask, fasc=None, gap_thr=0.01):
    """Cluster structure along a ray at the best hard scale (exact theta-indicator)."""
    th = np.where(status == 2, np.inf, theta)
    sb, sib = GL.best_hard_scale(th, tmask)
    lt = np.log(th)
    below = lt < np.log(sb); above = ~below
    lb = lt[below].max() if below.any() else -np.inf
    la = lt[above].min() if above.any() else np.inf
    gap = float(la - lb)                              # width of the SI-optimal interval (log)
    tf = tmask & below
    t_spread = float(lt[tf].max() - lt[tf].min()) if tf.sum() > 1 else 0.0
    fin = np.isfinite(lt); o = np.argsort(lt[fin]); ls = lt[fin][o]
    cut = np.where(np.diff(ls) > gap_thr)[0]
    lab = np.zeros(len(ls), int); lab[cut + 1] = 1; lab = np.cumsum(lab)
    cl = np.full(len(lt), -1); idxf = np.where(fin)[0][o]; cl[idxf] = lab
    n_cl = int(lab.max() + 1) if len(lab) else 0
    purity = None
    if fasc is not None:
        pur = []; nf = []
        for k in range(n_cl):
            m = cl == k
            _, cnt = np.unique(fasc[m], return_counts=True)
            pur.append(cnt.max() / m.sum()); nf.append(len(cnt))
        purity = dict(mean_cluster_fascicle_purity=float(np.mean(pur)) if pur else None,
                      min_cluster_fascicle_purity=float(np.min(pur)) if pur else None,
                      n_fascicles=int(len(np.unique(fasc))),
                      n_fascicles_target_firing=int(len(np.unique(fasc[tf]))) if tf.any() else 0)
    return dict(s_best=float(sb), si_theta=float(sib), log_gap=gap,
                theta_below=float(np.exp(lb)), theta_above=float(np.exp(la)) if np.isfinite(la) else None,
                target_spread_log=t_spread, n_clusters_1pct=n_cl,
                fire_t=float(tf.sum() / tmask.sum()), fire_o=float((below & ~tmask).sum() / (~tmask).sum()),
                n_status2=int((status == 2).sum()), fascicle=purity)


def tau_schedule(gap, tau_min=0.005, tau_max=0.1):
    t0 = float(np.clip(0.5 * gap, tau_min, tau_max)) if np.isfinite(gap) and gap > 0 else tau_max
    taus = []
    t = t0
    while t > tau_min * 1.0001:
        taus.append(t); t *= 0.5
    taus.append(tau_min)
    return taus
