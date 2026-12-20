#!/usr/bin/env python
"""rev1 n10k track -- run ONE unit.

Unit ids:
    N10k__{nerve}__s{seed}   dense Adam-FD re-optimisation on the ~10,000-fibre
                             population with INTERPOLATED lead fields
                             (rev1/n10k/bundles/N10k/<nerve>), plus the driver's
                             sparse sweep redrawn from that population, plus the
                             paper's N=1000 dense + sparse designs re-scored on it.
    LOO__{nerve}__s{seed}    SI-level validation of the interpolation: the paper's
                             ~1000 stored fibres, each with its LEAVE-ONE-OUT
                             interpolated field (bundles/LOO/<nerve>); full driver
                             (dense + sparse sweep) + paper designs re-scored.
    SMOKE__{nerve}__s{seed}  memory/timing probe on the N10k bundle (no driver run).

Calls the UNCHANGED paper driver experiments_v2/selectivity_sweep_duke.py (imported,
then main()).  In-memory patches only:
  1. select_random_cluster_targets is evaluated on the ORIGINAL golgi bundle's
     fascicle ids so target_ids/window are by construction the paper's.
  2. load_duke_sample memoised.
  3. memory: the two forward-only helpers that build a full [F, T, n_comp] Ve tensor
     (_eval_amps_on_dense, the probe's _fwd in _magnitude_probe) are replaced by the
     algebraically identical factorised form Ve(t) = pulse(t) * Ve_comb (the solver's
     own batch_integrate_m_max_fd), and the packed FD forward pass is chunked over
     fibre-configs with lax.map when N_FIB_CHUNK > 0.  Equivalence with the original
     code is checked on the original N=1000 population in every unit.
Exit codes: 0 ok, 42 target mismatch, 43 environment / equivalence check failed.
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json
import os
import sys
import time
import traceback

T_START = time.time()
UNIT = sys.argv[1]
TAG, NERVE, S = UNIT.split("__")
SEED = int(S[1:])
ROOT = _ARCHIVE_ROOT
TR = f"{ROOT}/rev1/n10k"
PAPER_DIR = f"{ROOT}/outputs/duke_sweeps_fixed/{NERVE}"
ORIG_BUNDLE = f"{ROOT}/duke_Ves/{NERVE}"
BUNDLE = {"N10k": f"{TR}/bundles/N10k/{NERVE}", "SMOKE": f"{TR}/bundles/N10k/{NERVE}",
          "LOO": f"{TR}/bundles/LOO/{NERVE}"}[TAG]
OUTROOT = {"N10k": f"{TR}/outputs/N10k", "LOO": f"{TR}/outputs/LOO1000",
           "SMOKE": f"{TR}/outputs/smoke"}[TAG]

os.environ.update(DUKE_SAMPLE_DIR=BUNDLE, SEED_START=str(SEED), SEED_END=str(SEED + 1),
                  MAX_FIBERS="0", SUBSAMPLE_SEED="0", DUKE_SWEEP_ROOT=OUTROOT,
                  SPARSE_SAMPLING_SWEEP="true")
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import experiments_v2.selectivity_sweep_duke as sw  # noqa: E402
import jaxfibers.optim.optimizer as OPT  # noqa: E402
from jaxfibers.stim import batch_solve as BS  # noqa: E402

OUT_DIR = f"{OUTROOT}/{NERVE}"
os.makedirs(OUT_DIR, exist_ok=True)
EXTRAS = f"{OUT_DIR}/rev1_extras_seed_{SEED:04d}.json"


def dump(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def gpu_mem():
    try:
        st = jax.devices()[0].memory_stats() or {}
        return dict(peak_GB=st.get("peak_bytes_in_use", 0) / 1e9, limit_GB=st.get("bytes_limit", 0) / 1e9,
                    in_use_GB=st.get("bytes_in_use", 0) / 1e9)
    except Exception as e:  # pragma: no cover
        return dict(err=str(e))


extras = dict(unit=UNIT, nerve=NERVE, seed=SEED, tag=TAG, bundle=BUNDLE,
              slurm_job=os.environ.get("SLURM_JOB_ID"), worker=os.environ.get("WORKER_ID"),
              host=os.uname().nodename, jax_devices=[str(d) for d in jax.devices()],
              cfg={k: getattr(sw, k) for k in ["PULSE_SHAPE", "PW_MS", "ASYM_RATIO", "DELAY_MS", "DT", "T_STOP",
                                                "FIBER_DIAMETER_UM", "N_NODES", "N_OPT_RECT", "RECT_OPTIMIZER",
                                                "SPARSE_N_PER_FASCICLE_LIST", "SPARSE_SWEEP_RNG_SEED",
                                                "EARLY_STOP_SI", "SMART_INIT_ENABLED", "FD_EPS_SMART_MA",
                                                "ADAM_LR_MA", "CLUSTER_N_MIN_TARGET", "FEM_Z_STD_MIN"]})

# ── chunk size (fibre-configs per lax.map chunk) ──────────────────────────
_lim = gpu_mem().get("limit_GB", 0) or 40.0
_auto = int(max(8000, min(140000, (_lim - 6.0) * 1e9 / float(os.environ.get("BYTES_PER_FIBCFG", "250000")))))
CHUNK = int(os.environ.get("N_FIB_CHUNK", _auto))
extras["fd_chunk"] = CHUNK
extras["gpu_limit_GB"] = _lim

# ── patches ─────────────────────────────────────────────────────────────
FULL_FASC_ID = np.asarray(json.load(open(f"{ORIG_BUNDLE}/nerve_xsec.json"))["fibers"]["fascicle"], dtype=int)
_orig_select = sw.select_random_cluster_targets


def _select_on_full(fasc_meta, fasc_id, nerve_outline_xy_um, **kw):
    clusters = _orig_select(fasc_meta, FULL_FASC_ID, nerve_outline_xy_um, **kw)
    sub = np.asarray(fasc_id, dtype=int)
    out = []
    for c in clusters:
        c = dict(c)
        c["n_target_fibers_full"] = int(c.get("n_target_fibers", 0))
        c["n_target_fibers"] = int(np.isin(sub, list(c["target_ids"])).sum()) if c["target_ids"] else 0
        out.append(c)
    return out


sw.select_random_cluster_targets = _select_on_full
_orig_load = sw.load_duke_sample
_cache = {}


def _cached_load(sample_path, **kw):
    key = (str(sample_path), kw.get("max_fibers"), kw.get("subsample_seed"), kw.get("fiber_diam_um"),
           kw.get("n_nodes"), kw.get("diam_cv"), kw.get("diam_seed"))
    if key not in _cache:
        _cache[key] = _orig_load(sample_path, **kw)
    return _cache[key]


sw.load_duke_sample = _cached_load
LOAD_KW = dict(fiber_diam_um=sw.FIBER_DIAMETER_UM, n_nodes=sw.N_NODES, max_fibers=None,
               subsample_seed=sw.SUBSAMPLE_SEED, diam_cv=sw.FIBER_DIAM_CV, diam_seed=sw.FIBER_DIAM_SEED, verbose=True)

_orig_fd = BS.batch_integrate_m_max_fd


def chunked_fd(fs, s0, vc, pulse, pulse_prev, dt):
    n = vc.shape[0]
    if CHUNK <= 0 or n <= CHUNK:
        return _orig_fd(fs, s0, vc, pulse, pulse_prev, dt)
    nch = -(-n // CHUNK)
    C = -(-n // nch)
    pad = nch * C - n

    def rs(x):
        if pad:
            x = jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)], 0)
        return x.reshape((nch, C) + x.shape[1:])
    xs = (jax.tree_util.tree_map(rs, fs), jax.tree_util.tree_map(rs, s0), rs(vc))
    out = jax.lax.map(lambda a: _orig_fd(a[0], a[1], a[2], pulse, pulse_prev, dt), xs)
    return out.reshape((nch * C,) + out.shape[2:])[:n]


OPT.batch_integrate_m_max_fd = chunked_fd   # used inside run_rect_optimization._step (global lookup at trace)


@jax.jit
def _fwd_core(amps, fs_batch, s0_batch, Ve_unit_j, pulse_j, node_idx_j):
    pulse_prev = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), pulse_j[:-1]])
    Ve_comb = jnp.einsum("k,kfn->fn", -amps, Ve_unit_j)
    m_max = chunked_fd(fs_batch, s0_batch, Ve_comb, pulse_j, pulse_prev, _DT)
    return OPT.activation_proxy_batch(m_max, node_idx_j)


_DT = float(sw.DT)


def _make_fwd(fs_batch, s0_batch, Ve_unit_j, pulse_j, node_idx_j, dt):
    assert abs(float(dt) - _DT) < 1e-15
    args = (fs_batch, s0_batch, jnp.asarray(Ve_unit_j), jnp.asarray(pulse_j), jnp.asarray(node_idx_j))
    return lambda amps: _fwd_core(amps, *args)


_fwd_cache = {}


def _eval_amps_on_dense_eff(amps_mA, seed_in, dt):
    key = id(seed_in["fs_batch"])
    if key not in _fwd_cache:
        _fwd_cache.clear()
        _fwd_cache[key] = _make_fwd(seed_in["fs_batch"], seed_in["s0_batch"],
                                    jnp.asarray(seed_in["Ve_unit"], dtype=jnp.float64),
                                    jnp.asarray(seed_in["pulse_mask"], dtype=jnp.float64),
                                    jnp.asarray(seed_in["node_indices"], dtype=jnp.int32), dt)
    acts = np.asarray(_fwd_cache[key](jnp.asarray(amps_mA, dtype=jnp.float64)))
    return float(sw.selectivity_index(acts, seed_in["target_mask"])), acts


_orig_eval = sw._eval_amps_on_dense
_orig_probe = sw._magnitude_probe


def _magnitude_probe_eff(spatial_patterns, probe_mags_mA, target_mask, fs_batch, s0_batch, Ve_unit_j,
                         pulse_mask_j, node_idx_j, dt, label="", verbose=True):
    """Verbatim logic of sw._magnitude_probe; only _fwd uses the factorised solver."""
    _fwd = _make_fwd(fs_batch, s0_batch, Ve_unit_j, pulse_mask_j, node_idx_j, dt)
    tm = np.asarray(target_mask, dtype=bool)
    n_t, n_off = int(tm.sum()), int((~tm).sum())
    unique_abs = sorted({abs(float(m)) for m in probe_mags_mA})
    signed_mags = []
    for m_abs in unique_abs:
        signed_mags.extend([-m_abs, +m_abs])
    active = {k: p for k, p in spatial_patterns.items() if np.any(np.asarray(p) != 0)}
    best_score, best_mag = -float("inf"), float(signed_mags[0]) if signed_mags else 0.0
    best_name = next(iter(active.keys())) if active else "none"
    best_amps = best_acts = None
    hist = []
    for name, pat in active.items():
        for mag in signed_mags:
            amps_vec = float(mag) * np.asarray(pat, dtype=np.float64)
            t0 = time.time()
            acts_np = np.asarray(_fwd(jnp.asarray(amps_vec, dtype=jnp.float64)))
            fired = acts_np > 0.5
            nft, nfn = int(np.sum(fired & tm)), int(np.sum(fired & ~tm))
            score = nft / max(n_t, 1) - nfn / max(n_off, 1)
            hist.append(dict(pattern_name=name, mag_mA=float(mag), amps_vec=amps_vec.tolist(), n_fired_target=nft,
                             n_fired_off=nfn, target_frac=nft / max(n_t, 1), off_frac=nfn / max(n_off, 1),
                             score=float(score), wall_ms=(time.time() - t0) * 1e3))
            if verbose:
                print(f"  probe '{name}' mag={mag:+.3f} fired={nft}/{n_t}t+{nfn}/{n_off}nt score={score:+.3f}", flush=True)
            if score > best_score:
                best_score, best_mag, best_name, best_amps, best_acts = score, float(mag), name, amps_vec.copy(), acts_np
    if verbose:
        print(f"{label} Probe winner: pattern='{best_name}' mag={best_mag:+.3f} mA score={best_score:+.3f}", flush=True)
    return best_amps, best_mag, float(best_score), best_acts, hist, best_name


sw._eval_amps_on_dense = _eval_amps_on_dense_eff
sw._magnitude_probe = _magnitude_probe_eff


def strat_label(r):
    return "centroid" if r["strategy"] == "centroid" else f"random{int(r['n_per_fascicle'])}"


def rescore(seed_in, amps, fn=None):
    si, acts = (fn or _eval_amps_on_dense_eff)(np.asarray(amps, dtype=float), seed_in, sw.DT)
    return float(si), sw._firing_summary(acts, seed_in["target_mask"]), acts


try:
    paper_d = json.load(open(f"{PAPER_DIR}/data_seed_{SEED:04d}.json"))
    paper_s = json.load(open(f"{PAPER_DIR}/sparse_sampling_seed_{SEED:04d}.json"))
    extras["paper_ref"] = dict(si_dense=paper_d["rect"]["achievable_si"], target_ids=paper_d["cluster"]["target_ids"],
                               window_start_deg=paper_d["cluster"]["window_start_deg"])

    # ── check A: original N=1000 population, paper amps, original vs patched forward ─
    t0 = time.time()
    orig = _orig_load(ORIG_BUNDLE, **LOAD_KW)
    seed_o = sw._build_seed(orig, SEED, verbose=False)
    chk = {}
    si_a, _, acts_a = rescore(seed_o, paper_d["rect"]["amps_mA"], _orig_eval)
    si_b, _, acts_b = rescore(seed_o, paper_d["rect"]["amps_mA"])
    chk["dense"] = dict(paper=paper_d["rect"]["achievable_si"], orig_code=si_a, patched=si_b,
                        max_abs_dacts=float(np.max(np.abs(acts_a - acts_b))))
    for r in paper_s["results"]:
        if r.get("amps_mA") is None:
            continue
        si_t, _, _ = rescore(seed_o, r["amps_mA"])
        chk[strat_label(r)] = dict(paper=r["si_transfer"], patched=si_t)
    maxdiff = max(abs(v["paper"] - v["patched"]) for v in chk.values())
    extras["check_original_population"] = dict(values=chk, max_abs_dSI_vs_paper=maxdiff,
                                               orig_vs_patched_dSI=abs(si_a - si_b), wall_s=time.time() - t0,
                                               mem=gpu_mem())
    print(f"[n10k] {UNIT}: original-population repro max|dSI|={maxdiff:.3g}, orig-vs-patched dSI={abs(si_a-si_b):.3g}, "
          f"max|dacts|={chk['dense']['max_abs_dacts']:.3g}", flush=True)
    del seed_o, orig
    if maxdiff > 0.02 or abs(si_a - si_b) > 0.005:
        extras["fatal"] = "environment / equivalence check failed"
        dump(EXTRAS + ".fatal", extras)
        sys.exit(43)

    # ── the population of this unit ─────────────────────────────────────
    duke = sw.load_duke_sample(sw.SAMPLE_PATH, **LOAD_KW)
    seed_in = sw._build_seed(duke, SEED, verbose=True)
    if seed_in is None:
        extras["fatal"] = "no target"
        dump(EXTRAS + ".fatal", extras)
        sys.exit(42)
    ci = seed_in["cluster_info"]
    match = (sorted(int(t) for t in ci["target_ids"]) == sorted(int(t) for t in paper_d["cluster"]["target_ids"])
             and abs(float(ci["window_start_deg"]) - float(paper_d["cluster"]["window_start_deg"])) < 1e-9)
    extras.update(n_fibers_actual=int(seed_in["nerve"].n_fibers), n_target_actual=int(seed_in["target_mask"].sum()),
                  target_ids=[int(t) for t in ci["target_ids"]], target_match_precheck=bool(match),
                  target_fraction=float(seed_in["target_mask"].mean()))
    print(f"[n10k] {UNIT}: N={extras['n_fibers_actual']} n_target={extras['n_target_actual']} "
          f"target_ids={extras['target_ids']} match={match}", flush=True)
    if not match:
        extras["fatal"] = "target mismatch vs paper"
        dump(EXTRAS + ".fatal", extras)
        sys.exit(42)

    if TAG == "SMOKE":
        t0 = time.time()
        rescore(seed_in, paper_d["rect"]["amps_mA"])
        extras["smoke_eval_first_s"] = time.time() - t0
        t0 = time.time()
        rescore(seed_in, paper_d["rect"]["amps_mA"])
        extras["smoke_eval_s"] = time.time() - t0
        extras["smoke_mem_after_eval"] = gpu_mem()
        extras["smoke_fd"] = []
        for ch in [int(x) for x in os.environ.get("SMOKE_CHUNKS", "26000,65000,0").split(",")]:
            CHUNK = ch
            t0 = time.time()
            try:
                res = OPT.run_rect_optimization(
                    fiber_statics_batch=seed_in["fs_batch"], state0_batch=seed_in["s0_batch"],
                    Ve_unit=seed_in["Ve_unit"], pulse_mask=seed_in["pulse_mask"],
                    node_indices=seed_in["node_indices"], target_mask=seed_in["target_mask"],
                    weights=seed_in["weights"], dt=sw.DT, n_steps=3,
                    amps_init_vector=np.asarray(paper_d["rect"]["amps_mA"]), amp_clip=sw.AMP_CLIP,
                    lr=sw.ADAM_LR_MA, fd_eps=sw.FD_EPS_SMART_MA, early_stop_si=2.0, verbose=True)
                rec = dict(chunk=ch, ok=True, wall_s=time.time() - t0,
                           dt_ms=[float(x) for x in res["history"].get("dt_ms", [])], mem=gpu_mem(),
                           si=[float(x) for x in res["history"].get("si", [])])
            except Exception as e:  # OOM etc.
                rec = dict(chunk=ch, ok=False, err=str(e)[:400], wall_s=time.time() - t0, mem=gpu_mem())
            extras["smoke_fd"].append(rec)
            print(f"[n10k] SMOKE chunk={ch}: {json.dumps(rec)[:600]}", flush=True)
            dump(EXTRAS + ".partial", extras)
        extras["unit_wall_s"] = time.time() - T_START
        dump(EXTRAS, extras)
        for p in ("data", "sparse_sampling"):
            dump(f"{OUT_DIR}/{p}_seed_{SEED:04d}.json", dict(smoke=True))
        print(f"[n10k] SMOKE done {json.dumps({k: extras[k] for k in extras if k.startswith('smoke')})}", flush=True)
        sys.exit(0)

    # ── paper designs re-scored on THIS population (forward passes) ─────
    fixed = {}
    si_n, fs, _ = rescore(seed_in, paper_d["rect"]["amps_mA"])
    fixed["paper_dense_amps"] = dict(si=si_n, si_paper=paper_d["rect"]["achievable_si"], firing=fs)
    for r in paper_s["results"]:
        if r.get("amps_mA") is None:
            fixed[strat_label(r)] = None
            continue
        si_n, fs, _ = rescore(seed_in, r["amps_mA"])
        fixed[strat_label(r)] = dict(si_sparse_paper=r["si"], si_transfer_paper_N1000=r["si_transfer"],
                                     si_transfer_at_N=si_n, firing=fs)
    extras["paper_design_rescored_at_N"] = fixed
    extras["mem_after_rescore"] = gpu_mem()
    dump(EXTRAS + ".partial", extras)
    print(f"[n10k] {UNIT}: paper designs re-scored: " + ", ".join(
        f"{k}={(v['si'] if 'si' in v else v['si_transfer_at_N']):.3f}" for k, v in fixed.items() if v), flush=True)

    # ── the unchanged paper driver ──────────────────────────────────────
    t0 = time.time()
    sw.main()
    extras["driver_wall_s"] = time.time() - t0
    new_d = json.load(open(f"{OUT_DIR}/data_seed_{SEED:04d}.json"))
    new_s = json.load(open(f"{OUT_DIR}/sparse_sampling_seed_{SEED:04d}.json"))
    extras["si_dense_N"] = new_d["rect"]["achievable_si"]
    extras["rect_time_s"] = new_d["rect"]["time_s"]
    extras["rect_n_iters_run"] = len(new_d["rect"]["loss_history"])
    extras["target_match_dense_json"] = sorted(new_d["cluster"]["target_ids"]) == sorted(paper_d["cluster"]["target_ids"])
    extras["target_match_sparse_json"] = sorted(new_s["target_ids"]) == sorted(paper_d["cluster"]["target_ids"])
    extras["sparse_redrawn_at_N"] = {strat_label(r): dict(si=r["si"], si_transfer=r["si_transfer"], n_fibers=r["n_fibers"],
                                                          n_target=r["n_target_fibers"], wall_s=r["wall_s"],
                                                          skipped=r.get("skipped"))
                                     for r in new_s["results"]}
    extras["mem_end"] = gpu_mem()
    extras["unit_wall_s"] = time.time() - T_START
    dump(EXTRAS, extras)
    if os.path.exists(EXTRAS + ".partial"):
        os.remove(EXTRAS + ".partial")
    print(f"[n10k] {UNIT}: DONE in {extras['unit_wall_s']:.0f}s SI_dense={extras['si_dense_N']:.3f}", flush=True)
except SystemExit:
    raise
except Exception:
    traceback.print_exc()
    sys.exit(1)
