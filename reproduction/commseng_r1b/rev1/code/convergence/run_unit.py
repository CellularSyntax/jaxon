#!/usr/bin/env python
"""rev1 convergence track -- run ONE (nerve, N, target-seed) unit.

Unit ids:
    N{N}__{nerve}__s{seed}      dense optimisation at a stratified N-fibre
                                 subsample (MAX_FIBERS=N, SUBSAMPLE_SEED=0) +
                                 the driver's sparse sweep scored on that
                                 N-fibre dense population.
    REPRO__{nerve}__s{seed}     dense optimisation at the full ~1000-fibre
                                 population (no sparse sweep) -- checks that the
                                 frozen env + HEAD code reproduce the paper's
                                 outputs/duke_sweeps_fixed result.

Calls the UNCHANGED paper driver experiments_v2/selectivity_sweep_duke.py
(imported as a module, then main()).  Two in-memory patches only:
  1. select_random_cluster_targets is evaluated on the FULL population's
     fascicle ids (nerve_xsec.json) so the target cluster at every N is,
     by construction, the paper's N=1000 cluster (CLUSTER_N_MIN_TARGET stays
     50 and is applied to the full-population fibre counts exactly as in the
     paper).  n_target_fibers in the output is the subsample count; the
     full-population count is kept as n_target_fibers_full.
  2. load_duke_sample is memoised so the pre-checks and main() share one load.
Before the expensive run it verifies (a) target_ids/window == paper and
(b) the paper's own dense + sparse amplitudes re-scored on the full population
reproduce the paper's SI values (environment / pulse-shape check).

Exit codes: 0 ok, 42 target mismatch (deterministic -> not retried),
43 environment reproduction check failed, other = crash.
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
PAPER_DIR = f"{ROOT}/outputs/duke_sweeps_fixed/{NERVE}"
BUNDLE = f"{ROOT}/duke_Ves/{NERVE}"
if TAG == "REPRO":
    N = None
    OUTROOT = f"{ROOT}/outputs/rev1/convergence/repro_N1000"
    SPARSE = False
else:
    N = int(TAG[1:])
    OUTROOT = f"{ROOT}/outputs/rev1/convergence/N{N}"
    SPARSE = True

os.environ.update(
    DUKE_SAMPLE_DIR=BUNDLE,
    SEED_START=str(SEED), SEED_END=str(SEED + 1),
    MAX_FIBERS=str(N or 0), SUBSAMPLE_SEED="0",
    DUKE_SWEEP_ROOT=OUTROOT,
    SPARSE_SAMPLING_SWEEP="true" if SPARSE else "false",
)
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import experiments_v2.selectivity_sweep_duke as sw  # noqa: E402

OUT_DIR = f"{OUTROOT}/{NERVE}"
EXTRAS = f"{OUT_DIR}/rev1_extras_seed_{SEED:04d}.json"
CFG_KEYS = ["PULSE_SHAPE", "PW_MS", "ASYM_RATIO", "DELAY_MS", "DT", "T_STOP",
            "FIBER_DIAMETER_UM", "N_NODES", "FIBER_DIAM_CV", "MAX_FIBERS",
            "SUBSAMPLE_SEED", "SPARSE_SAMPLING_SWEEP", "SPARSE_N_PER_FASCICLE_LIST",
            "SPARSE_SWEEP_RNG_SEED", "RECT_OPTIMIZER", "N_OPT_RECT", "N_RESTARTS_RECT",
            "TARGET_PARADIGM", "CLUSTER_RADIUS_QUANTILE", "CLUSTER_WINDOW_DEG",
            "CLUSTER_N_MIN_TARGET", "CLUSTER_MIN_FASCICLES", "CLUSTER_N_POSITIONS",
            "CLUSTER_RNG_SEED", "FEM_Z_STD_MIN", "EARLY_STOP_SI",
            "SMART_INIT_ENABLED", "WAVEFORM_OPT_ENABLED", "L1_DISCOVERY_ENABLED"]
extras = dict(unit=UNIT, nerve=NERVE, seed=SEED, N_nominal=N, tag=TAG,
              slurm_job=os.environ.get("SLURM_JOB_ID"),
              host=os.uname().nodename,
              cfg={k: (getattr(sw, k) if not isinstance(getattr(sw, k, None), np.generic)
                       else getattr(sw, k).item()) for k in CFG_KEYS if hasattr(sw, k)})
try:
    import jax
    extras["jax_devices"] = [str(d) for d in jax.devices()]
except Exception:  # pragma: no cover
    pass


def dump(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def strat_label(r):
    return "centroid" if r["strategy"] == "centroid" else f"random{int(r['n_per_fascicle'])}"


# ── patches ─────────────────────────────────────────────────────────────
FULL_FASC_ID = np.asarray(json.load(open(f"{BUNDLE}/nerve_xsec.json"))["fibers"]["fascicle"], dtype=int)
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
    key = (str(sample_path), kw.get("max_fibers"), kw.get("subsample_seed"),
           kw.get("fiber_diam_um"), kw.get("n_nodes"), kw.get("diam_cv"), kw.get("diam_seed"))
    if key not in _cache:
        _cache[key] = _orig_load(sample_path, **kw)
    return _cache[key]


sw.load_duke_sample = _cached_load
LOAD_KW = dict(fiber_diam_um=sw.FIBER_DIAMETER_UM, n_nodes=sw.N_NODES,
               max_fibers=(sw.MAX_FIBERS if sw.MAX_FIBERS > 0 else None),
               subsample_seed=sw.SUBSAMPLE_SEED, diam_cv=sw.FIBER_DIAM_CV,
               diam_seed=sw.FIBER_DIAM_SEED, verbose=True)


def rescore(seed_in, amps):
    si, acts = sw._eval_amps_on_dense(np.asarray(amps, dtype=float), seed_in, sw.DT)
    return float(si), sw._firing_summary(acts, seed_in["target_mask"])


try:
    paper_d = json.load(open(f"{PAPER_DIR}/data_seed_{SEED:04d}.json"))
    paper_s_path = f"{PAPER_DIR}/sparse_sampling_seed_{SEED:04d}.json"
    paper_s = json.load(open(paper_s_path)) if os.path.exists(paper_s_path) else None
    extras["paper_ref"] = dict(dir=PAPER_DIR, si_dense=paper_d["rect"]["achievable_si"],
                               target_ids=paper_d["cluster"]["target_ids"],
                               window_start_deg=paper_d["cluster"]["window_start_deg"],
                               pulse_shape=paper_d.get("pulse_shape"),
                               pulse_pw_ms=paper_d.get("pulse_pw_ms"))
    # ── pre-check 1: identical target cluster at this N ────────────────
    duke = sw.load_duke_sample(sw.SAMPLE_PATH, **LOAD_KW)
    seed_in = sw._build_seed(duke, SEED, verbose=True)
    if seed_in is None:
        extras["fatal"] = "no target at this N"
        dump(EXTRAS + ".fatal", extras)
        sys.exit(42)
    ci = seed_in["cluster_info"]
    match = (sorted(int(t) for t in ci["target_ids"]) == sorted(int(t) for t in paper_d["cluster"]["target_ids"])
             and abs(float(ci["window_start_deg"]) - float(paper_d["cluster"]["window_start_deg"])) < 1e-9)
    extras.update(n_fibers_actual=int(seed_in["nerve"].n_fibers),
                  n_target_actual=int(seed_in["target_mask"].sum()),
                  n_target_full=int(ci.get("n_target_fibers_full", -1)),
                  target_ids=[int(t) for t in ci["target_ids"]],
                  window_start_deg=float(ci["window_start_deg"]),
                  target_match_precheck=bool(match),
                  n_fasc_total=len(duke["fasc_meta"]),
                  n_fasc_present=int(len(np.unique(duke["fasc_id"]))))
    print(f"[rev1] {UNIT}: N_actual={extras['n_fibers_actual']} n_target={extras['n_target_actual']} "
          f"target_ids={extras['target_ids']} match={match}", flush=True)
    if not match:
        extras["fatal"] = "target mismatch vs paper"
        dump(EXTRAS + ".fatal", extras)
        sys.exit(42)

    # ── pre-check 2: paper amplitudes re-scored on the FULL population ──
    t0 = time.time()
    if N is None:
        seed_full = seed_in
    else:
        full = _orig_load(sw.SAMPLE_PATH, **{**LOAD_KW, "max_fibers": None})
        seed_full = sw._build_seed(full, SEED, verbose=False)
    repro = {}
    si_f, _ = rescore(seed_full, paper_d["rect"]["amps_mA"])
    repro["dense"] = dict(paper=paper_d["rect"]["achievable_si"], rescored=si_f)
    if paper_s:
        for r in paper_s["results"]:
            if r.get("amps_mA") is None:
                continue
            si_t, _ = rescore(seed_full, r["amps_mA"])
            repro[strat_label(r)] = dict(paper=r["si_transfer"], rescored=si_t)
    maxdiff = max(abs(v["paper"] - v["rescored"]) for v in repro.values() if v["paper"] is not None)
    extras["repro_full_population"] = dict(values=repro, max_abs_diff=maxdiff, wall_s=time.time() - t0)
    print(f"[rev1] {UNIT}: full-population repro max |dSI| = {maxdiff:.3g}", flush=True)
    if N is not None:
        del full, seed_full
    if maxdiff > 0.02:
        extras["fatal"] = "environment reproduction check failed"
        dump(EXTRAS + ".fatal", extras)
        sys.exit(43)

    # ── fixed-design re-scoring on THIS N-fibre population (cheap) ──────
    if N is not None:
        fixed = {}
        si_n, fs = rescore(seed_in, paper_d["rect"]["amps_mA"])
        fixed["paper_dense_amps"] = dict(si=si_n, firing=fs)
        if paper_s:
            for r in paper_s["results"]:
                if r.get("amps_mA") is None:
                    fixed[strat_label(r)] = None
                    continue
                si_n, fs = rescore(seed_in, r["amps_mA"])
                fixed[strat_label(r)] = dict(si_sparse_paper=r["si"], si_transfer_paper_N1000=r["si_transfer"],
                                             si_transfer_at_N=si_n, firing=fs)
        extras["paper_design_rescored_at_N"] = fixed
    dump(EXTRAS + ".partial", extras)

    # ── the unchanged paper driver ──────────────────────────────────────
    t0 = time.time()
    sw.main()
    extras["driver_wall_s"] = time.time() - t0

    # ── post-checks ─────────────────────────────────────────────────────
    new_d = json.load(open(f"{OUT_DIR}/data_seed_{SEED:04d}.json"))
    extras["si_dense_N"] = new_d["rect"]["achievable_si"]
    extras["target_match_dense_json"] = sorted(new_d["cluster"]["target_ids"]) == sorted(paper_d["cluster"]["target_ids"])
    if TAG == "REPRO":
        a_new = np.asarray(new_d["rect"]["amps_mA"]); a_old = np.asarray(paper_d["rect"]["amps_mA"])
        extras["repro_dense_rerun"] = dict(si_new=new_d["rect"]["achievable_si"], si_paper=paper_d["rect"]["achievable_si"],
                                           max_abs_damps_mA=float(np.max(np.abs(a_new - a_old))),
                                           n_steps_new=new_d["rect"].get("n_steps"), n_steps_paper=paper_d["rect"].get("n_steps"),
                                           time_s_new=new_d["rect"].get("time_s"), time_s_paper=paper_d["rect"].get("time_s"))
    if SPARSE:
        new_s = json.load(open(f"{OUT_DIR}/sparse_sampling_seed_{SEED:04d}.json"))
        extras["target_match_sparse_json"] = sorted(new_s["target_ids"]) == sorted(paper_d["cluster"]["target_ids"])
        extras["sparse_redrawn_at_N"] = {strat_label(r): dict(si=r["si"], si_transfer=r["si_transfer"],
                                                              n_fibers=r["n_fibers"], n_target=r["n_target_fibers"],
                                                              wall_s=r["wall_s"], skipped=r.get("skipped"))
                                         for r in new_s["results"]}
    extras["unit_wall_s"] = time.time() - T_START
    dump(EXTRAS, extras)
    for p in (EXTRAS + ".partial",):
        if os.path.exists(p):
            os.remove(p)
    print(f"[rev1] {UNIT}: DONE in {extras['unit_wall_s']:.0f}s", flush=True)
except SystemExit:
    raise
except Exception:
    traceback.print_exc()
    sys.exit(1)
