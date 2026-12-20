#!/usr/bin/env python3
"""rev1 multi-seed track: one-off setup (stdlib only; run as researcher).

Builds the per-realisation trees under outputs/rev1/multiseed/sparse_rs{K}/,
copies the PAPER dense results (outputs/duke_sweeps_fixed/<nerve>/data_seed_*.json)
into them so the driver skips the dense optimisation, seeds the rs3 tree with
the already-finished rs3 sparse JSONs (outputs/duke_sweeps_fixed_rs3, rng 3),
extracts the paper env from slurm/run_duke_sweep.sbatch, and writes the unit queue.

Idempotent: re-running only fills in what is missing.
Usage: python3 setup_ms.py [env|copy K|queue|all]
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json, os, re, shutil, sys

ROOT = _ARCHIVE_ROOT
FIXED = f"{ROOT}/outputs/duke_sweeps_fixed"          # paper cohort tree (rng 42)
RS3_OLD = f"{ROOT}/outputs/duke_sweeps_fixed_rs3"    # partial earlier realisation (rng 3, list "1")
OUT = f"{ROOT}/outputs/rev1/multiseed"
CODE = f"{ROOT}/rev1/code/multiseed"
QDIR = f"{ROOT}/rev1/queue/multiseed"
VES = f"{ROOT}/duke_Ves"
SBATCH = f"{ROOT}/slurm/run_duke_sweep.sbatch"

# Realisations to (re)compute in this track.  rng 42 (paper), 1 and 2 are complete
# elsewhere and are NOT recomputed (random-1 only for 1/2/3).
PLAN = {
    3: "1",        # complete the partial rs3 tree (same list it was run with)
    4: "1,3,10",   # 5th random-1 realisation + 2nd random-3/10
    5: "3,10",
    6: "3,10",
    7: "3,10",
}
MAX_TGT_FRAC = 0.6   # degenerate-target filter used by figures_duke_main (DUKE_MAX_TGT_FRAC)

# Paper-run overrides (recorded in every duke_sweeps_fixed JSON + its slurm log banner).
OVERRIDES = {"PULSE_SHAPE": "biphasic_asym", "PW_MS": "0.5", "ASYM_RATIO": "4.0",
             "SPARSE_SAMPLING_SWEEP": "true"}
# Inner-srun defaults of the sbatch (bash -lc block) + container hygiene.
# T_STOP: the sbatch inner default (3.0 ms) is shorter than the asymmetric pulse
# (ends at 3.5 ms) and raises in _build_pulse_mask, so the paper run must have
# exported a larger T_STOP (not recorded in any JSON).  Probes on sub-5_sam-3 s0
# (rng 42, centroid + random-1) at T_STOP 4.0/5.0/5.5/6.0 all reproduce the
# duke_sweeps_fixed amps bit-for-bit; 6.0 also reproduces the paper's per-strategy
# wall time (534 s vs 529 s), so 6.0 is used.
INNER = {"T_STOP": "6.0", "DELAY_MS": "1.0", "DT": "0.005", "JAX_ENABLE_X64": "1",
         "SKIP_PYFIBERS_COMPILE": "1", "SLURM_STEP_LAUNCH_TIMEOUT": "600",
         "PROJECT_ROOT": ROOT, "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
         "SPARSE_FORCE_RERUN": "false"}


def nerves():
    out = []
    for n in sorted(os.listdir(FIXED)):
        ok = all(os.path.exists(f"{FIXED}/{n}/data_seed_{s:04d}.json") for s in range(4))
        if ok and os.path.exists(f"{VES}/{n}/paths_Ve.npz") and os.path.exists(f"{VES}/{n}/nerve_xsec.json"):
            out.append(n)
    return out


def do_env():
    pat = re.compile(r'^export (\w+)="\$\{\1:-(.*)\}"\s*(#.*)?$')
    defaults = {}
    for line in open(SBATCH):
        m = pat.match(line.strip())
        if m:
            defaults[m.group(1)] = m.group(2)
    env = dict(defaults)
    env.update(INNER)
    env.update(OVERRIDES)
    # per-unit keys are filled by the worker
    for k in ("SEED_START", "SEED_END", "DUKE_SWEEP_ROOT", "SPARSE_SWEEP_RNG_SEED",
              "SPARSE_N_PER_FASCICLE_LIST"):
        env.pop(k, None)
    json.dump({"env": env, "sbatch_defaults": defaults, "overrides": OVERRIDES,
               "inner": INNER}, open(f"{CODE}/env_paper.json", "w"), indent=1, sort_keys=True)
    with open(f"{CODE}/env_diff.txt", "w") as f:
        f.write("# variable | run_duke_sweep.sbatch default | value used by rev1 multiseed\n")
        for k in sorted(set(defaults) | set(OVERRIDES)):
            d, u = defaults.get(k, "<unset>"), env.get(k, "<per-unit>")
            if d != u:
                f.write(f"{k} | {d} | {u}\n")
    print("env vars:", len(env), "sbatch defaults parsed:", len(defaults))


def do_copy(K):
    ns = nerves()
    nc = 0
    for n in ns:
        d = f"{OUT}/sparse_rs{K}/{n}"
        os.makedirs(d, exist_ok=True)
        for s in range(4):
            src = f"{FIXED}/{n}/data_seed_{s:04d}.json"
            dst = f"{d}/data_seed_{s:04d}.json"
            if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                shutil.copyfile(src, dst); nc += 1
            if K == 3:
                so = f"{RS3_OLD}/{n}/sparse_sampling_seed_{s:04d}.json"
                sd = f"{d}/sparse_sampling_seed_{s:04d}.json"
                if os.path.exists(so) and not (os.path.exists(sd) and os.path.getsize(sd) == os.path.getsize(so)):
                    shutil.copyfile(so, sd); nc += 1
    print(f"K={K}: nerves={len(ns)} copied={nc}")


def unit_cost(n, s, lst):
    """Estimated GPU-s from the paper run's own per-strategy wall_s."""
    d = json.load(open(f"{FIXED}/{n}/sparse_sampling_seed_{s:04d}.json"))
    want = {("centroid", 1)} | {("random", int(x)) for x in lst.split(",")}
    return sum(float(e.get("wall_s") or 0) for e in d["results"]
               if (e["strategy"], e["n_per_fascicle"]) in want) + 60.0


def do_queue():
    ns = nerves()
    units = []
    pre = 0
    for K, lst in PLAN.items():
        for n in ns:
            for s in range(4):
                if K == 3 and os.path.exists(f"{RS3_OLD}/{n}/sparse_sampling_seed_{s:04d}.json"):
                    pre += 1
                    continue
                dd = json.load(open(f"{FIXED}/{n}/data_seed_{s:04d}.json"))
                tm = dd["nerve"]["target_mask"]
                frac = sum(1 for x in tm if x) / max(1, len(tm))
                units.append({"id": f"rs{K}__{n}__s{s}", "K": K, "nerve": n, "seed": s,
                              "list": lst, "est_s": round(unit_cost(n, s, lst), 1),
                              "target_frac": round(frac, 4),
                              "degenerate": frac > MAX_TGT_FRAC})
    # LPT order: non-degenerate by estimated cost (desc), degenerate units last.
    units.sort(key=lambda u: (u["degenerate"], -u["est_s"]))
    os.makedirs(QDIR, exist_ok=True)
    tmp = f"{QDIR}/units.json.tmp"
    json.dump({"plan": PLAN, "nerves": ns, "rs3_preexisting_units": pre, "units": units},
              open(tmp, "w"), indent=0)
    os.replace(tmp, f"{QDIR}/units.json")
    tot = sum(u["est_s"] for u in units)
    print(f"nerves={len(ns)} units={len(units)} rs3_preexisting={pre} "
          f"degenerate={sum(u['degenerate'] for u in units)} est_GPU_h={tot/3600:.1f} "
          f"max_unit_h={max(u['est_s'] for u in units)/3600:.2f}")
    for K in PLAN:
        uk = [u for u in units if u["K"] == K]
        print(f"  K={K} list={PLAN[K]} units={len(uk)} est_GPU_h={sum(u['est_s'] for u in uk)/3600:.1f}")


if __name__ == "__main__":
    os.umask(0o002)
    a = sys.argv[1:] or ["all"]
    if a[0] in ("env", "all"):
        do_env()
    if a[0] == "copy":
        do_copy(int(a[1]))
    if a[0] == "all":
        for K in PLAN:
            do_copy(K)
    if a[0] in ("queue", "all"):
        do_queue()
