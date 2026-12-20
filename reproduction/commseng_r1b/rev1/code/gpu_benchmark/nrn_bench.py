"""NEURON 9.0.1 (source build, CoreNEURON + OpenACC GPU) validation and timing.
Run with:  <mechdir>/x86_64/special -python nrn_bench.py <task> <model> <out_dir> [N ...]
tasks:  validate  -> CPU-NEURON vs CoreNEURON-GPU, single fiber trace + threshold bisection + N=1000 batch peak-V
        time      -> CoreNEURON-GPU psolve wall-clock for each N (1 warm-up + R timed repeats), spike-only and
                     with mid-node V recording; CPU NEURON (1 thread) for N<=NCPU_MAX
"""
import os, sys, json, time, platform
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neuron import h, coreneuron
import nrn_common as C

_i = [k for k, a in enumerate(sys.argv) if a.endswith("nrn_bench.py")]
ARGS = sys.argv[_i[0] + 1:] if _i else sys.argv[1:]
task, model, OUT = ARGS[0], ARGS[1], ARGS[2]
Ns = [int(x) for x in ARGS[3:]]
R = int(os.environ.get("REPEATS", "5"))
NCPU_MAX = int(os.environ.get("NCPU_MAX", "1000"))
PROTO = os.environ.get("PROTO", "pf")
REF_ENGINE = os.environ.get("REF_ENGINE", "cn_gpu")   # cn_cpu only for local smoke tests      # pf = PyFibers steady-state protocol; fi = finitialize only
os.makedirs(OUT, exist_ok=True)
h.load_file("stdrun.hoc")
tpl = json.load(open(os.environ.get("TEMPLATE_DIR", OUT) + f"/template_{model}.json"))
cfg = C.SCALING_CFG[model]
h.celsius = tpl["temperature"]
h.cvode.cache_efficient(1)
pc = h.ParallelContext()
print(f"[nrn_bench] {task} {model} N={Ns} R={R} proto={PROTO} neuron={h.nrnversion()}", flush=True)

tvec = h.Vector()
spk_t, spk_id = h.Vector(), h.Vector()

def after_build():
    """spike_record(-1) only covers gids that exist at call time -> call after every build."""
    pc.spike_record(-1, spk_t, spk_id)
    pc.set_maxstep(10)

def init():
    spk_t.resize(0); spk_id.resize(0)
    if PROTO == "pf":
        C.pyfibers_init(tpl["v_rest"], cfg["dt"])
    else:
        h.dt = cfg["dt"]; h.finitialize(tpl["v_rest"])

def run(engine, permute=None):
    """engine in {'neuron','cn_gpu','cn_cpu'}; returns psolve wall-clock (s)."""
    coreneuron.enable = engine != "neuron"
    coreneuron.gpu = engine == "cn_gpu"
    if engine != "neuron":
        coreneuron.cell_permute = permute if permute is not None else (1 if engine == "cn_gpu" else 0)
    coreneuron.verbose = int(os.environ.get("CN_VERBOSE", "2"))
    init()
    print(f"[psolve-start] engine={engine}", flush=True)
    t0 = time.perf_counter()
    pc.psolve(cfg["tstop"])
    dt = time.perf_counter() - t0
    print(f"[psolve-end] engine={engine} wall={dt:.6f}", flush=True)
    return dt

if task == "validate":
    res = {"proto": PROTO, "neuron_version": h.nrnversion()}
    pop = C.build_population(tpl, 1, [cfg["amp"]], cfg, record_v=True)
    after_build()
    tvec.record(h._ref_t)
    traces = {}
    for eng in ["neuron", REF_ENGINE]:
        run(eng)
        traces[eng] = (np.array(tvec), np.array(pop["vrec"][0]))
        res[f"spike_t_{eng}_ms"] = C.first_crossing(*traces[eng])
        res[f"n_spikes_netcon_{eng}"] = int(spk_t.size())
        res[f"netcon_t_{eng}_ms"] = [float(x) for x in spk_t]
        res[f"n_samples_{eng}"] = len(traces[eng][1])
        res[f"peak_v_{eng}"] = float(traces[eng][1].max())
    n = min(len(traces["neuron"][1]), len(traces[REF_ENGINE][1]))
    res["max_abs_dV_gpu_vs_cpu_mV"] = float(np.max(np.abs(traces["neuron"][1][:n] - traces[REF_ENGINE][1][:n])))
    np.savez(f"{OUT}/val_trace_{model}_{PROTO}.npz", t_cpu=traces["neuron"][0], v_cpu=traces["neuron"][1],
             t_gpu=traces[REF_ENGINE][0], v_gpu=traces[REF_ENGINE][1])
    # threshold bisection (fire = NetCon spike at middle node, -30 mV)
    def fires(eng, a):
        pop["stims"][0].amp = a
        run(eng)
        return spk_t.size() > 0
    for eng in ["neuron", REF_ENGINE]:
        lo, hi = 0.001, 5.0
        assert fires(eng, hi) and not fires(eng, lo)
        while (hi - lo) / hi > 1e-4:
            mid = 0.5 * (lo + hi)
            if fires(eng, mid): hi = mid
            else: lo = mid
        res[f"threshold_{eng}_nA"] = hi
    res["threshold_rel_diff_gpu_vs_cpu"] = (res[f"threshold_{REF_ENGINE}_nA"] - res["threshold_neuron_nA"]) / res["threshold_neuron_nA"]
    json.dump(res, open(f"{OUT}/validate_{model}_{PROTO}.json", "w"), indent=1)
    print("VALIDATE", model, json.dumps(res), flush=True)
    # batch peak-V check at the scaling-benchmark amplitudes (same as jaxon: linspace(0.95, 1.05)*amp)
    NB = 1000
    amps = np.linspace(0.95 * cfg["amp"], 1.05 * cfg["amp"], NB)
    pc.gid_clear()
    del pop
    pop = C.build_population(tpl, NB, amps, cfg, record_v=True)
    after_build()
    peaks = {}
    for eng in ["neuron", REF_ENGINE]:
        run(eng)
        peaks[eng] = np.array([v.max() for v in pop["vrec"]])
    np.savez(f"{OUT}/val_peaks_{model}_{PROTO}.npz", amps=amps, peak_cpu=peaks["neuron"], peak_gpu=peaks[REF_ENGINE])
    b = dict(N=NB, max_abs_dpeak_gpu_vs_cpu_mV=float(np.max(np.abs(peaks["neuron"] - peaks[REF_ENGINE]))),
             n_fire_cpu=int((peaks["neuron"] > C.AP_THRESH).sum()), n_fire_gpu=int((peaks[REF_ENGINE] > C.AP_THRESH).sum()))
    json.dump(b, open(f"{OUT}/validate_batch_{model}_{PROTO}.json", "w"), indent=1)
    print("VALIDATE_BATCH", model, json.dumps(b), flush=True)

elif task == "time":
    rows = []

    def run_N(N):
        amps = np.linspace(0.95 * cfg["amp"], 1.05 * cfg["amp"], N)
        pc.gid_clear()
        t0 = time.perf_counter()
        pop = C.build_population(tpl, N, amps, cfg, record_v=False)
        after_build()
        t_build = time.perf_counter() - t0
        for variant in ["spikes_only", "record_vmid"]:
            if variant == "record_vmid":
                for fb in pop["fibers"]:
                    vv = h.Vector(); vv.record(fb.sec[pop["mid"]](0.5)._ref_v); pop["vrec"].append(vv)
            perms = [int(p) for p in os.environ.get("CN_PERMUTES", "1 2").split()] if REF_ENGINE == "cn_gpu" else [0]
            configs = [(REF_ENGINE, p) for p in perms] + ([("neuron", None)] if (N <= NCPU_MAX and variant == "spikes_only") else [])
            for eng, perm in configs:
                walls = []
                reps = R if eng == REF_ENGINE else min(R, 3)
                vlabel = variant if perm is None else f"{variant}|cell_permute={perm}"
                for r in range(reps + 1):            # r == 0 is warm-up (excluded)
                    w = run(eng, perm)
                    nspk = int(spk_t.size()); nfire = len(set(int(x) for x in spk_id))
                    if r > 0: walls.append(w)
                    rows.append(dict(model=model, N=N, engine=eng, variant=vlabel, repeat=r, warmup=(r == 0),
                                     wall_s=w, n_spikes=nspk, n_fibers_fired=nfire, build_s=t_build))
                    json.dump(rows, open(f"{OUT}/time_{model}.json", "w"), indent=1)
                print(f"TIME {model} N={N} {eng} {vlabel} median={np.median(walls):.4f}s walls={walls} fired={nfire}/{N}", flush=True)
        pc.gid_clear()

    for N in Ns:
        run_N(N)
    print("TIME_DONE", model, flush=True)
