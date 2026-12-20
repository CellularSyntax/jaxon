"""NEURON 9.0.1 / CoreNEURON-GPU field-driven single-cable runs (rev1 coreneuron_field).
Run:  <mech_af>/x86_64/special -python nrn_field.py <task> <model> <out_dir> [N ...]
Fibers replicate the PyFibers Sundt/Rattay fiber section by section (template JSON from
rev1/code/gpu_benchmark, plain NEURON, no `extracellular`) plus either
  kind 'af': density mechanism `afield` (activating-function current injection, afield.mod), or
  kind 'xc': NEURON's `extracellular` mechanism (xg = 1e10 S/cm2, xc = 0, xraxial = 1e9 MOhm/cm on all
             layers, as PyFibers does for unmyelinated fibers) with e_extracellular = V_e set at the pulse
             edges (piecewise-constant pulse; CPU NEURON only -- CoreNEURON refuses `extracellular`).
Initialisation: finitialize(v_rest) only (same as jaxon's extracellular solver: gates at steady state of v_rest).
tasks:
  kcheck            2 fibers, 0.05 ms CoreNEURON-GPU run (wrap with NV_ACC_NOTIFY=1 to list GPU kernel launches)
  val <engine>      bisection thresholds for the 20 validation fibers (engine cn_gpu | neuron_af | neuron_xc) + traces
  batch <engine>    N = 1000 benchmark population, peaks + 1-thread CPU timing (engine neuron_af | neuron_xc)
  time              CoreNEURON-GPU AF psolve wall-clock for each N (cell_permute 1,2 spike-only; permute 1 + mid-V record)
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_af import *  # noqa
from neuron import h, coreneuron

_i = [k for k, a in enumerate(sys.argv) if a.endswith("nrn_field.py")]
ARGS = sys.argv[_i[0] + 1:] if _i else sys.argv[1:]
task, model, OUT = ARGS[0], ARGS[1], ARGS[2]
REST = ARGS[3:]
R = int(os.environ.get("REPEATS", "5"))
os.makedirs(OUT, exist_ok=True)
h.load_file("stdrun.hoc")
tpl = json.load(open(f"{REF}/template_{model}.json"))
assert tpl["n_sections"] == N_COMP and abs(tpl["v_rest"] - V_REST[model]) < 1e-12
h.celsius = tpl["temperature"]
h.cvode.cache_efficient(1)
pc = h.ParallelContext()
F = np.load(field_path(model))
Uc, IU, A_ref = F["Ve_cath_unit"], F["I_unit"], float(F["A_ref"])
P = Uc.shape[0]
try:
    NL = int(h.nlayer_extracellular())
except Exception:
    NL = 2
print(f"[nrn_field] {task} {model} args={REST} R={R} neuron={h.nrnversion()} nlayer={NL} A_ref={A_ref}", flush=True)
spk_t, spk_id = h.Vector(), h.Vector()
_TPL = {}


def _fmt(x):
    return repr(float(x))


def define_template(kind):
    if kind in _TPL:
        return _TPL[kind]
    name = f"F{kind}{model}"
    n = N_COMP
    pub = "setia" if kind == "af" else "setve"
    lines = [f"begintemplate {name}", f"public sec, {pub}", f"create sec[{n}]", "proc init() { local i"]
    for i, d in enumerate(tpl["sections"]):
        body = [f"L={_fmt(d['L'])}", f"diam={_fmt(d['diam'])}", f"nseg={int(d['nseg'])}",
                f"Ra={_fmt(d['Ra'])}", f"cm={_fmt(d['cm'])}"]
        for m, pv in d["mechs"].items():
            body.append(f"insert {m}")
            for p, v in pv.items():
                body.append(f"{p}_{m}={_fmt(v)}")
        for v, val in d["ions"].items():
            body.append(f"{v}={_fmt(val)}")
        if kind == "af":
            body += ["insert afield", f"del_afield={_fmt(DELAY)}", f"pw1_afield={_fmt(PW1)}",
                     f"pw2_afield={_fmt(PW2)}", f"a2_afield={_fmt(A2)}"]
        else:
            body.append("insert extracellular")
            for l in range(NL):
                body.append(f"xg[{l}]=1e10 xc[{l}]=0 xraxial[{l}]=1e9")
        lines.append(f"  sec[{i}] {{ " + " ".join(body) + " }")
    lines.append(f"  for i=1,{n - 1} connect sec[i](0), sec[i-1](1)")
    lines.append("}")
    if kind == "af":
        lines += ["proc setia() { local i", f"  for i=0,{n - 1} sec[i] {{ ia_afield = $o1.x[i] * $2 }}", "}"]
    else:
        lines += ["proc setve() { local i", f"  for i=0,{n - 1} sec[i] {{ e_extracellular = $o1.x[i] * $2 }}", "}"]
    lines.append(f"endtemplate {name}")
    assert h("\n".join(lines)) == 1, "HOC template definition failed"
    _TPL[kind] = getattr(h, name)
    return _TPL[kind]


_area = {}
_vec = {}


def vec_for(kind, p):
    """per-section unit vector for pool fiber p: ia (mA/cm2 per mA) or V_e (mV per mA)."""
    key = (kind, int(p))
    if key not in _vec:
        if kind == "af":
            _vec[key] = h.Vector(-100.0 * IU[p] / _area["a"])     # nA / um2 -> mA / cm2 (x100), outward sign
        else:
            _vec[key] = h.Vector(Uc[p])
    return _vec[key]


def build_pop(kind, idx, amps, record_v=False):
    Rep = define_template(kind)
    pc.gid_clear()
    fibers, ncs, vrec = [], [], []
    for i, p in enumerate(idx):
        f = Rep()
        if "a" not in _area:
            _area["a"] = np.array([f.sec[k](0.5).area() for k in range(N_COMP)])
            assert np.allclose(_area["a"], area_um2(), rtol=1e-12), (_area["a"][:3], area_um2())
        if kind == "af":
            f.setia(vec_for("af", p), float(amps[i]))
        sec = f.sec[MID]
        nc = h.NetCon(sec(0.5)._ref_v, None, sec=sec)
        nc.threshold = AP_THRESH
        pc.set_gid2node(i, pc.id())
        pc.cell(i, nc)
        if record_v:
            v = h.Vector(); v.record(sec(0.5)._ref_v); vrec.append(v)
        fibers.append(f); ncs.append(nc)
    pc.spike_record(-1, spk_t, spk_id)
    pc.set_maxstep(10)
    return dict(kind=kind, idx=np.asarray(idx), fibers=fibers, ncs=ncs, vrec=vrec)


def set_amps_af(pop, amps):
    for f, p, a in zip(pop["fibers"], pop["idx"], amps):
        f.setia(vec_for("af", p), float(a))


def run_af(engine, permute=1, verbose=0, tstop=TSTOP, tag=""):
    coreneuron.enable = engine.startswith("cn")
    coreneuron.gpu = engine == "cn_gpu"
    if coreneuron.enable:
        coreneuron.cell_permute = permute
        coreneuron.verbose = verbose
    spk_t.resize(0); spk_id.resize(0)
    h.dt = DT
    h.finitialize(V_REST[model])
    print(f"[psolve-start] engine={engine} {tag}", flush=True)
    t0 = time.perf_counter()
    pc.psolve(tstop)
    w = time.perf_counter() - t0
    print(f"[psolve-end] engine={engine} {tag} wall={w:.6f} t={h.t:.9f}", flush=True)
    return w


def run_xc(pop, amps):
    coreneuron.enable = False
    spk_t.resize(0); spk_id.resize(0)
    fl, idx = pop["fibers"], pop["idx"]
    for f, p in zip(fl, idx):
        f.setve(vec_for("xc", p), 0.0)
    h.dt = DT
    h.finitialize(V_REST[model])
    t0 = time.perf_counter()
    for t_end, nxt in [(DELAY, 1.0), (DELAY + PW1, A2), (DELAY + PW1 + PW2, 0.0), (TSTOP, None)]:
        pc.psolve(t_end)
        assert abs(h.t - t_end) < 1e-6, (h.t, t_end)
        if nxt is not None:
            for f, p, a in zip(fl, idx, amps):
                f.setve(vec_for("xc", p), float(a) * nxt)
    return time.perf_counter() - t0


def fired_mask(n):
    m = np.zeros(n, bool)
    if spk_id.size():
        m[np.unique(np.array(spk_id).astype(int))] = True
    return m


def run_engine(pop, engine, amps, **kw):
    if engine == "neuron_xc":
        return run_xc(pop, amps)
    set_amps_af(pop, amps)
    return run_af("neuron" if engine == "neuron_af" else engine, **kw)


if task == "kcheck":
    idx = F["val_idx"][:2]
    pop = build_pop("af", idx, 1.2 * F["thr_pool"][idx])
    run_af("cn_gpu", verbose=2, tstop=0.05, tag="kcheck")
    print("KCHECK_DONE", flush=True)

elif task == "val":
    engine = REST[0]
    kind = "xc" if engine == "neuron_xc" else "af"
    idx = F["val_idx"]
    lo, hi = F["val_lo0"].copy(), F["val_hi0"].copy()
    pop = build_pop(kind, idx, hi, record_v=True)
    t0 = time.perf_counter()
    run_engine(pop, engine, hi); fh = fired_mask(len(idx))
    run_engine(pop, engine, lo); fl = fired_mask(len(idx))
    assert fh.all() and not fl.any(), f"bracket fails for {engine}: hi {fh.sum()} lo {fl.sum()}"
    for it in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        run_engine(pop, engine, mid); fm = fired_mask(len(idx))
        hi, lo = np.where(fm, mid, hi), np.where(fm, lo, mid)
    traces = {}
    for lab, fac in [("hi", 1.05), ("lo", 0.95)]:
        run_engine(pop, engine, fac * F["thr_pool"][idx])
        traces[f"tr_{lab}"] = np.array([np.array(v) for v in pop["vrec"]])
        traces[f"fired_{lab}"] = fired_mask(len(idx))
    np.savez(f"{OUT}/val_{engine}_{model}.npz", idx=idx, thr=hi, **traces)
    res = dict(model=model, engine=engine, n=len(idx), thr_mA=hi.tolist(),
               bisect_wall_s=time.perf_counter() - t0, n_bisect=N_BISECT, neuron=h.nrnversion())
    json.dump(res, open(f"{OUT}/val_{engine}_{model}.json", "w"), indent=1)
    print("VAL", engine, model, json.dumps(res), flush=True)

elif task == "batch":
    engine = REST[0]
    kind = "xc" if engine == "neuron_xc" else "af"
    N = 1000
    idx, amps = pop_indices(N, P), pop_amps(N, A_ref)
    pop = build_pop(kind, idx, amps, record_v=True)
    rows = []
    for r in range(min(R, 3) + 1):
        w = run_engine(pop, engine, amps)
        nf = int(fired_mask(N).sum())
        rows.append(dict(model=model, N=N, engine=engine, variant="field|record_vmid", repeat=r, warmup=(r == 0),
                         wall_s=w, n_fibers_fired=nf))
        print(f"BATCH {engine} {model} rep={r} wall={w:.3f}s fired={nf}/{N}", flush=True)
    peaks = np.array([np.array(v).max() for v in pop["vrec"]])
    np.savez(f"{OUT}/batch_peaks_{engine}_{model}_N1000.npz", idx=idx, amps=amps, peak=peaks, fired=fired_mask(N))
    json.dump(rows, open(f"{OUT}/time_{engine}_{model}.json", "w"), indent=1)

elif task == "time":
    Ns = [int(x) for x in REST]
    rows = []
    for N in Ns:
        idx, amps = pop_indices(N, P), pop_amps(N, A_ref)
        t0 = time.perf_counter()
        pop = build_pop("af", idx, amps)
        t_build = time.perf_counter() - t0
        print(f"[build] N={N} {t_build:.1f}s", flush=True)
        for variant in ["spikes_only", "record_vmid"]:
            if variant == "record_vmid":
                for fb in pop["fibers"]:
                    v = h.Vector(); v.record(fb.sec[MID](0.5)._ref_v); pop["vrec"].append(v)
            perms = [1, 2] if variant == "spikes_only" else [1]
            for perm in perms:
                walls = []
                vlabel = f"field|{variant}|cell_permute={perm}"
                for r in range(R + 1):
                    w = run_af("cn_gpu", perm, verbose=int(os.environ.get("CN_VERBOSE", "2")), tag=f"N={N} {vlabel} r={r}")
                    nf = int(fired_mask(N).sum())
                    if r > 0:
                        walls.append(w)
                    rows.append(dict(model=model, N=N, engine="cn_gpu", variant=vlabel, repeat=r, warmup=(r == 0),
                                     wall_s=w, n_fibers_fired=nf, build_s=t_build))
                    json.dump(rows, open(f"{OUT}/time_cn_{model}.json", "w"), indent=1)
                print(f"TIME {model} N={N} cn_gpu {vlabel} median={np.median(walls):.4f}s walls={walls} fired={nf}/{N}", flush=True)
                if variant == "record_vmid" and N == 1000:
                    peaks = np.array([np.array(v).max() for v in pop["vrec"]])
                    np.savez(f"{OUT}/batch_peaks_cn_gpu_{model}_N1000.npz", idx=idx, amps=amps, peak=peaks,
                             fired=fired_mask(N))
        del pop
        pc.gid_clear()
    print("TIME_DONE", model, flush=True)
